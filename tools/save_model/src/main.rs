//! Checks how Kiban saves against every order of events, up to the bounds in [`Bounds`].
//!
//! The rule: what was confirmed is there after any restart, and a merge is there as a whole or not
//! at all. This checks the design of `src/wal/engine.rs`, `publish_branch` and the recovery in
//! `src/db.rs`, as copied by hand into `log.rs` and into this file. It does not run that code.
//!
//! Not in here: a second lane, compaction, checkpoints, parity, and records longer than a frame.
//!
//!   cargo run --release              checks that known faults are found, then the design
//!   cargo run --release -- faults    only the first
//!   cargo run --release -- design    only the second
//!   cargo run --release -- design 1 1 1 1 0 1    with other bounds, in the order of [`Bounds`]
//!
//! The last one takes about three minutes with eight threads.

mod disk;
mod log;

use std::collections::BTreeSet;
use std::time::Instant;

use stateright::{Checker, Expectation, HasDiscoveries, Model, Path, Property};

use disk::{Disk, Fate, Frame, Rec};
use log::{Lane, Token};

/// The design, and ways to break it. Each but the first field has been or could have been a bug.
#[derive(Clone, Debug, Default)]
pub struct Design {
    /// An open takes the pages that Linux has for clean out of its cache before it reads.
    pub drops_cache: bool,
    /// The caller is told `Ok` when a write or a sync has failed.
    pub confirms_failure: bool,
    /// The caller is told `Ok` before the sync.
    pub skips_sync: bool,
    /// A frame that is still filling is overwritten in place, so a torn write destroys it.
    pub one_slot: bool,
    /// After a failed sync, the frames are not written again.
    pub forgets_failed_frames: bool,
    /// `btx:ok` is erased before the other markers of a merge.
    pub erases_commit_first: bool,
    /// Recovery leaves an unfinished merge as it is.
    pub undoes_nothing: bool,
}

#[derive(Clone, Debug)]
struct Bounds {
    saves: u8,
    merges: bool,
    failed_syncs: u8,
    full_disks: u8,
    background_errors: u8,
    restarts: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Promise {
    Save(u8),
    Merge,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct State {
    disk: Disk,
    lane: Lane,
    /// What the threads are waiting to hear.
    waiting: Vec<(Token, Promise)>,
    confirmed: BTreeSet<Promise>,
    /// What was there after a restart, confirmed or not.
    shown: BTreeSet<Promise>,
    saves: u8,
    /// How much of the merge is logged.
    merged: usize,
    /// What the open that is under way still has to log, and the token it waits for first.
    repairs: Vec<Rec>,
    repaired: Option<Token>,
    failed_syncs: u8,
    full_disks: u8,
    background_errors: u8,
    restarts: u8,
    lost: Option<Promise>,
    taken_back: Option<Promise>,
    half_merged: bool,
    undid_merge: bool,
    finished_merge: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Action {
    Save,
    Merge(Rec),
    Repair,
    Write,
    /// The disk is full after this many frames.
    DiskFull(usize),
    StartSync,
    SyncOk,
    SyncFails(Fate),
    BackgroundWriteFails(Fate),
    PowerCut(Fate),
    /// The process dies and starts again. The page cache stays.
    Kill,
}

struct Saving {
    design: Design,
    bounds: Bounds,
}

const MERGE: [Rec; 8] = [
    Rec::MarkNew,
    Rec::New,
    Rec::MarkOld,
    Rec::Commit,
    Rec::DeleteOld,
    Rec::EraseMarkNew,
    Rec::EraseMarkOld,
    Rec::EraseCommit,
];
const MERGE_COMMIT_ERASED_FIRST: [Rec; 8] = [
    Rec::MarkNew,
    Rec::New,
    Rec::MarkOld,
    Rec::Commit,
    Rec::DeleteOld,
    Rec::EraseCommit,
    Rec::EraseMarkNew,
    Rec::EraseMarkOld,
];

/// Whether `rec` is in the log and `erase` is not after it.
fn live(recs: &[Rec], rec: Rec, erase: Rec) -> bool {
    recs.contains(&rec) && !recs.contains(&erase)
}

impl Saving {
    fn merge(&self) -> &'static [Rec] {
        if !self.bounds.merges {
            &[]
        } else if self.design.erases_commit_first {
            &MERGE_COMMIT_ERASED_FIRST
        } else {
            &MERGE
        }
    }

    fn confirm(&self, state: &mut State, up_to: Token) {
        let State { waiting, confirmed, .. } = state;
        waiting.retain(|&(token, promise)| {
            if token <= up_to {
                confirmed.insert(promise);
            }
            token > up_to
        });
    }

    /// The next process opens the database.
    fn open(&self, state: &mut State) {
        let (lane, recs) = loop {
            if self.design.drops_cache {
                state.disk.drop_clean_pages();
            }
            let (lane, recs, len) = Lane::recover(&state.disk);
            if state.disk.truncate(len).is_ok() {
                break (lane, recs);
            }
            // The open has failed. The next one finds no error any more.
        };
        state.lane = lane;
        state.waiting.clear();
        // Whoever was merging is gone.
        state.merged = if state.merged > 0 { usize::MAX } else { 0 };

        let mut old = live(&recs, Rec::Old, Rec::DeleteOld);
        let mut new = live(&recs, Rec::New, Rec::DeleteNew);
        let mark_new = live(&recs, Rec::MarkNew, Rec::EraseMarkNew);
        let mark_old = live(&recs, Rec::MarkOld, Rec::EraseMarkOld);
        let commit = live(&recs, Rec::Commit, Rec::EraseCommit);
        state.repairs.clear();
        state.repaired = None;
        if !self.design.undoes_nothing {
            if mark_new && !commit && new {
                state.repairs.push(Rec::DeleteNew);
                new = false;
                state.undid_merge = true;
            }
            if mark_old && commit && old {
                state.repairs.push(Rec::DeleteOld);
                old = false;
                state.finished_merge = true;
            }
        }
        let erase = [
            (mark_new, Rec::EraseMarkNew),
            (mark_old, Rec::EraseMarkOld),
            (commit, Rec::EraseCommit),
        ];
        state.repairs.extend(erase.iter().filter(|e| e.0).map(|e| e.1));

        let is_there = |promise: &Promise| match *promise {
            Promise::Save(n) => recs.contains(&Rec::Save(n)),
            Promise::Merge => new,
        };
        state.lost = state.confirmed.iter().find(|p| !is_there(p)).copied();
        state.taken_back = state.shown.iter().find(|p| !is_there(p)).copied();
        state.half_merged = old == new;
        state.shown = (0..state.saves).map(Promise::Save).chain([Promise::Merge]).filter(is_there).collect();
        if state.restarts == self.bounds.restarts {
            // Many ways to the same verdict become one state.
            state.disk = Disk::default();
            state.lane = Lane::recover(&state.disk).0;
            state.confirmed.clear();
            state.shown.clear();
            state.repairs.clear();
        }
    }
}

impl Model for Saving {
    type State = State;
    type Action = Action;

    fn init_states(&self) -> Vec<State> {
        let disk = Disk::formatted(Frame { lsn: 1, prev: 0, recs: vec![Rec::Old] });
        let (lane, ..) = Lane::recover(&disk);
        vec![State {
            disk,
            lane,
            waiting: vec![],
            confirmed: BTreeSet::new(),
            shown: BTreeSet::new(),
            saves: 0,
            merged: 0,
            repairs: vec![],
            repaired: None,
            failed_syncs: 0,
            full_disks: 0,
            background_errors: 0,
            restarts: 0,
            lost: None,
            taken_back: None,
            half_merged: false,
            undid_merge: false,
            finished_merge: false,
        }]
    }

    fn actions(&self, s: &State, actions: &mut Vec<Action>) {
        let bounds = &self.bounds;
        // The rules are checked at a restart, so nothing after the last one matters.
        if s.lost.is_some() || s.restarts == bounds.restarts {
            return;
        }
        if s.repairs.is_empty() {
            if s.saves < bounds.saves {
                actions.push(Action::Save);
            }
            actions.extend(self.merge().get(s.merged).copied().map(Action::Merge));
        } else if s.repaired.is_none_or(|token| s.lane.durable >= token) {
            actions.push(Action::Repair);
        }
        let to_write = s.lane.to_write();
        if to_write > 0 {
            actions.push(Action::Write);
            if s.full_disks < bounds.full_disks {
                actions.extend((0..to_write).map(Action::DiskFull));
            }
        }
        if s.lane.is_syncing() {
            if !s.disk.has_error() {
                actions.push(Action::SyncOk);
            }
            if s.failed_syncs < bounds.failed_syncs || s.disk.has_error() {
                actions.extend(s.disk.fates(s.lane.syncing_pages()).into_iter().map(Action::SyncFails));
            }
        } else if s.lane.has_work() {
            actions.push(Action::StartSync);
        }
        let dirty = s.disk.dirty();
        // During a sync, that is what `SyncFails` is.
        if s.background_errors < bounds.background_errors && !s.lane.is_syncing() && dirty.iter().any(|&n| n > 0) {
            actions.extend(s.disk.fates(&dirty).into_iter().map(Action::BackgroundWriteFails));
        }
        actions.push(Action::Kill);
        actions.extend(s.disk.fates(&dirty).into_iter().map(Action::PowerCut));
    }

    fn next_state(&self, last: &State, action: Action) -> Option<State> {
        let mut s = last.clone();
        let design = &self.design;
        match action {
            Action::Save => {
                let token = s.lane.put(Rec::Save(s.saves));
                s.waiting.push((token, Promise::Save(s.saves)));
                s.saves += 1;
            }
            Action::Merge(rec) => {
                let token = s.lane.put(rec);
                if rec == Rec::DeleteOld {
                    s.waiting.push((token, Promise::Merge));
                }
                s.merged += 1;
            }
            Action::Repair => {
                let rec = s.repairs.remove(0);
                let token = s.lane.put(rec);
                if matches!(rec, Rec::DeleteNew | Rec::DeleteOld) {
                    s.repaired = Some(token);
                }
            }
            Action::Write => {
                s.lane.write(&mut s.disk, usize::MAX, design);
                if design.skips_sync {
                    let written = s.lane.written();
                    self.confirm(&mut s, written);
                }
            }
            Action::DiskFull(room) => {
                s.full_disks += 1;
                s.lane.write(&mut s.disk, room, design);
                if design.confirms_failure {
                    self.confirm(&mut s, (u8::MAX, 0));
                }
            }
            Action::StartSync => s.lane.start_sync(&mut s.disk, design),
            Action::SyncOk => {
                s.disk.synced(s.lane.syncing_pages());
                s.lane.end_sync(true);
                let durable = s.lane.durable;
                self.confirm(&mut s, durable);
            }
            Action::SyncFails(fate) => {
                if !s.disk.has_error() {
                    s.failed_syncs += 1;
                }
                s.disk.failed(s.lane.syncing_pages(), &fate);
                let covered = s.lane.sync_covers();
                s.lane.end_sync(false);
                if design.confirms_failure {
                    self.confirm(&mut s, covered);
                }
            }
            Action::BackgroundWriteFails(fate) => {
                s.background_errors += 1;
                s.disk.failed_in_background(&fate);
            }
            Action::PowerCut(fate) => {
                s.restarts += 1;
                s.disk.power_cut(&fate);
                self.open(&mut s);
            }
            Action::Kill => {
                s.restarts += 1;
                self.open(&mut s);
            }
        }
        Some(s)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::always(THERE, |_, s: &State| s.lost.is_none()),
            Property::always(WHOLE, |_, s: &State| !s.half_merged),
            Property::always(STAYS, |_, s: &State| s.taken_back.is_none()),
            // These show that the check gets to where it could go wrong.
            Property::sometimes("everything is confirmed", |m: &Self, s: &State| {
                s.restarts == 0 && s.confirmed.len() == usize::from(m.bounds.saves) + usize::from(m.bounds.merges)
            }),
            Property::sometimes("a frame uses its third slot", |_, s: &State| s.lane.uses_third_slot()),
            Property::sometimes("recovery undoes a merge", |m: &Self, s: &State| !m.bounds.merges || s.undid_merge),
            Property::sometimes("recovery finishes a merge", |m: &Self, s: &State| {
                !m.bounds.merges || s.finished_merge
            }),
        ]
    }
}

const THERE: &str = "a confirmed save or merge is there";
const WHOLE: &str = "a merge is whole or not there";
const STAYS: &str = "what was there after one restart is there after the next";

fn report(checker: &impl Checker<Saving>, start: Instant) {
    println!(
        "  {} different states, {} steps, up to {} in a row, {:.1} s",
        checker.unique_state_count(),
        checker.state_count(),
        checker.max_depth() - 1,
        start.elapsed().as_secs_f64()
    );
}

fn show(rule: &str, path: Path<State, Action>) {
    println!("  BROKEN: {rule}. The way there:");
    for action in path.into_actions() {
        println!("    {action:?}");
    }
}

/// Whether `design` breaks `rule`, as it should. Prints a way with the fewest steps, which is why
/// this starts again with one step more each time.
fn finds_fault(name: &str, rule: &'static str, design: &Design, bounds: &Bounds) -> bool {
    let start = Instant::now();
    println!("fault: {name}");
    for depth in 2..16 {
        let model = Saving { design: design.clone(), bounds: bounds.clone() };
        let checker = model
            .checker()
            .target_max_depth(depth)
            .finish_when(HasDiscoveries::AnyOf([rule].into()))
            .spawn_bfs()
            .join();
        if let Some(path) = checker.discovery(rule) {
            report(&checker, start);
            show(rule, path);
            return true;
        }
    }
    println!("  NOT FOUND");
    false
}

/// Whether no order of events breaks a rule.
fn holds(design: &Design, bounds: &Bounds) -> bool {
    let start = Instant::now();
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let model = Saving { design: design.clone(), bounds: bounds.clone() };
    println!("{bounds:?}");
    let checker = model.checker().threads(cores.min(8)).spawn_bfs().join();
    report(&checker, start);
    let mut holds = true;
    for property in checker.model().properties() {
        let found = checker.discovery(property.name);
        match (property.expectation, found) {
            (Expectation::Always, Some(path)) => {
                show(property.name, path);
                holds = false;
            }
            (Expectation::Sometimes, None) => println!("  never happened: {}", property.name),
            _ => {}
        }
    }
    println!("  {}", if holds { "no rule was broken" } else { "NOT AS EXPECTED" });
    holds
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let runs = |part: &str| args.first().is_none_or(|only| only == part);
    let fixed = Design { drops_cache: true, ..Default::default() };
    let mut good = true;

    if runs("faults") {
        let bounds =
            Bounds { saves: 2, merges: true, failed_syncs: 1, full_disks: 1, background_errors: 0, restarts: 2 };
        let faults = [
            ("a failure is confirmed", THERE, Design { confirms_failure: true, ..fixed.clone() }),
            ("no sync", THERE, Design { skips_sync: true, ..fixed.clone() }),
            ("a torn frame, as each has one slot", THERE, Design { one_slot: true, ..fixed.clone() }),
            ("no second write after a failed sync", THERE, Design { forgets_failed_frames: true, ..fixed.clone() }),
            ("the commit marker is erased first", WHOLE, Design { erases_commit_first: true, ..fixed.clone() }),
            ("recovery undoes nothing", WHOLE, Design { undoes_nothing: true, ..fixed.clone() }),
            ("a restart trusts the cache after a failed sync", THERE, Design::default()),
        ];
        for (name, rule, design) in faults {
            good &= finds_fault(name, rule, &design, &bounds);
        }
    }
    if runs("design") {
        let all = [[1, 1, 1, 0, 0, 1], [2, 1, 0, 0, 0, 1], [2, 0, 1, 1, 1, 2], [0, 1, 1, 0, 0, 2]];
        let one: Vec<u8> = args.iter().skip(1).map(|arg| arg.parse().unwrap()).collect();
        let one: Option<[u8; 6]> = one.try_into().ok();
        for [saves, merges, failed_syncs, full_disks, background_errors, restarts] in
            one.map_or(all.to_vec(), |one| vec![one])
        {
            let merges = merges > 0;
            let bounds = Bounds { saves, merges, failed_syncs, full_disks, background_errors, restarts };
            good &= holds(&fixed, &bounds);
        }
    }
    if !good {
        std::process::exit(1);
    }
}
