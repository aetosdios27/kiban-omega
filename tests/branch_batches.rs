//! Forking and merging many branches with one call.

use std::io::{self, ErrorKind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use kiban_omega::branch::{BranchId, BranchKind, MAIN_BRANCH_ID};
use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::security::{ProvenanceDraft, TrustTier};
use kiban_omega::sim::SimBackend;
use kiban_omega::wal::{FRAME_SIZE, StorageBackend};

const LANES: usize = 4;
const AGENT: u32 = 17;
type Frame = [u8; FRAME_SIZE];

/// A disk that counts its `fdatasync` calls. Nothing flushes in the background.
struct Disk {
    sim: SimBackend,
    syncs: AtomicUsize,
}

impl Disk {
    fn new(sim: SimBackend) -> Arc<Self> {
        Arc::new(Self { sim, syncs: AtomicUsize::new(0) })
    }

    fn syncs(&self) -> usize {
        self.syncs.swap(0, Ordering::Relaxed)
    }

    fn after_power_cut(&self) -> Db {
        open(&Self::new(self.sim.crash_and_reboot(11)))
    }
}

impl StorageBackend for Disk {
    fn write_frame(&self, lane: u16, at: u64, frame: &Frame) -> io::Result<()> {
        self.sim.write_frame(lane, at, frame)
    }
    fn fdatasync_lane(&self, lane: u16) -> io::Result<()> {
        self.syncs.fetch_add(1, Ordering::Relaxed);
        self.sim.fdatasync_lane(lane)
    }
    fn read_frame(&self, lane: u16, at: u64, out: &mut Frame) -> io::Result<bool> {
        self.sim.read_frame(lane, at, out)
    }
    fn lane_frame_count(&self, lane: u16) -> io::Result<u64> {
        self.sim.lane_frame_count(lane)
    }
    fn write_parity_frame(&self, lane: u16, stripe: u64, frame: &Frame) -> io::Result<()> {
        self.sim.write_parity_frame(lane, stripe, frame)
    }
    fn fdatasync_parity(&self, lane: u16) -> io::Result<()> {
        self.syncs.fetch_add(1, Ordering::Relaxed);
        self.sim.fdatasync_parity(lane)
    }
    fn read_parity_frame(&self, lane: u16, stripe: u64, out: &mut Frame) -> io::Result<bool> {
        self.sim.read_parity_frame(lane, stripe, out)
    }
    fn truncate_lane(&self, lane: u16, data: u64, parity: u64) -> io::Result<()> {
        self.sim.truncate_lane(lane, data, parity)
    }
}

type Db = KibanOmega<Disk>;

fn open(disk: &Arc<Disk>) -> Db {
    let opts = KibanOmegaOptions { num_lanes: LANES, ..Default::default() };
    Db::open_with_backend(Arc::clone(disk), opts).unwrap()
}

fn put(db: &Db, branch: BranchId, text: &str, fact: Option<&str>) {
    let draft = ProvenanceDraft::new(TrustTier::VerifiedAgent, "test");
    db.put_memory_on_branch(branch, "", text, &[1., 0.], &[], 0., 1., 1., fact, Bitemporal::point(1.), draft)
        .unwrap();
}

fn base(db: &Db, text: &str, fact: Option<&str>) -> MemoryId {
    db.put_memory_cognitive(AGENT, text, &[1., 0.], &[], 0., 1., 0., fact).unwrap().0
}

fn texts(db: &Db) -> Vec<String> {
    let mut texts: Vec<_> = (db.embedding_dims().iter())
        .map(|&(agent, id, _)| db.blame_memory(agent, id).unwrap().safe_text)
        .collect();
    texts.sort();
    texts
}

#[test]
fn a_batch_of_forks_sees_one_state_of_main_and_stays_isolated() {
    let db = open(&Disk::new(SimBackend::new(LANES)));
    let old = base(&db, "background story", None);
    let alone = db.fork_memory_branch(AGENT, "alone");
    let ids = db.fork_memory_branches(AGENT, "path ", 1000).unwrap();
    assert!(ids[0] > alone && ids.windows(2).all(|w| w[0] < w[1]));
    assert!(ids.iter().all(|id| id >> 32 == u64::from(AGENT)));
    assert!(db.fork_memory_branches(AGENT, "none", 0).unwrap().is_empty());
    assert_eq!(
        db.fork_memory_branches(AGENT, "too many", 1 << 32).unwrap_err().to_string(),
        "branch IDs exhausted"
    );

    let infos = db.list_memory_branches(AGENT);
    assert_eq!(infos.len(), 1001);
    assert_eq!((infos[0].name.as_str(), infos[1000].name.as_str()), ("alone", "path 999"));
    assert!(infos.iter().all(|i| i.kind == BranchKind::Speculative && i.delta_count == 0));
    assert!(infos.iter().all(|i| i.lthash_bytes == infos[0].lthash_bytes));

    put(&db, ids[500], "private discovery", None);
    let hits = |id| {
        let hits = db.search_memory_branch(id, "private discovery background", &[], 2., 9, HybridWeights::default());
        hits.unwrap().len()
    };
    assert_eq!((hits(ids[500]), hits(ids[499]), hits(ids[501])), (2, 1, 1));
    db.delete_memory_on_branch(ids[7], old).unwrap();
    assert_eq!((hits(ids[7]), hits(ids[8])), (0, 1));
    assert_eq!(texts(&db), ["background story"]);
    assert_eq!(db.diff_two_memory_branches(ids[500], ids[8]).unwrap().entries.len(), 1);
    assert_eq!(db.diff_two_memory_branches(ids[8], ids[9]).unwrap().entries.len(), 0);

    for &id in &ids {
        db.discard_memory_branch(id).unwrap();
    }
    let new = db.fork_memory_branches(AGENT, "new ", 1000).unwrap();
    for (&stale, &new) in ids.iter().zip(&new) {
        assert_ne!(stale, new);
        assert_eq!(db.discard_memory_branch(stale).unwrap_err().kind(), ErrorKind::NotFound);
        assert_eq!(db.diff_memory_branch(stale).unwrap_err().kind(), ErrorKind::NotFound);
        assert_eq!(db.merge_memory_branch(stale).unwrap_err().kind(), ErrorKind::NotFound);
    }
    assert_eq!(db.list_memory_branches(AGENT).len(), 1001);
}

#[test]
fn one_sync_makes_a_whole_batch_durable() {
    let disk = Disk::new(SimBackend::new(LANES));
    let db = open(&disk);
    let old = base(&db, "to be replaced", None);
    let ids = db.fork_memory_branches(AGENT, "winner ", 200).unwrap();
    for (i, &id) in ids.iter().enumerate() {
        put(&db, id, &format!("discovery {i:03}"), Some(&format!("slot {i}")));
    }
    db.delete_memory_on_branch(ids[9], old).unwrap();
    disk.syncs();
    let results = db.merge_memory_branches(&ids);
    assert_eq!(disk.syncs(), 1);
    assert_eq!(results.len(), 200);
    for (&id, result) in ids.iter().zip(&results) {
        let outcome = result.as_ref().unwrap();
        assert_eq!((outcome.branch_id, outcome.merged_memory_ids.len()), (id, 1));
    }
    let expected: Vec<_> = (0..200).map(|i| format!("discovery {i:03}")).collect();
    let recovered = disk.after_power_cut();
    assert_eq!(texts(&recovered), expected);
    for outcome in results.into_iter().flatten() {
        let report = recovered.blame_memory(AGENT, outcome.merged_memory_ids[0]).unwrap();
        assert_eq!(report.commitment_valid, Some(true));
    }

    // The single calls get by with one as well, also if they delete something.
    let id = db.fork_memory_branch(AGENT, "single");
    put(&db, id, "another discovery", Some("slot 3"));
    db.merge_memory_branch(id).unwrap();
    assert_eq!(disk.syncs(), 1);
    let id = db.fork_tainted_branch(AGENT, "web", TrustTier::UntrustedExternal, "web").unwrap();
    put(&db, id, "a page", None);
    let digest = db.diff_memory_branch(id).unwrap().diff_digest;
    db.promote_tainted_branch(id, digest, TrustTier::HumanSigned, "reviewer").unwrap();
    assert_eq!(disk.syncs(), 1);
    // Nothing to write, nothing to wait for.
    let id = db.fork_memory_branch(AGENT, "empty");
    assert_eq!(db.merge_memory_branches(&[id])[0].as_ref().unwrap().keys_applied, 0);
    assert!(db.merge_memory_branches(&[]).is_empty());
    assert_eq!(disk.syncs(), 0);
    let recovered = texts(&disk.after_power_cut());
    assert_eq!(recovered.len(), 201);
    assert!(["another discovery", "a page"].iter().all(|t| recovered.iter().any(|r| r == t)));
    assert!(!recovered.iter().any(|r| r == "discovery 003"));
}

#[test]
fn a_batch_over_several_agents_syncs_each_lane_once() {
    let disk = Disk::new(SimBackend::new(LANES));
    let db = open(&disk);
    let mut ids = Vec::new();
    for round in 0..5 {
        for agent in 0..6 {
            let id = db.fork_memory_branch(agent, "winner");
            put(&db, id, &format!("agent {agent} found {round}"), None);
            ids.push(id);
        }
    }
    disk.syncs();
    assert!(db.merge_memory_branches(&ids).iter().all(Result::is_ok));
    assert_eq!(disk.syncs(), LANES);
    let recovered = disk.after_power_cut();
    assert_eq!(texts(&recovered).len(), 30);
    assert_eq!(texts(&recovered), texts(&db));
}

#[test]
fn refused_branches_stay_and_do_not_hold_up_the_others() {
    let disk = Disk::new(SimBackend::new(LANES));
    let db = open(&disk);
    let clean = db.fork_memory_branches(AGENT, "clean ", 2).unwrap();
    put(&db, clean[0], "first discovery", None);
    put(&db, clean[1], "second discovery", None);
    let tainted = db.fork_tainted_branch(AGENT, "web", TrustTier::UntrustedExternal, "web").unwrap();
    put(&db, tainted, "poisoned", None);
    let empty = db.fork_tainted_branch(AGENT, "mail", TrustTier::TaintedSession, "mail").unwrap();
    let stale = db.fork_memory_branch(AGENT, "stale");
    db.discard_memory_branch(stale).unwrap();
    let review = db.diff_memory_branch(tainted).unwrap();

    let ids = [tainted, clean[0], stale, MAIN_BRANCH_ID, clean[0], empty, 5 << 32 | 1, clean[1]];
    let results = db.merge_memory_branches(&ids);
    let kinds = results.iter().map(|r| r.as_ref().err().map(io::Error::kind));
    let (denied, missing) = (Some(ErrorKind::PermissionDenied), Some(ErrorKind::NotFound));
    assert_eq!(
        kinds.collect::<Vec<_>>(),
        [denied, None, missing, Some(ErrorKind::InvalidInput), missing, denied, missing, None]
    );
    for db in [&db, &disk.after_power_cut()] {
        assert_eq!(texts(db), ["first discovery", "second discovery"]);
        let hits = db.search_cognitive(AGENT, "poisoned", &[], 2., 9, HybridWeights::default());
        assert!(hits.iter().all(|h| !db.blame_memory(AGENT, h.memory_id).unwrap().safe_text.contains("poisoned")));
    }
    // Both quarantines are as they were, and the reviewed digest still holds.
    let left: Vec<_> = db.list_memory_branches(AGENT).iter().map(|b| b.branch_id).collect();
    assert_eq!(left, [tainted, empty]);
    assert_eq!(db.diff_memory_branch(tainted).unwrap(), review);
    let promoted = db
        .promote_tainted_branch(tainted, review.diff_digest, TrustTier::HumanSigned, "reviewer")
        .unwrap();
    assert_eq!(promoted.keys_applied, 1);
}

#[test]
fn conflicting_branches_in_a_batch_leave_the_newest_change_in_any_order() {
    let run = |order: [usize; 3]| {
        let disk = Disk::new(SimBackend::new(LANES));
        let db = open(&disk);
        let old = base(&db, "to be deleted", None);
        let ids = db.fork_memory_branches(AGENT, "rival ", 3).unwrap();
        db.delete_memory_on_branch(ids[0], old).unwrap();
        for (i, &id) in ids.iter().enumerate() {
            put(&db, id, &format!("rival {i}"), Some("capital"));
            put(&db, id, &format!("own {i}"), None);
        }
        db.delete_memory_on_branch(ids[2], old).unwrap();
        disk.syncs();
        let results = db.merge_memory_branches(&order.map(|i| ids[i]));
        assert_eq!(disk.syncs(), 1);
        let outcomes: Vec<_> = results.into_iter().map(Result::unwrap).collect();
        // Everybody's changes are accounted for.
        for outcome in &outcomes {
            let changes = if outcome.branch_id == ids[1] { 2 } else { 3 };
            assert_eq!(outcome.keys_applied + outcome.keys_superseded, changes);
        }
        let expected = ["own 0", "own 1", "own 2", "rival 2"];
        assert_eq!(texts(&db), expected);
        assert_eq!(texts(&disk.after_power_cut()), expected);
        let superseded: usize = outcomes.iter().map(|o| o.keys_superseded).sum();
        (superseded, outcomes[2].post_merge_lthash.clone())
    };
    let (in_order, hash) = run([0, 1, 2]);
    assert_eq!(in_order, 0);
    let (reversed, same) = run([2, 1, 0]);
    assert_eq!((reversed, &same), (3, &hash));
    assert_eq!(run([1, 2, 0]).1, hash);
}

#[test]
fn a_batch_does_the_same_as_one_merge_after_the_other() {
    let run = |batch: bool| {
        let db = open(&Disk::new(SimBackend::new(LANES)));
        let olds: Vec<_> = (0..8).map(|i| base(&db, &format!("old {i}"), Some(&format!("fact {i}")))).collect();
        let ids = db.fork_memory_branches(AGENT, "b", 24).unwrap();
        for (i, &id) in ids.iter().enumerate() {
            put(&db, id, &format!("new {i}"), Some(&format!("fact {}", i % 10)));
            if i % 3 == 0 {
                let _ = db.delete_memory_on_branch(id, olds[(i + 3) % 8]);
            }
        }
        let outcomes: Vec<_> = if batch {
            db.merge_memory_branches(&ids).into_iter().map(Result::unwrap).collect()
        } else {
            ids.iter().map(|&id| db.merge_memory_branch(id).unwrap()).collect()
        };
        let counts = |o: &kiban_omega::branch::BranchMergeOutcome| {
            (o.branch_id, o.keys_applied, o.keys_superseded, o.tombstones_applied, o.merged_memory_ids.len())
        };
        (outcomes.iter().map(counts).collect::<Vec<_>>(), texts(&db))
    };
    assert_eq!(run(true), run(false));
}

#[test]
fn threads_fork_write_and_merge_batches_of_one_agent() {
    let disk = Disk::new(SimBackend::new(LANES));
    let db = open(&disk);
    std::thread::scope(|scope| {
        for t in 0..8 {
            let db = &db;
            scope.spawn(move || {
                for round in 0..10 {
                    let ids = db.fork_memory_branches(AGENT, "b", 20).unwrap();
                    for (i, &id) in ids.iter().enumerate().take(10) {
                        put(db, id, &format!("{t} {round} {i}"), None);
                    }
                    let (merged, dropped) = ids.split_at(5);
                    if round % 2 == 0 {
                        assert!(db.merge_memory_branches(merged).iter().all(Result::is_ok));
                    } else {
                        merged.iter().for_each(|&id| drop(db.merge_memory_branch(id).unwrap()));
                    }
                    dropped.iter().for_each(|&id| db.discard_memory_branch(id).unwrap());
                }
            });
        }
    });
    assert!(db.list_memory_branches(AGENT).is_empty());
    let mut expected: Vec<_> = (0..8 * 10 * 5)
        .map(|n| format!("{} {} {}", n / 50, n / 5 % 10, n % 5))
        .collect();
    expected.sort();
    assert_eq!(texts(&disk.after_power_cut()), expected);
}
