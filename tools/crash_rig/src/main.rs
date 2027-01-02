//! Tries to make the real engine lose what it confirmed.
//!
//! `cargo run --release -- run [seconds] [seed]` random work, disk errors, kills and power cuts
//! `cargo run --release -- sweep [calls] [stores]` each call to the disk fails or is the last, in turn
//! `cargo run --release -- wreck [seconds] [seed]` spoils each kind of file of a store that was closed in order
//! `cargo run --release -- prove [seconds]` breaks the rig and the engine, and fails if nobody notices
//! `cargo run --release -- show <log>` what a log kept in `~/.cache/kiban-crash-rig/findings` says
//!
//! `KIBAN_RIG_GENTLE=1` puts bad bytes only into stores that never saw a crash.
//! Order between threads is not fixed, so a seed may need some attempts to fail again.
//!
//! Not covered: errors when reading, `io_uring`, file systems with less than POSIX, real drives,
//! the Python and MCP layers. Linux on x86-64 only.

mod model;
mod prove;
mod shim;
mod work;
mod wreck;

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::SeqCst;
use std::time::{Duration, Instant};

use kiban_omega::wal::{FRAME_SIZE, PARITY_STRIPE_K};

use prove::Tamper;
use model::{Event, Luck, Model, given, list};
use shim::{Fault, Hits, KILL};
use work::{Config, History, Session};

/// splitmix64
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Less than `n`.
    pub fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next()) * u128::from(n)) >> 64) as u64
    }
}

/// What a batch of trials saw.
#[derive(Clone, Default)]
pub struct Tally {
    pub counts: BTreeMap<String, u64>,
    pub findings: Vec<String>,
}

impl Tally {
    pub fn add(&mut self, what: &str, n: u64) {
        *self.counts.entry(what.into()).or_default() += n;
    }
    pub fn get(&self, what: &str) -> u64 {
        self.counts.get(what).copied().unwrap_or(0)
    }
    fn save(&self, path: &Path) {
        let mut out = String::new();
        for (what, n) in &self.counts {
            out.push_str(&format!("count\t{n}\t{what}\n"));
        }
        for finding in &self.findings {
            out.push_str(&format!("finding\t{}\n", finding.replace('\n', " ")));
        }
        std::fs::write(path, out).unwrap();
    }
    fn load(&mut self, path: &Path) -> bool {
        let Ok(text) = std::fs::read_to_string(path) else { return false };
        for line in text.lines() {
            match line.split_once('\t').unwrap() {
                ("count", rest) => {
                    let (n, what) = rest.split_once('\t').unwrap();
                    self.add(what, n.parse().unwrap());
                }
                (_, finding) => self.findings.push(finding.into()),
            }
        }
        true
    }
}

/// How a trial goes, if not at random.
#[derive(Clone, Debug)]
pub enum Plan {
    Random,
    /// These in the first life, then a clean second one.
    Sweep(Vec<Fault>),
    /// One life without faults, closed in order. Then files are spoiled.
    Wreck,
}

/// What a whole run has in common.
#[derive(Clone, Default)]
pub struct Setup {
    pub cheat: Option<String>,
    /// Damages what the checker gets to see, which it has to notice.
    pub tamper: Option<Tamper>,
    /// Bad bytes only in stores that never saw a crash.
    pub gentle: bool,
    /// Every store has the hot tier.
    pub hot: bool,
}

/// Runs `body` in a process of its own, and returns how that ended.
fn in_child(err: &Path, seconds: u32, body: impl FnOnce()) -> i32 {
    unsafe {
        let pid = libc::fork();
        assert!(pid >= 0);
        if pid == 0 {
            let err = std::ffi::CString::new(err.to_str().unwrap()).unwrap();
            let fd = libc::creat(err.as_ptr(), 0o600);
            libc::dup2(fd, 2);
            libc::alarm(seconds);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
            shim::stop(if ended.is_ok() { 0 } else { 101 });
        }
        let mut status = 0;
        assert_eq!(libc::waitpid(pid, &raw mut status, 0), pid);
        if libc::WIFEXITED(status) { libc::WEXITSTATUS(status) } else { -libc::WTERMSIG(status) }
    }
}

/// For a hang, seconds without any progress. A deadline that only ends a hang.
const PATIENCE: u64 = 10;

fn watchdog() {
    std::thread::spawn(|| {
        let (mut last, mut since) = (0, Instant::now());
        loop {
            std::thread::sleep(Duration::from_millis(200));
            let now = shim::PROGRESS.load(SeqCst);
            if now != last {
                (last, since) = (now, Instant::now());
            } else if since.elapsed() > Duration::from_secs(PATIENCE) {
                shim::mark("hangs");
                shim::stop(0);
            }
        }
    });
}

struct Trial<'a> {
    seed: u64,
    setup: &'a Setup,
    dir: PathBuf,
    config: Config,
    tally: &'a mut Tally,
    story: Vec<String>,
    /// Whether the cheat, if there is one, has done anything yet.
    cheated: bool,
}

impl Trial<'_> {
    /// There is a cheat, and it had nothing to do with what happened so far.
    fn innocent(&self) -> bool {
        self.setup.cheat.is_some() && !self.cheated
    }

    fn finding(&mut self, what: &str) {
        let real = if self.innocent() { "WITHOUT THE CHEAT: " } else { "" };
        let name = what.split(':').next().unwrap().to_string();
        self.tally.add(&format!("finding {name}"), 1);
        if self.tally.findings.len() < 20 {
            self.tally.findings.push(format!("seed {}: {real}{what} | {:?} | {}", self.seed, self.config, self.story.join("; ")));
        }
    }

    /// Opens what is in `dir` in a new process, and has it checked.
    fn check(&mut self, history: &History, dir: &Path, twice: bool, parity: bool) -> bool {
        let mut told = history.clone();
        // Whether the check has to fail, if the rig is any good.
        let must = self.setup.tamper.is_some_and(|t| t.apply(dir, &mut told, &mut Rng::new(self.seed ^ self.tally.get("disks checked"))));
        let (history, tamper) = (&told, self.setup.tamper);
        let (says, err, config) = (self.dir.join("says"), self.dir.join("check.err"), self.config);
        let _ = std::fs::remove_file(&says);
        let end = in_child(&err, if tamper == Some(Tamper::Hang) { 1 } else { 30 }, || {
            match tamper {
                Some(Tamper::Abort) => std::process::abort(),
                Some(Tamper::Panic) => panic!("as asked"),
                Some(Tamper::Hang) => loop {
                    std::thread::sleep(Duration::from_secs(1));
                },
                _ => {}
            }
            let result = history.check(dir, config, twice, parity);
            std::fs::write(&says, result.err().unwrap_or("fine".into())).unwrap();
        });
        self.tally.add("disks checked", 1);
        self.tally.add("confirmed saves asked for", history.confirmed());
        let said = std::fs::read_to_string(&says).unwrap_or_default();
        let problem = match (end, said.as_str()) {
            (0, "fine") => None,
            (0, problem) if !problem.is_empty() => Some(problem.to_string()),
            (-14, _) => Some("HANG: while opening or checking".into()),
            _ => {
                let err = std::fs::read_to_string(&err).unwrap_or_default();
                let err: Vec<_> = err.lines().filter(|l| !l.trim().is_empty()).take(4).collect();
                Some(format!("CRASH: the process that opens it ended with {end}: {}", err.join(" ")))
            }
        };
        if must {
            self.tally.add("lies told", 1);
            self.tally.add("lies believed", u64::from(problem.is_none()));
        }
        if let Some(problem) = &problem {
            self.finding(problem);
        }
        problem.is_none()
    }

    fn wreck(&mut self) {
        let mut rng = Rng::new(self.seed ^ 0xdead);
        let (store, log) = (self.dir.join("store"), self.dir.join("log"));
        std::fs::create_dir_all(&store).unwrap();
        let mut before = History::default();
        // The second life is in a store that was opened before.
        for life in 0..1 + rng.below(2) {
            let _ = std::fs::remove_file(&log);
            let mut model = Model::default();
            if life > 0 {
                std::fs::write(&log, given(&store)).unwrap();
                Event::decode_all(&std::fs::read(&log).unwrap(), |_, e| model.apply(&e));
            }
            let session = Session { seed: rng.next(), ops: 5 + rng.below(80), lasting: false, clean_end: true, cold: true };
            let (history, config) = (before.clone(), self.config);
            in_child(&self.dir.join("live.err"), 60, || {
                shim::DIRECT.store(config.direct, SeqCst);
                shim::watch(store.to_str().unwrap(), log.to_str().unwrap(), &model, vec![], None);
                work::live(&store, config, &history, &session);
            });
            let mut whole = false;
            Event::decode_all(&shim::read_log(log.to_str().unwrap()), |_, e| whole |= matches!(&e, Event::Mark(m) if m == "whole"));
            if !whole {
                return self.finding("NOT CLOSED: without any fault");
            }
            before = history_at(&before, &log, usize::MAX);
        }
        self.tally.add("saves confirmed", before.confirmed());
        let good = wreck::read(&store);
        let (says, err, disk) = (self.dir.join("says"), self.dir.join("check.err"), self.dir.join("cut"));
        if good.get("kiban_omega.meta").is_some_and(|meta| meta.len() >= 16) {
            // The superblock checksum covers its magic and lane count. A bad one has to be refused.
            let mut bad = good.clone();
            bad.get_mut("kiban_omega.meta").unwrap()[12] ^= 1;
            wreck::write(&disk, &bad);
            match wreck::judge(&disk, &says, &err, &before, self.config, &bad) {
                wreck::Outcome::Refused => self.tally.add("meta checksum refused", 1),
                wreck::Outcome::Whole => {
                    self.finding("ACCEPTED DAMAGED: kiban_omega.meta with a bad checksum");
                }
                wreck::Outcome::Bad(problem) => self.finding(&problem),
            }
        }
        for i in 0..28 {
            let way = i % wreck::WAYS.len();
            let mut bad = good.clone();
            let Some((kind, place)) = wreck::spoil(&mut bad, way, &mut rng) else { return };
            wreck::write(&disk, &bad);
            let what = format!("{kind}, {}", wreck::WAYS[way]);
            self.tally.add("files spoiled", 1);
            match wreck::judge(&disk, &says, &err, &before, self.config, &bad) {
                wreck::Outcome::Whole => self.tally.add(&format!("came back whole: {what}"), 1),
                wreck::Outcome::Refused => self.tally.add(&format!("refused: {what}"), 1),
                wreck::Outcome::Bad(problem) => {
                    let short = problem.split(':').next().unwrap();
                    self.tally.add(&format!("BAD {short}: {what}"), 1);
                    if self.tally.get(&format!("BAD {short}: {what}")) == 1 {
                        self.tally.findings.push(format!("{what}: {problem} | seed {} | {place} | {:?}", self.seed, self.config));
                    }
                }
            }
        }
    }

    fn run(&mut self, plan: &Plan) {
        if matches!(plan, Plan::Wreck) {
            return self.wreck();
        }
        let mut rng = Rng::new(self.seed ^ 0x7e57);
        let (mut store, mut log) = (self.dir.join("store0"), self.dir.join("log0"));
        std::fs::create_dir_all(&store).unwrap();
        let mut before = History::default();
        let mut model = Model::default();
        let mut done = 0;
        // A failed sync leaves data in the page cache that the disk does not have. A later
        // open has to read the disk, so a bad byte after it must still be repairable.
        let mut pending_failed_sync = false;
        let mut failed_parity_syncs: Vec<String> = Vec::new();
        let mut pending_parity_files: Vec<(u64, String)> = Vec::new();
        let lives = if matches!(plan, Plan::Random) { 1 + rng.below(4) } else { 2 };
        for life in 0..lives {
            pending_parity_files.retain(|(ino, _)| model.holds_inode(*ino));
            let before_open = pending_parity_files.clone();
            let faults = match plan {
                Plan::Sweep(faults) if life == 0 => faults.clone(),
                Plan::Sweep(_) => vec![],
                Plan::Random => random_faults(&mut rng),
                Plan::Wreck => unreachable!(),
            };
            let cold = matches!(plan, Plan::Sweep(_) | Plan::Wreck) || rng.below(2) == 0;
            let session = Session {
                seed: rng.next(),
                ops: if matches!(plan, Plan::Random) { 4 + rng.below(40) } else { 14 },
                lasting: faults.iter().any(|f| f.last == u64::MAX),
                clean_end: matches!(plan, Plan::Sweep(_)) || rng.below(3) == 0,
                cold,
            };
            self.story.push(format!("life {life}: {} operations, {faults:?}, {}", session.ops, if session.clean_end { "closed" } else { "killed" }));
            let (history, config, cheat) = (history_at(&before, &log, usize::MAX), self.config, self.setup.cheat.clone());
            let err = self.dir.join("live.err");
            let begun = Instant::now();
            let end = in_child(&err, 60, || {
                shim::DIRECT.store(config.direct, SeqCst);
                shim::watch(store.to_str().unwrap(), log.to_str().unwrap(), &model, faults, cheat);
                std::panic::set_hook(Box::new(|info| shim::mark(&format!("panic {info}").replace('\n', " "))));
                watchdog();
                work::live(&store, config, &history, &session);
                let fired = shim::FIRED.load(SeqCst);
                shim::mark(&format!("fired {fired}"));
            });
            self.tally.add("lives", 1);
            self.tally.add("lives longer than 3 s", u64::from(begun.elapsed().as_secs() >= 3));

            // What happened, in order.
            let bytes = shim::read_log(log.to_str().unwrap());
            let (mut total, mut confirms, mut failed, mut problems, mut whole) = (0, Vec::new(), 0, Vec::new(), false);
            let mut failed_sync = false;
            let mut opened = false;
            Event::decode_all(&bytes, |i, event| {
                total = i + 1;
                if i < done {
                    return;
                }
                match &event {
                    Event::SyncFailed { .. } => failed_sync = true,
                    Event::Forget { ino, .. } => {
                        pending_parity_files.retain(|(file, _)| file != ino);
                    }
                    Event::Mark(mark) if mark.starts_with("failed-sync ") => {
                        let mut words = mark.split(' ');
                        if let Some(rel) = words.nth(1)
                            && rel.ends_with(".par")
                        {
                            if !failed_parity_syncs.iter().any(|p| p == rel) {
                                failed_parity_syncs.push(rel.to_string());
                            }
                            if let Some(ino) = words.next().and_then(|n| n.parse::<u64>().ok())
                                && !pending_parity_files.iter().any(|(file, _)| *file == ino)
                            {
                                pending_parity_files.push((ino, rel.to_string()));
                            }
                        }
                    }
                    Event::Seen(call) => {
                        self.tally.add(&format!("call {call}"), 1);
                        failed += u64::from(call.ends_with(" FAILED"));
                    }
                    Event::Mark(mark) => match mark.split(' ').next().unwrap() {
                        "opened" => opened = true,
                        "confirmed" => confirms.push(i + 1),
                        "whole" => whole = true,
                        "killed" => self.tally.add("killed at a call", 1),
                        "cheated" => self.cheated = true,
                        "hangs" => problems.push(("HANG", "nothing moves any more".to_string())),
                        "panic" => problems.push(("PANIC", mark.clone())),
                        "cannot-open" => problems.push(("CANNOT OPEN", mark.clone())),
                        _ => {}
                    },
                    _ => {}
                }
            });
            pending_failed_sync |= failed_sync;
            self.tally.add("faults that hit", failed);
            self.tally.add("lives with a fault that hit", u64::from(failed > 0));
            self.tally.add("saves confirmed", confirms.len() as u64);
            if opened && before_open.iter().any(|(ino, _)| pending_parity_files.iter().any(|(f, _)| f == ino)) {
                self.finding("NOT DROPPED: a parity file with a failed sync was not read from the disk on open");
                self.keep(&store, &log);
                return;
            }
            if end != 0 && problems.is_empty() {
                let err = std::fs::read_to_string(&err).unwrap_or_default();
                problems.push(("CRASH", format!("the process ended with {end}: {}", err.lines().take(3).collect::<Vec<_>>().join(" "))));
            }
            for (kind, problem) in problems {
                if failed == 0 || matches!(kind, "PANIC" | "HANG" | "CRASH") {
                    let when = if failed == 0 { "without any fault" } else { "after a fault" };
                    self.finding(&format!("{kind}: {when}: {problem}"));
                    self.keep(&store, &log);
                } else {
                    // Not data loss. Counted, and shown apart.
                    self.tally.add(&format!("after a fault {kind} {}", problem.chars().take(160).collect::<String>()), 1);
                }
            }

            // Power cuts: at random moments, and right after confirmations, when most is at stake.
            let mut at: Vec<(usize, Luck)> = Vec::new();
            for _ in 0..3 {
                at.push((done + rng.below((total - done) as u64 + 1) as usize, luck(&mut rng)));
            }
            for _ in 0..3.min(confirms.len()) {
                at.push((confirms[rng.below(confirms.len() as u64) as usize], luck(&mut rng)));
            }
            at.push((total, Luck::Nothing));
            let goes_on = (rng.below(2) == 0 && matches!(plan, Plan::Random)).then(|| rng.below(at.len() as u64) as usize);
            let mut next = None;
            let mut order: Vec<usize> = (0..at.len()).collect();
            order.sort_by_key(|&i| at[i].0);
            let (mut now, mut reached) = (Model::default(), 0);
            let mut events = Vec::with_capacity(total);
            Event::decode_all(&bytes, |_, event| events.push(event));
            for i in order {
                let (moment, luck) = at[i];
                events[reached..moment].iter().for_each(|e| now.apply(e));
                reached = moment;
                let history = history_of(&before, &events[..moment]);
                let disk = self.dir.join("cut");
                let _ = std::fs::remove_dir_all(&disk);
                let risk = now.at_risk();
                now.cut(&disk, luck, &mut rng);
                self.tally.add("power cuts", 1);
                self.tally.add("power cuts with something unsafe", u64::from(risk != (0, 0)));
                if goes_on == Some(i) {
                    let (to, new_log) = (self.dir.join(format!("store{}", life + 1)), self.dir.join(format!("log{}", life + 1)));
                    std::fs::create_dir_all(&to).unwrap();
                    now.cut(&to, luck, &mut rng);
                    std::fs::write(&new_log, given(&to)).unwrap();
                    next = Some((to, new_log, history.clone(), moment));
                }
                self.story.push(format!("cut at event {moment} of {total}, {luck:?}"));
                if !self.check(&history, &disk, rng.below(4) == 0, failed == 0) {
                    self.keep(&disk, &log);
                    return;
                }
                self.story.pop();
            }
            events[reached..].iter().for_each(|e| now.apply(e));
            if let Err(why) = now.explains(&store) {
                self.finding(&format!("BLIND: {why}"));
                self.keep(&store, &log);
                return;
            }
            let gap = now.unsettled();
            if gap > 0 {
                self.tally.add("killed right after a failed sync", 1);
                self.story.push(format!("{gap} files had a failed sync that the engine had not dealt with yet"));
            }
            // A kill without a power cut.
            let disk = self.dir.join("cut");
            let _ = std::fs::remove_dir_all(&disk);
            copy(&store, &disk);
            self.story.push("killed, power stays on".into());
            if !self.check(&history_of(&before, &events), &disk, false, failed == 0) {
                self.keep(&disk, &log);
                return;
            }
            self.story.pop();
            // One bad byte on the drive. What was closed in order has to come back whole.
            let failed_sync = failed_sync || pending_failed_sync;
            if self.config.parity
                && whole
                && (failed == 0 || failed_sync)
                && (life == 0 || !self.setup.gentle || pending_failed_sync)
            {
                for _ in 0..2 {
                    let disk = self.dir.join("cut");
                    let _ = std::fs::remove_dir_all(&disk);
                    now.cut(&disk, Luck::Nothing, &mut rng);
                    let Some(what) = rot(&disk, &mut rng) else { break };
                    self.tally.add("disks with a bad byte", 1);
                    self.story.push(what);
                    if !self.check(&history_of(&before, &events), &disk, true, failed == 0) {
                        self.keep(&disk, &log);
                        return;
                    }
                    self.story.pop();
                }
                if !failed_parity_syncs.is_empty() {
                    let disk = self.dir.join("cut");
                    let _ = std::fs::remove_dir_all(&disk);
                    now.cut(&disk, Luck::Nothing, &mut rng);
                    if let Some(what) = rot_parity_lane(&disk, &failed_parity_syncs, &mut rng) {
                        self.tally.add("disks with a bad parity stripe", 1);
                        self.story.push(what);
                        if !self.check(&history_of(&before, &events), &disk, true, false) {
                            self.keep(&disk, &log);
                            return;
                        }
                        self.story.pop();
                    }
                }
            }
            if let Some((to, new_log, history, moment)) = next {
                self.story.push(format!("power cut at event {moment}"));
                (store, log, before) = (to, new_log, history);
                model = Model::default();
                done = 0;
                pending_failed_sync = false;
                failed_parity_syncs.clear();
                pending_parity_files.clear();
                Event::decode_all(&std::fs::read(&log).unwrap(), |_, e| {
                    model.apply(&e);
                    done += 1;
                });
            } else {
                (model, done) = (now, total);
            }
        }
    }

    fn keep(&self, disk: &Path, log: &Path) {
        if (self.setup.cheat.is_some() && !self.innocent()) || self.setup.tamper.is_some() {
            return;
        }
        let to = home().join("findings").join(format!("seed-{}-{}", self.seed, std::process::id()));
        let _ = std::fs::remove_dir_all(&to);
        std::fs::create_dir_all(&to).unwrap();
        copy(disk, &to.join("disk"));
        let bytes = std::fs::read(log).unwrap();
        std::fs::write(to.join("log"), &bytes).unwrap();
        assert!(!bytes.is_empty());
        std::fs::write(to.join("story"), format!("{:#?}\n{:#?}", self.config, self.story)).unwrap();
    }
}

pub fn home() -> PathBuf {
    std::env::var_os("KIBAN_RIG_OUT").map_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/kiban-crash-rig"), PathBuf::from)
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    let mut files = Vec::new();
    list(from, from, &mut files);
    files.sort();
    for (path, dir) in files {
        if dir {
            std::fs::create_dir_all(to.join(&path)).unwrap();
        } else {
            std::fs::write(to.join(&path), std::fs::read(from.join(&path)).unwrap()).unwrap();
        }
    }
}

/// Changes one byte of a frame that has parity.
fn rot(dir: &Path, rng: &mut Rng) -> Option<String> {
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.retain(|p| {
        let name = p.file_name().unwrap().to_str().unwrap();
        name.starts_with("wal_lane_")
            && !name.contains(".seal.")
            && (name.ends_with(".log") || name.ends_with(".cold"))
            && p.metadata().unwrap().len() > 0
    });
    files.sort();
    let file = files.get(rng.below(files.len() as u64) as usize)?;
    let mut data = std::fs::read(file).unwrap();
    let used: Vec<usize> = (0..data.len() / 4096).filter(|i| data[i * 4096..][..4096].iter().any(|&b| b != 0)).collect();
    let at = used.get(rng.below(used.len() as u64) as usize)? * 4096 + rng.below(4096) as usize;
    data[at] ^= 1 << rng.below(8);
    std::fs::write(file, data).unwrap();
    Some(format!("bad byte {at} in {}", file.file_name().unwrap().to_str().unwrap()))
}

fn rot_parity_lane(dir: &Path, failed_parity: &[String], rng: &mut Rng) -> Option<String> {
    for par in failed_parity {
        let Some(lane) = par.strip_prefix("wal_lane_").and_then(|rest| rest.strip_suffix(".par")) else {
            continue;
        };
        for ext in ["log"] {
            let name = format!("wal_lane_{lane}.{ext}");
            let path = dir.join(&name);
            let Ok(mut data) = std::fs::read(&path) else { continue };
            if data.is_empty() {
                continue;
            }
            let stride = FRAME_SIZE * PARITY_STRIPE_K;
            let mut hit = false;
            for stripe in (0..data.len()).step_by(stride) {
                let end = (stripe + stride).min(data.len());
                for frame in (stripe..end).step_by(FRAME_SIZE) {
                    let frame_end = (frame + FRAME_SIZE).min(data.len());
                    if frame_end - frame == FRAME_SIZE && data[frame..frame_end].iter().any(|&b| b != 0) {
                        let at = frame + rng.below(FRAME_SIZE as u64) as usize;
                        data[at] ^= 1 << rng.below(8);
                        hit = true;
                        break;
                    }
                }
            }
            if hit {
                std::fs::write(&path, &data).unwrap();
                return Some(format!("a bad byte in each stripe of {name}"));
            }
        }
    }
    None
}

fn history_of(before: &History, events: &[Event]) -> History {
    let mut history = before.clone();
    for event in events {
        if let Event::Mark(mark) = event {
            history.apply(mark);
        }
    }
    history
}

fn history_at(before: &History, log: &Path, upto: usize) -> History {
    let mut history = before.clone();
    Event::decode_all(&shim::read_log(log.to_str().unwrap()), |i, event| {
        if let (true, Event::Mark(mark)) = (i < upto, &event) {
            history.apply(mark);
        }
    });
    history
}

fn luck(rng: &mut Rng) -> Luck {
    match rng.below(8) {
        0 | 1 => Luck::Nothing,
        2 => Luck::Everything,
        3 => Luck::OnlyData,
        4 => Luck::OnlyNames,
        _ => Luck::Dice,
    }
}

fn random_faults(rng: &mut Rng) -> Vec<Fault> {
    let n = [0, 1, 1, 2][rng.below(4) as usize];
    let scale = [20, 100, 300][rng.below(3) as usize];
    let first = 1 + rng.below(scale);
    let kill = match rng.below(12) {
        0..4 => Some(Fault { hits: Hits::Anything, first, last: first, errno: KILL, parity: false }),
        4 => Some(Fault { hits: Hits::Forgets, first: 1, last: 1, errno: KILL, parity: false }),
        _ => None,
    };
    (0..n)
        .map(|_| {
            let hits = [Hits::Syncs, Hits::Syncs, Hits::Writes, Hits::Names, Hits::Anything][rng.below(5) as usize];
            // As likely among the first ten calls as among the next hundred.
            let scale = [6, 30, 150][rng.below(3) as usize];
            let first = 1 + rng.below(scale);
            let last = match rng.below(4) {
                0 | 1 => first,
                2 => first + rng.below(6),
                _ => u64::MAX,
            };
            let errno = match (hits, rng.below(3)) {
                (Hits::Writes, 0) => 0,
                (_, 1) => libc::ENOSPC,
                _ => libc::EIO,
            };
            Fault { hits, first, last, errno, parity: false }
        })
        // The first that fits counts, so a kill comes before an error in the same call.
        .rev()
        .chain(kill)
        .rev()
        .collect()
}

pub fn trial(seed: u64, plan: &Plan, setup: &Setup, dir: &Path, tally: &mut Tally) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let mut config = Config::new(&mut Rng::new(seed));
    config.hot |= setup.hot;
    Trial { seed, setup, dir: dir.into(), config, tally, story: Vec::new(), cheated: false }.run(plan);
    tally.add("trials", 1);
    let _ = std::fs::remove_dir_all(dir);
}

/// Where trials keep their files. In RAM, if there is a place for that.
fn scratch() -> PathBuf {
    let shm = Path::new("/dev/shm");
    let root = if shm.is_dir() { shm.into() } else { std::env::temp_dir() };
    root.join(format!("kiban-crash-rig-{}", std::process::id()))
}

/// Runs trials on all workers until `jobs` says that there are no more.
pub fn many(workers: u64, jobs: impl Fn(u64) -> Option<(u64, Plan)>, enough: impl Fn(&Tally) -> bool, setup: &Setup) -> Tally {
    let root = scratch();
    std::fs::create_dir_all(&root).unwrap();
    let mut pids = Vec::new();
    for worker in 0..workers {
        let pid = unsafe { libc::fork() };
        if pid == 0 {
            let mut tally = Tally::default();
            let mut i = worker;
            let stop = root.join("stop");
            while let Some((seed, plan)) = jobs(i).filter(|_| !stop.exists()) {
                trial(seed, &plan, setup, &root.join(format!("worker{worker}")), &mut tally);
                if enough(&tally) {
                    std::fs::write(&stop, "").unwrap();
                    break;
                }
                i += workers;
            }
            tally.save(&root.join(format!("tally{worker}")));
            unsafe { libc::_exit(0) };
        }
        pids.push(pid);
    }
    let mut all = Tally::default();
    for (worker, pid) in pids.into_iter().enumerate() {
        unsafe { libc::waitpid(pid, std::ptr::null_mut(), 0) };
        if !all.load(&root.join(format!("tally{worker}"))) {
            all.add("finding RIG", 1);
            all.findings.push(format!("RIG: worker {worker} ended without a result"));
        }
    }
    let _ = std::fs::remove_dir_all(&root);
    all
}

fn report(all: &Tally, took: Duration) {
    println!("{:.0} s", took.as_secs_f64());
    for (what, n) in &all.counts {
        println!("{n:>12}  {what}");
    }
    for finding in &all.findings {
        println!("\nFOUND {finding}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let word = |i: usize| args.get(i).map(String::as_str);
    let number = |i: usize, or: u64| word(i).map_or(or, |w| w.parse().expect("a number"));
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get() as u64);
    let workers = std::env::var("KIBAN_RIG_WORKERS").map_or((cpus * 3 / 4).max(1), |n| n.parse().unwrap());
    let started = Instant::now();
    let setup = Setup { cheat: std::env::var("KIBAN_RIG_CHEAT").ok(), gentle: std::env::var_os("KIBAN_RIG_GENTLE").is_some(), ..Default::default() };
    let all = match word(0) {
        // Random lives, faults and power cuts, for so many seconds.
        Some("run") => {
            let seconds = number(1, 50);
            let base = number(2, std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()) << 24;
            println!("first seed {base}");
            many(workers, |i| (started.elapsed().as_secs() < seconds).then_some((base + i, Plan::Random)), |t| t.findings.len() >= 20, &setup)
        }
        // Files spoiled, for so many seconds.
        Some("wreck") => {
            let (seconds, base) = (number(1, 50), number(2, 1) << 24);
            many(workers, |i| (started.elapsed().as_secs() < seconds).then_some((base + i, Plan::Wreck)), |_| false, &setup)
        }
        // Each call fails once, the next one to fail is the one after it, and so on.
        Some("sweep") => many(workers, |i| sweep(i, number(1, 120), number(2, 4)), |t| t.findings.len() >= 20, &setup),
        Some("seed") => {
            let times = number(2, 1);
            if workers == 0 || times == 0 {
                eprintln!("seed needs at least one worker and one trial");
                std::process::exit(2);
            }
            many(workers, |i| (i < times).then_some((number(1, 0), Plan::Random)), |t| t.findings.len() >= 3, &setup)
        }
        // What a kept log says, to find out what went wrong.
        Some("show") => {
            Event::decode_all(&shim::read_log(word(1).expect("a log")), |i, event| println!("{i:>6} {}", event.brief()));
            return;
        }
        Some("prove") => std::process::exit(prove::prove(workers, number(1, 20))),
        _ => {
            eprintln!("usage: run [seconds] [seed] | sweep [calls] [stores] | seed <seed> [times] | show <log> | prove [seconds for each]");
            std::process::exit(2);
        }
    };
    let mut all = all;
    if word(0) == Some("wreck") {
        // Each worker has its own example.
        all.findings.sort();
        all.findings.dedup_by_key(|f| f.split(':').take(2).collect::<Vec<_>>().join(":"));
    }
    report(&all, started.elapsed());
    let _ = std::io::stdout().flush();
    let found = all.findings.len();
    let weak = if matches!(word(0), Some("wreck")) { vec![] } else { prove::weak(&all) };
    for reason in &weak {
        println!("THIS RUN PROVES NOTHING: {reason}");
    }
    std::process::exit(i32::from(found > 0 || !weak.is_empty()));
}

/// The `i`th job: which call fails, how, and in which store.
pub fn sweep(i: u64, calls: u64, stores: u64) -> Option<(u64, Plan)> {
    let kinds = [
        (Hits::Syncs, libc::EIO, false, false),
        (Hits::Syncs, libc::EIO, true, false),
        (Hits::Syncs, libc::EIO, true, true),
        (Hits::Writes, libc::ENOSPC, false, false),
        (Hits::Writes, libc::ENOSPC, true, false),
        (Hits::Writes, 0, false, false),
        (Hits::Names, libc::EIO, false, false),
        (Hits::Names, libc::ENOSPC, true, false),
        (Hits::Anything, KILL, false, false),
        // The sync fails, and then the process ends before it can do anything about that.
        (Hits::Forgets, KILL, false, false),
    ];
    let (kind, rest) = (i % kinds.len() as u64, i / kinds.len() as u64);
    let (store, call) = (rest % stores, rest / stores);
    let (hits, errno, lasting, parity) = kinds[kind as usize];
    let first = call + 1;
    let fault = Fault { hits, first, last: if lasting { u64::MAX } else { first }, errno, parity };
    let faults = match hits {
        Hits::Forgets => vec![Fault { hits: Hits::Syncs, errno: libc::EIO, ..fault }, Fault { first: 1, last: 1, ..fault }],
        _ => vec![fault],
    };
    (call < calls).then_some((1000 + store, Plan::Sweep(faults)))
}
