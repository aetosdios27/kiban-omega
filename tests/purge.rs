//! `purge_deleted` against crashes, failing drives and concurrent writes: nothing that was deleted
//! is left in any file once it returns, and nothing else is ever lost.

use std::collections::{BTreeMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::wal::backend::ColdExtentMeta;
use kiban_omega::wal::cold_segments::{ColdCommit, ColdManifest, ColdSegment};
use kiban_omega::wal::{FRAME_SIZE, FileBackend, StorageBackend, WalConfig, WalEngine};

type Frame = [u8; FRAME_SIZE];

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kiban_purge_{name}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// All files of a store by name.
type Files = BTreeMap<String, Vec<u8>>;

fn read_files(dir: &Path) -> Files {
    let mut files = Files::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        // Some come and go while others write.
        if let Ok(bytes) = std::fs::read(&path) {
            files.insert(path.file_name().unwrap().to_str().unwrap().to_string(), bytes);
        }
    }
    files
}

fn write_files(dir: &Path, files: &Files) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    for (name, bytes) in files {
        std::fs::write(dir.join(name), bytes).unwrap();
    }
}

/// The moments of a purge, as the engine asks its backend for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Step {
    /// Looks for a log that was replaced earlier: first, and again right before the rotation, when
    /// nobody else can write to the log any more.
    Look,
    Rotate,
    Stage,
    Commit,
    Drop,
    /// Of an ordinary compaction.
    Wipe,
}

type Hook = Box<dyn FnMut(Step, bool) -> io::Result<()> + Send>;

/// Passes everything on to the files, and tells `hook` before (`false`) and after (`true`) every
/// step. An error from it fails the step.
struct Watched {
    inner: FileBackend,
    hook: Mutex<Option<Hook>>,
    /// Hides segments, to write a store as versions before them did.
    old_format: bool,
    /// Lanes with frames in the log that are not synced.
    unsynced: [AtomicBool; LANES],
}

impl Watched {
    fn open(dir: &Path) -> Arc<Self> {
        Self::open_as(dir, false)
    }

    fn open_as(dir: &Path, old_format: bool) -> Arc<Self> {
        let inner = FileBackend::open(dir, LANES).unwrap();
        Arc::new(Self { inner, hook: Mutex::new(None), old_format, unsynced: Default::default() })
    }

    fn set(&self, hook: impl FnMut(Step, bool) -> io::Result<()> + Send + 'static) {
        *self.hook.lock().unwrap() = Some(Box::new(hook));
    }

    fn step<R>(&self, step: Step, f: impl FnOnce() -> io::Result<R>) -> io::Result<R> {
        let tell = |after| self.hook.lock().unwrap().as_mut().map_or(Ok(()), |hook| hook(step, after));
        tell(false)?;
        let result = f()?;
        tell(true)?;
        Ok(result)
    }
}

macro_rules! pass_on {
    ($(fn $name:ident(&self $(, $arg:ident: $ty:ty)*) -> $ret:ty;)*) => {
        $(fn $name(&self $(, $arg: $ty)*) -> $ret { self.inner.$name($($arg),*) })*
    };
}

#[allow(clippy::type_complexity)]
impl StorageBackend for Watched {
    pass_on! {
        fn use_third_slot(&self) -> io::Result<()>;
        fn read_frame(&self, lane: u16, idx: u64, out: &mut Frame) -> io::Result<bool>;
        fn lane_frame_count(&self, lane: u16) -> io::Result<u64>;
        fn write_parity_frame(&self, lane: u16, stripe: u64, frame: &Frame) -> io::Result<()>;
        fn fdatasync_parity(&self, lane: u16) -> io::Result<()>;
        fn read_parity_frame(&self, lane: u16, stripe: u64, out: &mut Frame) -> io::Result<bool>;
        fn truncate_lane(&self, lane: u16, data: u64, parity: u64) -> io::Result<()>;
        fn checkpoint_dir(&self) -> Option<&Path>;
        fn replace_lane_atomic(&self, lane: u16, data: &[Frame], parity: &[Frame]) -> io::Result<()>;
        fn read_frames_batch(&self, lane: u16, start: u64, count: usize) -> io::Result<Vec<Frame>>;
        fn supports_cold_extents(&self) -> bool;
        fn read_cold_extent_meta(&self, lane: u16) -> io::Result<Option<ColdExtentMeta>>;
        fn read_cold_frame(&self, lane: u16, idx: u64, out: &mut Frame) -> io::Result<bool>;
        fn read_cold_frames_batch(&self, lane: u16, start: u64, count: usize) -> io::Result<Vec<Frame>>;
        fn read_cold_parity_frame(&self, lane: u16, stripe: u64, out: &mut Frame) -> io::Result<bool>;
        fn write_cold_frame(&self, lane: u16, idx: u64, frame: &Frame) -> io::Result<()>;
        fn fdatasync_cold_extent(&self, lane: u16) -> io::Result<()>;
        fn truncate_cold_extent(&self, lane: u16, data: u64, parity: u64) -> io::Result<()>;
        fn commit_cold_delta(&self, lane: u16, base: u64, data: &[Frame], stripe: u64, parity: &[Frame], meta: &ColdExtentMeta) -> io::Result<()>;
        fn replace_cold_extent_atomic(&self, lane: u16, data: &[Frame], parity: &[Frame], meta: &ColdExtentMeta) -> io::Result<()>;
        fn supports_hot_rotation(&self) -> bool;
        fn rotate_hot_lane(&self, lane: u16) -> io::Result<()>;
        fn sealed_frame_count(&self, lane: u16) -> io::Result<u64>;
        fn read_sealed_frames_batch(&self, lane: u16, start: u64, count: usize) -> io::Result<Vec<Frame>>;
        fn read_sealed_parity_frame(&self, lane: u16, stripe: u64, out: &mut Frame) -> io::Result<bool>;
        fn write_sealed_frame(&self, lane: u16, idx: u64, frame: &Frame) -> io::Result<()>;
        fn fdatasync_sealed_hot(&self, lane: u16) -> io::Result<()>;
        fn retire_sealed_hot_segment(&self, lane: u16) -> io::Result<()>;
        fn commit_cold_delta_no_truncate(&self, lane: u16, base: u64, data: &[Frame], stripe: u64, parity: &[Frame], meta: &ColdExtentMeta) -> io::Result<()>;
        fn replace_cold_extent_atomic_no_truncate(&self, lane: u16, data: &[Frame], parity: &[Frame], meta: &ColdExtentMeta) -> io::Result<()>;
        fn read_cold_segment(&self, lane: u16, segment: &ColdSegment) -> io::Result<(Vec<Frame>, Vec<Frame>)>;
        fn repair_cold_segment_frame(&self, lane: u16, segment: &ColdSegment, idx: u64, frame: &Frame) -> io::Result<()>;
        fn commit_cold_segments(&self, lane: u16, commit: &ColdCommit<'_>) -> io::Result<ColdManifest>;
        fn cold_version(&self, lane: u16) -> io::Result<Option<(u64, u64)>>;
    }

    fn supports_cold_segments(&self) -> bool {
        !self.old_format
    }

    fn supports_staged_commits(&self) -> bool {
        !self.old_format
    }

    fn read_cold_manifest(&self, lane: u16) -> io::Result<Option<ColdManifest>> {
        if self.old_format { Ok(None) } else { self.inner.read_cold_manifest(lane) }
    }

    fn write_frame(&self, lane: u16, idx: u64, frame: &Frame) -> io::Result<()> {
        self.unsynced[lane as usize].store(true, Ordering::SeqCst);
        self.inner.write_frame(lane, idx, frame)
    }

    fn fdatasync_lane(&self, lane: u16) -> io::Result<()> {
        self.unsynced[lane as usize].store(false, Ordering::SeqCst);
        self.inner.fdatasync_lane(lane)
    }

    fn has_sealed_hot_segment(&self, lane: u16) -> io::Result<bool> {
        self.step(Step::Look, || self.inner.has_sealed_hot_segment(lane))
    }

    fn rotate_hot_lane_sync_later(&self, lane: u16) -> io::Result<()> {
        // Later syncs of the lane are for the new log only, and also confirm what is in this one.
        if self.unsynced[lane as usize].load(Ordering::SeqCst) {
            return Err(io::Error::other("the log is not synced"));
        }
        self.step(Step::Rotate, || self.inner.rotate_hot_lane_sync_later(lane))
    }

    fn stage_cold_segments(&self, lane: u16, commit: &ColdCommit<'_>) -> io::Result<()> {
        self.step(Step::Stage, || self.inner.stage_cold_segments(lane, commit))
    }

    fn commit_staged(&self, lanes: &[u16]) -> io::Result<()> {
        self.step(Step::Commit, || self.inner.commit_staged(lanes))
    }

    fn drop_replaced(&self, lanes: &[u16]) -> io::Result<()> {
        self.step(Step::Drop, || self.inner.drop_replaced(lanes))
    }

    fn wipe_free_cold_space(&self, lane: u16) -> io::Result<()> {
        self.step(Step::Wipe, || self.inner.wipe_free_cold_space(lane))
    }
}

const LANES: usize = 2;

fn opts() -> KibanOmegaOptions {
    KibanOmegaOptions { num_lanes: LANES, ..KibanOmegaOptions::default() }
}

fn mix(i: usize) -> u64 {
    let x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^ (x >> 29)
}

/// Its second half is in no other text.
fn text(i: usize) -> String {
    format!("memory {i} likes {:016x}", mix(i))
}

/// What a store has to hold. The lane of a memory is its agent.
#[derive(Clone, Default)]
struct Expected {
    live: Vec<(u32, usize, MemoryId)>,
    dead: Vec<(u32, usize, MemoryId)>,
}

impl Expected {
    fn put<B: StorageBackend>(&mut self, db: &KibanOmega<B>, agent: u32, i: usize) {
        let id = db.put_memory_cognitive(agent, &text(i), &[], &[], 0., 1., i as f64, None).unwrap().0;
        self.live.push((agent, i, id));
    }

    fn delete<B: StorageBackend>(&mut self, db: &KibanOmega<B>, which: impl Fn(u32, usize) -> bool) {
        for m in self.live.extract_if(.., |m| which(m.0, m.1)) {
            db.delete_memory(m.0, m.2).unwrap().expect("it was there");
            self.dead.push(m);
        }
    }

    #[track_caller]
    fn check<B: StorageBackend>(&self, db: &KibanOmega<B>, what: &str) {
        for (_, i, id) in &self.live {
            let found = db.get_id(*id);
            assert_eq!(found, Ok(Some(text(*i).into_bytes())), "{what}: lost memory {i}");
        }
        for (_, i, id) in &self.dead {
            assert_eq!(db.get_id(*id), Ok(None), "{what}: memory {i} is back");
        }
    }

    /// Fails if any part of any deleted text is in any of the files.
    #[track_caller]
    fn check_erased(&self, dir: &Path, what: &str) {
        let left = traces(&read_files(dir), self.dead.iter().map(|m| m.1));
        assert!(left.is_empty(), "{what}: {left:?}");
    }
}

/// The files that have the unique part of one of the texts, with the number of the text.
fn traces(files: &Files, texts: impl Iterator<Item = usize>) -> Vec<(String, usize)> {
    let wanted: BTreeMap<[u8; 16], usize> =
        texts.map(|i| (format!("{:016x}", mix(i)).into_bytes().try_into().unwrap(), i)).collect();
    let mut found = HashSet::new();
    for (name, bytes) in files {
        for window in bytes.windows(16).filter(|w| w[0].is_ascii_hexdigit()) {
            if let Some(&i) = wanted.get(window) {
                found.insert((name.clone(), i));
            }
        }
    }
    let mut found: Vec<_> = found.into_iter().collect();
    found.sort_unstable();
    found
}

/// Which history the store has when it is purged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum History {
    /// All in the log.
    New,
    /// Some in segments, and a checkpoint with everything that will be deleted.
    Purged,
    /// Some in cold files from before there were segments.
    OldFormat,
}

const HISTORIES: [History; 3] = [History::New, History::Purged, History::OldFormat];

/// A store with durable deletes that are still in its files.
fn store(dir: &Path, history: History) -> (Arc<Watched>, KibanOmega<Watched>, Expected) {
    let mut want = Expected::default();
    if history == History::OldFormat {
        let backend = Watched::open_as(dir, true);
        let db = KibanOmega::open_with_backend(backend, opts()).unwrap();
        (0..160).for_each(|i| want.put(&db, i as u32 % 2, i));
        want.delete(&db, |_, i| i % 9 == 0);
        db.purge_deleted().unwrap();
        assert!(dir.join("wal_lane_00.ext").exists());
    }
    let backend = Watched::open(dir);
    let db = KibanOmega::open_with_backend(backend.clone(), opts()).unwrap();
    if history == History::Purged {
        for round in 0..3 {
            (round * 100..(round + 1) * 100).for_each(|i| want.put(&db, i as u32 % 2, i));
            want.delete(&db, |_, i| i % 100 == 4 + round || i % 100 == 9 + round);
            db.purge_deleted().unwrap();
        }
    }
    (1000..1100).for_each(|i| want.put(&db, i as u32 % 2, i));
    db.sync_all().unwrap();
    db.flush_checkpoint().unwrap();
    // From the log and from the segments, if there are any.
    want.delete(&db, |_, i| i % 10 == 1 || i % 10 == 6);
    db.sync_all().unwrap();
    (backend, db, want)
}

/// The files at every step of a purge.
struct Recording {
    /// Before anything changed.
    start: Files,
    /// All is written that the commit needs, but not synced.
    staged: Files,
    committed: Files,
    dropped: Files,
    want: Expected,
}

fn record(history: History) -> Recording {
    let dir = TempDir::new("record");
    let (backend, db, want) = store(&dir.0, history);
    let start = read_files(&dir.0);
    let seen = Arc::new(Mutex::new(BTreeMap::new()));
    backend.set({
        let (seen, dir) = (seen.clone(), dir.0.clone());
        move |step, after| {
            seen.lock().unwrap().insert((step, after), read_files(&dir));
            Ok(())
        }
    });
    db.purge_deleted().unwrap();
    let mut seen = seen.lock().unwrap();
    let mut take = |step, after| seen.remove(&(step, after)).expect("the purge has this step");
    want.check_erased(&dir.0, "purge");
    Recording {
        start,
        staged: take(Step::Commit, false),
        committed: take(Step::Commit, true),
        dropped: take(Step::Drop, true),
        want,
    }
}

/// Opens a store after a crash, checks it, purges it and checks it again.
fn recover(dir: &Path, want: &Expected, what: &str) {
    let mut want = want.clone();
    {
        let backend = Arc::new(FileBackend::open(dir, LANES).unwrap());
        let db = KibanOmega::open_with_backend(backend, opts()).unwrap_or_else(|e| panic!("{what}: {e}"));
        want.check(&db, what);
        db.purge_deleted().unwrap_or_else(|e| panic!("{what}: {e}"));
        want.check(&db, what);
        want.check_erased(dir, what);
        // It is as good as any other store.
        (5000..5004).for_each(|i| want.put(&db, i as u32 % 2, i));
        want.delete(&db, |_, i| i == 5000);
        db.purge_deleted().unwrap();
        want.check_erased(dir, what);
        db.sync_all().unwrap();
        // The way it is now, as if the process was killed.
        let copy = TempDir::new("killed");
        write_files(&copy.0, &read_files(dir));
        want.check(&KibanOmega::open(&copy.0, opts()).unwrap(), what);
    }
    want.check(&KibanOmega::open(dir, opts()).unwrap(), what);
}

fn lane_file(lane: usize, rest: &str) -> String {
    format!("wal_lane_{lane:02}.{rest}")
}

/// `new` as it may look if a crash came before it was synced: some blocks are still as in `old`,
/// or empty if there were none.
fn torn(old: &[u8], new: &[u8], seed: u64) -> Vec<u8> {
    let mut out = new.to_vec();
    for (at, block) in out.chunks_mut(FRAME_SIZE).enumerate() {
        if mix(at + seed as usize * 1000).is_multiple_of(5) {
            let start = (at * FRAME_SIZE).min(old.len());
            let before = &old[start..(start + block.len()).min(old.len())];
            block.fill(0);
            block[..before.len()].copy_from_slice(before);
        }
    }
    out
}

/// Every state that the files of one lane can be in if the power goes before the commit is synced.
/// The names change in order, or a rename could lose a file; all else is in any order.
fn uncommitted(r: &Recording, lane: usize) -> Vec<(String, Files)> {
    let name = |rest| lane_file(lane, rest);
    let mut names = vec![Files::new()];
    let (log, par) = (&r.start[&name("log")], &r.start[&name("par")]);
    names[0].extend([(name("log"), log.clone()), (name("par"), par.clone())]);
    // `rotate_hot_lane` renames these in this order.
    for (from, to) in [("par", "seal.par"), ("log", "seal.log"), ("log.new", "log"), ("par.new", "par")] {
        let mut next = names.last().unwrap().clone();
        let bytes = next.remove(&name(from)).unwrap_or_default();
        next.insert(name(to), bytes);
        names.push(next);
    }
    let empty = Vec::new();
    let old_cold = r.start.get(&name("cold"));
    let new_cold = &r.staged[&name("cold")];
    let next = &r.staged[&name("cold.manifest.next")];
    let colds = [
        old_cold.cloned(),
        Some(vec![0; new_cold.len()]),
        Some(torn(old_cold.unwrap_or(&empty), new_cold, 1)),
        Some(torn(old_cold.unwrap_or(&empty), new_cold, 2)),
        Some(new_cold[..new_cold.len() - FRAME_SIZE].to_vec()),
        Some(new_cold.clone()),
    ];
    // Space that is in use does not change, whatever happens to new content.
    let in_use = r.start.get(&name("cold.manifest")).map(|m| ColdManifest::decode(m).unwrap());
    let mut states = Vec::new();
    for (n, names) in names.iter().enumerate() {
        for (c, cold) in colds.iter().enumerate() {
            for (m, manifest) in
                [None, Some(&next[..0]), Some(&next[..next.len() / 2]), Some(&next[..])].iter().enumerate()
            {
                let mut files = names.clone();
                if let Some(cold) = cold {
                    let mut cold = cold.clone();
                    for s in in_use.iter().flat_map(|m| &m.segments) {
                        let range = s.offset as usize * FRAME_SIZE..s.end() as usize * FRAME_SIZE;
                        cold.resize(cold.len().max(range.end), 0);
                        cold[range.clone()].copy_from_slice(&old_cold.unwrap()[range]);
                    }
                    files.insert(name("cold"), cold);
                }
                if let Some(manifest) = manifest {
                    files.insert(name("cold.manifest.next"), manifest.to_vec());
                }
                states.push((format!("names {n}, cold {c}, manifest {m}"), files));
            }
        }
    }
    states
}

/// Every state that the files of one lane can be in if the power goes while the old ones are
/// removed.
fn undropped(r: &Recording, lane: usize) -> Vec<(String, Files)> {
    let name = |rest| lane_file(lane, rest);
    let next = &r.committed[&name("cold.manifest.next")];
    assert_eq!(next, &r.dropped[&name("cold.manifest")]);
    let (before, after) = (&r.committed[&name("cold")], &r.dropped[&name("cold")]);
    let mut wiped_only = before.clone();
    for (at, byte) in after.iter().enumerate() {
        wiped_only[at] = *byte;
    }
    let colds = [before.clone(), after.clone(), before[..after.len()].to_vec(), wiped_only];
    let mut states = Vec::new();
    for choice in 0..64usize {
        let (renamed, log_gone, par_gone, ext) =
            (choice & 1 != 0, choice & 2 != 0, choice & 4 != 0, choice >> 3 & 1);
        let cold = &colds[choice >> 4];
        let mut files = Files::new();
        for kept in ["log", "par"] {
            files.insert(name(kept), r.committed[&name(kept)].clone());
        }
        files.insert(name("cold"), cold.clone());
        if renamed {
            files.insert(name("cold.manifest"), next.clone());
        } else {
            files.insert(name("cold.manifest.next"), next.clone());
        }
        if !log_gone {
            files.insert(name("seal.log"), r.committed[&name("seal.log")].clone());
        }
        if !par_gone {
            files.insert(name("seal.par"), r.committed[&name("seal.par")].clone());
        }
        if ext == 1 {
            // Its name got there but not its content.
            files.insert(name("ext"), Vec::new());
            for slot in ["seg0.log", "seg0.par", "seg1.log", "seg1.par"] {
                files.insert(name(slot), Vec::new());
            }
        }
        states.push((format!("choice {choice:06b}"), files));
    }
    states
}

/// Puts each state of one lane together with the other lane before, after and in the same state,
/// and tries the checkpoint both ways.
fn try_all(r: &Recording, base: &Files, states: [Vec<(String, Files)>; LANES], what: &str) {
    let count = states[0].len();
    let next = AtomicUsize::new(0);
    let work = || {
        let dir = TempDir::new("state");
        loop {
            let n = next.fetch_add(1, Ordering::Relaxed);
            if n >= count {
                return;
            }
            // The other lane is somewhere else, and over all of `n` it gets everywhere.
            for other in [n, (n * 7 + 3) % count] {
                let mut files = base.clone();
                files.retain(|name, _| !name.starts_with("wal_lane_") || name.ends_with(".cold.manifest"));
                let mut label = what.to_string();
                for (lane, at) in [n, other].into_iter().enumerate() {
                    // Whatever the state does not mention is as it was before.
                    let (name, state) = &states[lane][at];
                    for rest in ["ext", "seg0.log", "seg0.par", "seg1.log", "seg1.par"] {
                        if let Some(bytes) = base.get(&lane_file(lane, rest)) {
                            files.insert(lane_file(lane, rest), bytes.clone());
                        }
                    }
                    files.extend(state.clone());
                    label += &format!("; lane {lane}: {name}");
                }
                if n % 2 == 1 {
                    files.remove("kiban_omega.ckpt");
                }
                write_files(&dir.0, &files);
                recover(&dir.0, &r.want, &label);
            }
        }
    };
    std::thread::scope(|scope| (0..4).for_each(|_| drop(scope.spawn(work))));
}

#[test]
fn a_crash_before_the_commit_is_synced_loses_nothing() {
    for history in HISTORIES {
        let r = record(history);
        try_all(&r, &r.start, [uncommitted(&r, 0), uncommitted(&r, 1)], &format!("{history:?}"));
    }
}

#[test]
fn a_crash_while_old_files_are_removed_loses_nothing() {
    for history in HISTORIES {
        let r = record(history);
        try_all(&r, &r.committed, [undropped(&r, 0), undropped(&r, 1)], &format!("{history:?}"));
    }
}

/// A write that is confirmed while a purge is under way is in none of the files that the purge
/// commits, so it must be safe whatever becomes of those.
#[test]
fn writes_confirmed_during_a_purge_survive_a_crash_at_any_step() {
    for history in HISTORIES {
        let dir = TempDir::new("during");
        let (backend, db, want) = store(&dir.0, history);
        let db = Arc::new(db);
        let start = read_files(&dir.0);
        let seen = Arc::new(Mutex::new((want, Vec::new())));
        backend.set({
            let (seen, db, dir) = (seen.clone(), Arc::downgrade(&db), dir.0.clone());
            let mut next = 2000;
            move |step, after| {
                // During these the files of another lane may just be changing, or no write can be
                // confirmed.
                if matches!(step, Step::Look | Step::Rotate | Step::Stage) {
                    return Ok(());
                }
                let mut seen = seen.lock().unwrap();
                let db = db.upgrade().expect("it is being purged");
                for agent in 0..2 {
                    let id = db
                        .put_memory_cognitive(agent, &text(next), &[], &[], 0., 1., 1., None)
                        .map(|(id, token)| db.wait_durable(token).map(|_| id))
                        .unwrap()
                        .unwrap();
                    seen.0.live.push((agent, next, id));
                    next += 1;
                }
                let state = (format!("{step:?} {after}"), read_files(&dir), seen.0.clone());
                seen.1.push(state);
                Ok(())
            }
        });
        db.purge_deleted().unwrap();
        *backend.hook.lock().unwrap() = None;
        let (want, states) = std::mem::take(&mut *seen.lock().unwrap());
        want.check(&db, "running");
        want.check_erased(&dir.0, "running");
        for (step, files, want) in states {
            let copy = TempDir::new("during_copy");
            write_files(&copy.0, &files);
            recover(&copy.0, &want, &format!("{history:?}: {step}"));
            // Nothing that belongs to the commit got to the disk, but the confirmed writes did.
            if step == "Commit false" {
                let mut files = files;
                files.retain(|name, _| !name.ends_with(".next") && !name.ends_with(".cold"));
                let cold = start.iter().filter(|(name, _)| name.ends_with(".cold"));
                files.extend(cold.map(|(name, bytes)| (name.clone(), bytes.clone())));
                write_files(&copy.0, &files);
                recover(&copy.0, &want, &format!("{history:?}: nothing of the commit"));
            }
        }
    }
}

/// The last frame of the log is written again with every record that is added to it. One that comes
/// just before the log is replaced must not take deleted ones along into the new log.
#[test]
fn a_write_in_the_middle_of_a_purge_does_not_bring_deleted_text_along() {
    for when in [Step::Look, Step::Rotate] {
        let dir = TempDir::new("carry");
        let backend = Watched::open(&dir.0);
        let db = Arc::new(KibanOmega::open_with_backend(backend.clone(), opts()).unwrap());
        let mut want = Expected::default();
        for round in 0..3 {
            (round * 10..round * 10 + 4).for_each(|i| want.put(&db, 0, i));
            want.delete(&db, |_, i| i % 10 == 1);
            let added = Arc::new(Mutex::new(Expected::default()));
            backend.set({
                let (db, added) = (Arc::downgrade(&db), added.clone());
                move |step, after| {
                    if step == when && !after {
                        added.lock().unwrap().put(&db.upgrade().unwrap(), 0, round * 10 + 5);
                    }
                    Ok(())
                }
            });
            db.purge_deleted().unwrap();
            *backend.hook.lock().unwrap() = None;
            want.live.append(&mut added.lock().unwrap().live);
            assert!(want.live.len() >= (round + 1) * 4);
            db.sync_all().unwrap();
            want.check_erased(&dir.0, "purge");
            want.check(&db, "purge");
            let copy = TempDir::new("carry_copy");
            write_files(&copy.0, &read_files(&dir.0));
            recover(&copy.0, &want, "carry");
        }
    }
}

/// Fails each step, before and after it had its effect. The store goes on working, a crash right
/// then loses nothing, and the next purge does what this one could not.
#[test]
fn a_purge_that_fails_anywhere_can_be_made_again() {
    let steps = [Step::Rotate, Step::Stage, Step::Commit, Step::Drop];
    for history in HISTORIES {
        for (step, after) in steps.into_iter().flat_map(|s| [(s, false), (s, true)]) {
            for compact_next in [false, true] {
                let what = format!("{history:?}: {step:?} {after}, compaction next: {compact_next}");
                let dir = TempDir::new("fail");
                let (backend, db, mut want) = store(&dir.0, history);
                let armed = Arc::new(AtomicUsize::new(2));
                backend.set({
                    let armed = armed.clone();
                    move |s, a| {
                        let left = armed.load(Ordering::Relaxed);
                        if (s, a) != (step, after) || left == 0 {
                            return Ok(());
                        }
                        armed.store(left - 1, Ordering::Relaxed);
                        Err(io::Error::other("injected"))
                    }
                });
                assert!(db.purge_deleted().is_err(), "{what}");
                want.check(&db, &what);
                let crash = TempDir::new("fail_copy");
                write_files(&crash.0, &read_files(&dir.0));
                recover(&crash.0, &want, &what);
                (3000..3010).for_each(|i| want.put(&db, i as u32 % 2, i));
                want.delete(&db, |_, i| i == 3001 || i == 3004);
                db.sync_all().unwrap();
                armed.store(0, Ordering::Relaxed);
                if compact_next {
                    db.try_compact().unwrap();
                    want.check(&db, &what);
                }
                db.purge_deleted().unwrap();
                want.check(&db, &what);
                want.check_erased(&dir.0, &what);
                write_files(&crash.0, &read_files(&dir.0));
                recover(&crash.0, &want, &what);
            }
        }
    }
}

/// A commit can be durable while its manifest cannot get its final name. It is the only one that
/// knows the survivors then, so later purges and compactions must not write over it.
#[test]
fn a_manifest_that_cannot_be_renamed_stays_the_committed_one() {
    for compact_next in [false, true] {
        let dir = TempDir::new("rename");
        let (backend, db, mut want) = store(&dir.0, History::New);
        let blocked = dir.0.join(lane_file(0, "cold.manifest"));
        std::fs::create_dir(&blocked).unwrap();
        // What a crash leaves if nothing of a manifest that was just written is on the disk yet.
        let torn = Arc::new(Mutex::new(Vec::new()));
        backend.set({
            let (torn, dir) = (torn.clone(), dir.0.clone());
            let mut synced = None;
            move |step, after| {
                if step == Step::Commit {
                    let mut files = read_files(&dir);
                    let next = files.get_mut(&lane_file(0, "cold.manifest.next"));
                    if after {
                        synced = next.cloned();
                    } else {
                        next.filter(|n| Some(&**n) != synced.as_ref()).map(Vec::clear);
                        torn.lock().unwrap().push(files);
                    }
                }
                Ok(())
            }
        });
        let copy = TempDir::new("rename_copy");
        for round in 0..3 {
            assert!(db.purge_deleted().is_err());
            want.check(&db, "blocked");
            let torn = std::mem::take(&mut *torn.lock().unwrap());
            assert!(!torn.is_empty());
            for files in torn {
                write_files(&copy.0, &files);
                recover(&copy.0, &want, "blocked, torn");
            }
            // The next one has something to write.
            (2000..2010).for_each(|i| want.put(&db, i as u32 % 2, round * 10 + i));
            db.sync_all().unwrap();
        }
        *backend.hook.lock().unwrap() = None;
        let mut crash = read_files(&dir.0);
        write_files(&copy.0, &crash);
        recover(&copy.0, &want, "blocked");

        std::fs::remove_dir(&blocked).unwrap();
        (3000..3010).for_each(|i| want.put(&db, i as u32 % 2, i));
        want.delete(&db, |_, i| i % 10 == 2);
        if compact_next {
            db.try_compact().unwrap();
        }
        db.purge_deleted().unwrap();
        want.check(&db, "after");
        want.check_erased(&dir.0, "after");
        crash = read_files(&dir.0);
        write_files(&copy.0, &crash);
        recover(&copy.0, &want, "after");
    }
}

/// A directory that cannot be synced may bring files back. Later purges must not take them for gone.
#[test]
fn removed_files_are_not_gone_until_that_is_synced() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("unsynced");
    let (backend, db, want) = store(&dir.0, History::Purged);
    let allow = |mode| std::fs::set_permissions(&dir.0, PermissionsExt::from_mode(mode)).unwrap();
    // Files can still be renamed and removed, but the directory cannot be opened to sync it.
    allow(0o300);
    let refused = std::fs::File::open(&dir.0).is_err();
    allow(0o700);
    if !refused {
        return; // Root may do anything.
    }
    backend.set({
        let dir = dir.0.clone();
        move |step, after| {
            if step == Step::Drop && !after {
                std::fs::set_permissions(&dir, PermissionsExt::from_mode(0o300)).unwrap();
            }
            Ok(())
        }
    });
    let results = [(); 3].map(|()| db.purge_deleted().map(drop));
    *backend.hook.lock().unwrap() = None;
    allow(0o700);
    assert!(results.iter().all(Result::is_err), "{results:?}");
    want.check(&db, "unsynced");
    db.purge_deleted().unwrap();
    want.check_erased(&dir.0, "synced");
}

/// The old active files must have durable seal names before fresh active files take their names.
/// Otherwise a strict POSIX filesystem can persist the replacement rename and drop the seal
/// rename, losing confirmed records.
#[cfg(unix)]
#[test]
fn a_rotation_syncs_the_sealed_names_before_replacing_the_active_log() -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("rotation_sync");
    let backend = FileBackend::open(&dir.0, 1)?;
    let mut data = [[0u8; FRAME_SIZE]; 2];
    data[0].fill(0x11);
    data[1].fill(0x22);
    backend.write_frame(0, 0, &data[0])?;
    backend.write_frame(0, 1, &data[1])?;
    backend.fdatasync_lane(0)?;
    let before = std::fs::read(dir.0.join(lane_file(0, "log")))?;

    // Files can still be renamed and removed, but the directory cannot be opened to sync it.
    std::fs::set_permissions(&dir.0, PermissionsExt::from_mode(0o300))?;
    let refused = std::fs::File::open(&dir.0).is_err();
    let result = if refused { backend.rotate_hot_lane_sync_later(0) } else { Ok(()) };
    std::fs::set_permissions(&dir.0, PermissionsExt::from_mode(0o700))?;
    if !refused {
        return Ok(()); // Root may do anything.
    }
    assert!(
        result.is_err(),
        "rotation must not replace the active log before its old name is synced"
    );
    // The rollback leaves the old active files in place.
    assert_eq!(std::fs::read(dir.0.join(lane_file(0, "log")))?, before);
    assert!(!dir.0.join(lane_file(0, "seal.log")).exists());
    assert!(!dir.0.join(lane_file(0, "log.new")).exists());
    assert!(!dir.0.join(lane_file(0, "par.new")).exists());

    // The live file and a reopened store still hold both frames.
    let mut frame = [0u8; FRAME_SIZE];
    for (idx, expected) in data.iter().enumerate() {
        assert!(backend.read_frame(0, idx as u64, &mut frame)?);
        assert_eq!(&frame, expected);
    }
    backend.rotate_hot_lane(0)?;
    drop(backend);
    let reopened = FileBackend::open(&dir.0, 1)?;
    assert_eq!(reopened.sealed_frame_count(0)?, 2);
    for (idx, expected) in data.iter().enumerate() {
        let frames = reopened.read_sealed_frames_batch(0, idx as u64, 1)?;
        assert_eq!(&frames[0], expected);
    }
    Ok(())
}

/// An ordinary compaction moves the survivors first and clears their old places last. If a crash
/// comes in between, nothing is left to delete, but the old places still have the deleted text.
#[test]
fn a_purge_clears_what_an_interrupted_compaction_left_behind() {
    let dir = TempDir::new("interrupted");
    let (backend, db, want) = store(&dir.0, History::Purged);
    let copies = Arc::new(Mutex::new(Vec::new()));
    backend.set({
        let (copies, dir) = (copies.clone(), dir.0.clone());
        move |step, after| {
            if step == Step::Wipe && !after {
                copies.lock().unwrap().push(read_files(&dir));
            }
            Ok(())
        }
    });
    db.try_compact().unwrap();
    let copies = std::mem::take(&mut *copies.lock().unwrap());
    assert!(!copies.is_empty());
    for files in copies {
        let copy = TempDir::new("interrupted_copy");
        write_files(&copy.0, &files);
        recover(&copy.0, &want, "interrupted compaction");
    }
}

/// Deletes are found again without anything kept in memory, wherever they were when the store was
/// closed or the process ended.
#[test]
fn a_purge_after_opening_again_finds_the_deletes_of_before() {
    for history in HISTORIES {
        for lanes in [0..1, 1..2, 0..2] {
            for how in ["killed", "closed", "killed after compaction", "checkpoint, then killed"] {
                let what = format!("{history:?}, lanes {lanes:?}, {how}");
                let dir = TempDir::new("reopen");
                let (_, db, mut want) = store(&dir.0, history);
                db.purge_deleted().unwrap();
                (4000..4040).for_each(|i| want.put(&db, i as u32 % 2, i));
                want.delete(&db, |agent, i| i % 10 >= 7 && lanes.contains(&agent));
                db.sync_all().unwrap();
                match how {
                    "killed after compaction" => drop(db.try_compact().unwrap()),
                    "checkpoint, then killed" => drop(db.flush_checkpoint().unwrap()),
                    _ => {}
                }
                let copy = TempDir::new("reopen_copy");
                let at = if how == "closed" {
                    drop(db);
                    &dir.0
                } else {
                    write_files(&copy.0, &read_files(&dir.0));
                    &copy.0
                };
                let db = KibanOmega::open(at, opts()).unwrap();
                db.purge_deleted().unwrap();
                want.check(&db, &what);
                want.check_erased(at, &what);
                // Again right after, with nothing left to do.
                let before = read_files(at);
                db.purge_deleted().unwrap();
                assert!(before == read_files(at), "{what}: a second purge changed something");
                drop(db);
                want.check_erased(at, &what);
                want.check(&KibanOmega::open(at, opts()).unwrap(), &what);
            }
        }
    }
}

/// A replaced version is as deleted as a deleted one, wherever compactions have put it.
#[test]
fn replaced_versions_are_erased_from_old_segments_too() {
    let vector = |version: usize, i: usize| -> Vec<f32> {
        (0..8).map(|d| (mix(version * 1000 + i * 8 + d) >> 40) as f32 + 1.).collect()
    };
    for (compact, reopen) in [(false, false), (true, false), (false, true), (true, true)] {
        let what = format!("compacted: {compact}, opened again: {reopen}");
        let dir = TempDir::new("replaced");
        let mut db = KibanOmega::open(&dir.0, opts()).unwrap();
        let ids: Vec<_> = (0..60)
            .map(|i| {
                let agent = i as u32 % 2;
                db.put_memory_cognitive(agent, &text(i), &vector(0, i), &[], 0., 1., 1., None).unwrap().0
            })
            .collect();
        for version in 1..4 {
            db.try_compact().unwrap(); // The versions so far are in segments now.
            for (i, id) in ids.iter().enumerate().filter(|(i, _)| i % 3 != 0) {
                assert_eq!(db.set_embeddings(i as u32 % 2, &[(*id, &vector(version, i))]).unwrap(), 1);
            }
            if compact {
                db.try_compact().unwrap();
            }
            if reopen {
                drop(db);
                db = KibanOmega::open(&dir.0, opts()).unwrap();
            }
            db.purge_deleted().unwrap();
            let files = read_files(&dir.0);
            for (i, old) in (0..60).flat_map(|i| (0..version).map(move |old| (i, old))) {
                let bytes: Vec<u8> = vector(old, i).iter().flat_map(|x| x.to_le_bytes()).collect();
                let found = files.values().any(|f| f.windows(bytes.len()).any(|w| w == bytes));
                assert_eq!(found, i % 3 == 0 && old == 0, "{what}: version {old} of {i} after {version}");
            }
            for (i, id) in ids.iter().enumerate() {
                assert_eq!(db.get_id(*id), Ok(Some(text(i).into_bytes())), "{what}: {i}");
            }
        }
    }
}

/// A newer delete of the same key in another lane says nothing about the payload in this one.
#[test]
fn an_erase_is_remembered_even_if_another_lane_has_a_newer_delete() {
    let dir = TempDir::new("lanes");
    let open = || {
        let config = WalConfig { num_lanes: LANES, arena_capacity: 1 << 20, ..WalConfig::default() };
        let backend = Arc::new(FileBackend::open(&dir.0, LANES).unwrap());
        let recovered = WalEngine::recover(backend.as_ref(), LANES, 1 << 20, true).unwrap();
        WalEngine::try_from_recovered(backend, config, recovered).unwrap()
    };
    {
        let wal = open();
        let (id, _) = wal.put(0, b"p", b"key", text(1).as_bytes(), None, None).unwrap();
        wal.erase(0, b"p", b"key", id, None).unwrap();
        let (id, _) = wal.put(1, b"p", b"key", b"other", None, None).unwrap();
        wal.delete(1, b"p", b"key", id, None).unwrap();
        wal.sync_all().unwrap();
    }
    assert!(!traces(&read_files(&dir.0), 1..2).is_empty());
    open().compact_cold_records(None, None).unwrap();
    assert_eq!(traces(&read_files(&dir.0), 1..2), []);
}

/// What a crash in the middle of writing a checkpoint leaves behind.
#[test]
fn unfinished_checkpoints_are_removed_too() {
    let dir = TempDir::new("tmp");
    let (_, db, want) = store(&dir.0, History::New);
    let mut files = read_files(&dir.0);
    drop(db);
    let checkpoint = files["kiban_omega.ckpt"].clone();
    assert!(!traces(&files, want.dead.iter().map(|m| m.1)).is_empty());
    files.insert("kiban_omega.ckpt.tmp".into(), checkpoint);
    files.insert("wal_lane_00.log.tmp".into(), files["wal_lane_00.log"].clone());
    let copy = TempDir::new("tmp_copy");
    write_files(&copy.0, &files);
    recover(&copy.0, &want, "unfinished checkpoint");
}

/// A checkpoint that is as new as the log stays, so that opening the store stays fast.
#[test]
fn a_purge_with_nothing_to_do_keeps_a_good_checkpoint() {
    let dir = TempDir::new("keep");
    let (_, db, want) = store(&dir.0, History::New);
    db.purge_deleted().unwrap();
    assert!(!dir.0.join("kiban_omega.ckpt").exists());
    db.flush_checkpoint().unwrap().unwrap();
    db.purge_deleted().unwrap();
    let copy = TempDir::new("keep_copy");
    write_files(&copy.0, &read_files(&dir.0));
    let db = KibanOmega::open(&copy.0, opts()).unwrap();
    assert!(db.loaded_from_checkpoint());
    want.check(&db, "checkpoint");
    db.purge_deleted().unwrap();
    want.check_erased(&copy.0, "checkpoint");
}

/// Every file is searched after every purge, while others write, delete and take checkpoints.
#[test]
fn nothing_deleted_before_a_purge_is_left_after_it_while_others_write() {
    let dir = TempDir::new("busy");
    let db = KibanOmega::open(&dir.0, opts()).unwrap();
    let dead = Mutex::new(Vec::new());
    let writers = AtomicUsize::new(3);
    let live = std::thread::scope(|scope| {
        let (db, dead, writers, dir) = (&db, &dead, &writers, &dir.0);
        let handles: Vec<_> = (0..3u32)
            .map(|agent| {
                scope.spawn(move || {
                    let mut want = Expected::default();
                    for i in (0..1500).map(|i| 10_000 * (agent as usize + 1) + i) {
                        want.put(db, agent, i);
                        if i % 4 == 0 {
                            // One of any age.
                            let at = mix(i) as usize % want.live.len();
                            let m = want.live.swap_remove(at);
                            let token = db.delete_memory(m.0, m.2).unwrap().unwrap();
                            if i % 3 == 0 {
                                db.wait_durable(token).unwrap();
                            }
                            want.dead.push(m);
                            dead.lock().unwrap().push(m.1);
                        }
                    }
                    writers.fetch_sub(1, Ordering::Release);
                    want
                })
            })
            .collect();
        let purging = AtomicBool::new(true);
        std::thread::scope(|inner| {
            let purging = &purging;
            inner.spawn(move || {
                while purging.load(Ordering::Acquire) {
                    db.flush_checkpoint().unwrap();
                }
            });
            loop {
                let last = writers.load(Ordering::Acquire) == 0;
                let before = dead.lock().unwrap().clone();
                db.purge_deleted().unwrap();
                let left = traces(&read_files(dir), before.into_iter());
                if !left.is_empty() || last {
                    purging.store(false, Ordering::Release);
                    assert!(left.is_empty(), "{left:?}");
                    break;
                }
            }
        });
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
    });
    db.sync_all().unwrap();
    live.iter().for_each(|want| want.check(&db, "running"));
    let copy = TempDir::new("busy_copy");
    write_files(&copy.0, &read_files(&dir.0));
    drop(db);
    for at in [&dir.0, &copy.0] {
        let db = KibanOmega::open(at, opts()).unwrap();
        live.iter().for_each(|want| want.check(&db, "opened again"));
    }
}
