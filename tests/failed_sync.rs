//! What a caller is told when the disk refuses a write or a sync, and what is there afterwards.

use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, mpsc};

use kiban_omega::branch::BranchId;
use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::security::{ProvenanceDraft, TrustTier};
use kiban_omega::wal::cold_segments::{ColdCommit, ColdManifest, ColdSegment};
use kiban_omega::wal::{FRAME_SIZE, PARITY_STRIPE_K, StorageBackend, WalConfig, WalEngine};

const AGENT: u32 = 3;
const HEALTHY: u8 = 0;
/// Every write fails, as on a full disk.
const REFUSE_WRITES: u8 = 1;
/// Every sync fails. What it was to write never gets to the disk, and can still be read.
const REFUSE_SYNCS: u8 = 2;
/// Only parity syncs fail; lane data syncs still succeed.
const REFUSE_PARITY_SYNCS: u8 = 3;

type Frame = [u8; FRAME_SIZE];
type Db = KibanOmega<Disk>;

#[derive(Clone, Default)]
struct File {
    cached: BTreeMap<u64, Frame>,
    /// Written since the last sync.
    dirty: BTreeMap<u64, Frame>,
    platter: BTreeMap<u64, Frame>,
}

impl File {
    fn sync(&mut self, refuse: bool) -> io::Result<()> {
        let dirty = std::mem::take(&mut self.dirty);
        if refuse {
            return Err(io::Error::from_raw_os_error(5));
        }
        self.platter.extend(dirty);
        Ok(())
    }

    fn read(&self, at: u64, out: &mut Frame) -> bool {
        *out = self.cached.get(&at).copied().unwrap_or([0; FRAME_SIZE]);
        at < self.len()
    }

    fn len(&self) -> u64 {
        self.cached.keys().next_back().map_or(0, |last| last + 1)
    }

    fn truncate(&mut self, len: u64) {
        for pages in [&mut self.cached, &mut self.dirty, &mut self.platter] {
            pages.retain(|&at, _| at < len);
        }
    }
}

#[derive(Default)]
struct Disk {
    data: Mutex<BTreeMap<u16, File>>,
    parity: Mutex<BTreeMap<u16, File>>,
    cold: Mutex<BTreeMap<u16, File>>,
    manifest: Mutex<BTreeMap<u16, ColdManifest>>,
    staged: Mutex<BTreeMap<u16, ColdManifest>>,
    sealed_data: Mutex<BTreeMap<u16, File>>,
    sealed_parity: Mutex<BTreeMap<u16, File>>,
    cold_enabled: AtomicBool,
    /// Cold files fail their syncs, while lanes and parity still work.
    refuse_cold: AtomicBool,
    fault: AtomicU8,
    refused: AtomicUsize,
    parity_writes: AtomicUsize,
    parity_syncs: AtomicUsize,
}

impl Disk {
    fn refuses(&self, fault: u8) -> bool {
        let refuses = self.fault.load(SeqCst) == fault;
        self.refused.fetch_add(refuses.into(), SeqCst);
        refuses
    }

    fn next_files(files: &Mutex<BTreeMap<u16, File>>, power_cut: bool) -> Mutex<BTreeMap<u16, File>> {
        let mut files = files.lock().unwrap().clone();
        for file in files.values_mut() {
            if power_cut {
                file.dirty.clear();
            }
            file.cached.clone_from(&file.platter);
            file.cached.extend(file.dirty.iter().map(|(&at, frame)| (at, *frame)));
        }
        Mutex::new(files)
    }

    /// The disk as the next process finds it. What still has to be written outlives a kill, not a
    /// power cut. `FileBackend` takes care that the rest is read from the disk, which
    /// `tools/powercut/failed_sync.sh` and `tools/crash_rig` check for real files.
    fn next(&self, power_cut: bool) -> Arc<Self> {
        Arc::new(Self {
            data: Self::next_files(&self.data, power_cut),
            parity: Self::next_files(&self.parity, power_cut),
            cold: Self::next_files(&self.cold, power_cut),
            manifest: Mutex::new(self.manifest.lock().unwrap().clone()),
            // A staged manifest is only harmless if the commit did not claim to be durable.
            staged: Mutex::new(BTreeMap::new()),
            sealed_data: Self::next_files(&self.sealed_data, power_cut),
            sealed_parity: Self::next_files(&self.sealed_parity, power_cut),
            cold_enabled: AtomicBool::new(self.cold_enabled.load(SeqCst)),
            refuse_cold: AtomicBool::new(false),
            fault: AtomicU8::new(0),
            refused: AtomicUsize::new(self.refused.load(SeqCst)),
            parity_writes: AtomicUsize::new(0),
            parity_syncs: AtomicUsize::new(0),
        })
    }

    /// Flips a byte of a durable data frame, as a bad block would.
    fn spoil_frame(&self, lane: u16, at: u64) -> bool {
        let mut data = self.data.lock().unwrap();
        let Some(file) = data.get_mut(&lane) else { return false };
        let Some(frame) = file.platter.get_mut(&at) else { return false };
        frame[100] ^= 0x01;
        file.cached.insert(at, *frame);
        true
    }

    /// Flips a byte of a durable parity frame, leaving it stale.
    fn spoil_parity(&self, lane: u16, stripe: u64) -> bool {
        let mut parity = self.parity.lock().unwrap();
        let Some(file) = parity.get_mut(&lane) else { return false };
        let Some(frame) = file.platter.get_mut(&stripe) else { return false };
        frame[0] ^= 0x01;
        file.cached.insert(stripe, *frame);
        true
    }

    fn write_cold_frames(&self, lane: u16, commit: &ColdCommit<'_>) -> io::Result<ColdManifest> {
        let base = self.manifest.lock().unwrap().get(&lane).cloned().unwrap_or_default();
        let new = commit.plan(&base, &[]);
        let mut cold = self.cold.lock().unwrap();
        let file = cold.entry(lane).or_default();
        for segment in new.segments.iter().filter(|s| s.id >= base.next_id) {
            let image = &commit.add[(segment.id - base.next_id) as usize];
            let frames = image.data.iter().chain(image.parity.iter());
            for (i, frame) in frames.enumerate() {
                let at = segment.offset + i as u64;
                file.cached.insert(at, *frame);
                file.dirty.insert(at, *frame);
            }
        }
        Ok(new)
    }

    fn sync_cold(&self, lane: u16) -> io::Result<()> {
        let refuse = self.refuse_cold.load(SeqCst);
        let mut cold = self.cold.lock().unwrap();
        let file = cold.entry(lane).or_default();
        file.sync(refuse)
    }

    /// Spoils one used data frame of every parity stripe of `lane`.
    fn spoil_every_stripe(&self, lane: u16) -> usize {
        let mut data = self.data.lock().unwrap();
        let file = data.entry(lane).or_default();
        let frames = file.len() as usize;
        let mut spoiled = 0;
        for stripe in (0..frames).step_by(PARITY_STRIPE_K) {
            for at in stripe..(stripe + PARITY_STRIPE_K).min(frames) {
                if let Some(frame) = file.platter.get_mut(&(at as u64))
                    && frame.iter().any(|&b| b != 0)
                {
                    frame[100] ^= 1;
                    file.cached.insert(at as u64, *frame);
                    spoiled += 1;
                    break;
                }
            }
        }
        spoiled
    }
}

impl StorageBackend for Disk {
    fn supports_cold_segments(&self) -> bool {
        self.cold_enabled.load(SeqCst)
    }
    fn supports_staged_commits(&self) -> bool {
        self.cold_enabled.load(SeqCst)
    }
    fn supports_hot_rotation(&self) -> bool {
        self.cold_enabled.load(SeqCst)
    }
    fn has_sealed_hot_segment(&self, lane: u16) -> io::Result<bool> {
        Ok(self.sealed_data.lock().unwrap().contains_key(&lane))
    }
    fn rotate_hot_lane_sync_later(&self, lane: u16) -> io::Result<()> {
        let mut sealed = self.sealed_data.lock().unwrap();
        if sealed.contains_key(&lane) {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "sealed segment exists"));
        }
        let data = self.data.lock().unwrap().remove(&lane).unwrap_or_default();
        let parity = self.parity.lock().unwrap().remove(&lane).unwrap_or_default();
        sealed.insert(lane, data);
        self.sealed_parity.lock().unwrap().insert(lane, parity);
        Ok(())
    }
    fn rotate_hot_lane(&self, lane: u16) -> io::Result<()> {
        self.rotate_hot_lane_sync_later(lane)
    }
    fn sealed_frame_count(&self, lane: u16) -> io::Result<u64> {
        Ok(self.sealed_data.lock().unwrap().get(&lane).map_or(0, File::len))
    }
    fn read_sealed_frames_batch(&self, lane: u16, start: u64, count: usize) -> io::Result<Vec<Frame>> {
        let sealed = self.sealed_data.lock().unwrap();
        let Some(file) = sealed.get(&lane) else { return Ok(Vec::new()) };
        let mut out = vec![[0; FRAME_SIZE]; count];
        for (i, frame) in out.iter_mut().enumerate() {
            file.read(start + i as u64, frame);
        }
        Ok(out)
    }
    fn read_sealed_parity_frame(&self, lane: u16, stripe: u64, out: &mut Frame) -> io::Result<bool> {
        let sealed = self.sealed_parity.lock().unwrap();
        Ok(sealed.get(&lane).is_some_and(|file| file.read(stripe, out)))
    }
    fn write_sealed_frame(&self, lane: u16, at: u64, frame: &Frame) -> io::Result<()> {
        let mut sealed = self.sealed_data.lock().unwrap();
        let file = sealed.entry(lane).or_default();
        file.cached.insert(at, *frame);
        file.dirty.insert(at, *frame);
        Ok(())
    }
    fn fdatasync_sealed_hot(&self, lane: u16) -> io::Result<()> {
        let mut sealed = self.sealed_data.lock().unwrap();
        let file = sealed.entry(lane).or_default();
        file.sync(false)
    }
    fn retire_sealed_hot_segment(&self, lane: u16) -> io::Result<()> {
        self.sealed_data.lock().unwrap().remove(&lane);
        self.sealed_parity.lock().unwrap().remove(&lane);
        Ok(())
    }
    fn read_cold_manifest(&self, lane: u16) -> io::Result<Option<ColdManifest>> {
        Ok(self.manifest.lock().unwrap().get(&lane).cloned())
    }
    fn read_cold_segment(&self, lane: u16, segment: &ColdSegment) -> io::Result<(Vec<Frame>, Vec<Frame>)> {
        let cold = self.cold.lock().unwrap();
        let file = cold.get(&lane).ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
        let mut data = vec![[0; FRAME_SIZE]; segment.data_frames as usize];
        let mut parity = vec![[0; FRAME_SIZE]; segment.parity_frames as usize];
        for (i, frame) in data.iter_mut().enumerate() {
            file.read(segment.offset + i as u64, frame);
        }
        for (i, frame) in parity.iter_mut().enumerate() {
            file.read(segment.offset + segment.data_frames + i as u64, frame);
        }
        Ok((data, parity))
    }
    fn repair_cold_segment_frame(&self, lane: u16, segment: &ColdSegment, idx: u64, frame: &Frame) -> io::Result<()> {
        let mut cold = self.cold.lock().unwrap();
        let file = cold.entry(lane).or_default();
        let at = segment.offset + idx;
        file.cached.insert(at, *frame);
        file.dirty.insert(at, *frame);
        let refuse = self.refuse_cold.load(SeqCst);
        file.sync(refuse)
    }
    fn stage_cold_segments(&self, lane: u16, commit: &ColdCommit<'_>) -> io::Result<()> {
        let new = self.write_cold_frames(lane, commit)?;
        self.staged.lock().unwrap().insert(lane, new);
        Ok(())
    }
    fn commit_staged(&self, lanes: &[u16]) -> io::Result<()> {
        for &lane in lanes {
            self.sync_cold(lane)?;
        }
        for &lane in lanes {
            if let Some(manifest) = self.staged.lock().unwrap().remove(&lane) {
                self.manifest.lock().unwrap().insert(lane, manifest);
            }
        }
        Ok(())
    }
    fn commit_cold_segments(&self, lane: u16, commit: &ColdCommit<'_>) -> io::Result<ColdManifest> {
        let new = self.write_cold_frames(lane, commit)?;
        if !commit.add.is_empty() {
            self.sync_cold(lane)?;
        }
        self.manifest.lock().unwrap().insert(lane, new.clone());
        Ok(new)
    }
    fn drop_replaced(&self, lanes: &[u16]) -> io::Result<()> {
        for &lane in lanes {
            self.retire_sealed_hot_segment(lane)?;
        }
        Ok(())
    }
    fn wipe_free_cold_space(&self, _lane: u16) -> io::Result<()> {
        Ok(())
    }
    fn write_frame(&self, lane: u16, at: u64, frame: &Frame) -> io::Result<()> {
        if self.refuses(REFUSE_WRITES) {
            return Err(io::Error::from_raw_os_error(28));
        }
        let mut data = self.data.lock().unwrap();
        let file = data.entry(lane).or_default();
        file.cached.insert(at, *frame);
        file.dirty.insert(at, *frame);
        Ok(())
    }
    fn fdatasync_lane(&self, lane: u16) -> io::Result<()> {
        let refuse = self.refuses(REFUSE_SYNCS);
        self.data.lock().unwrap().entry(lane).or_default().sync(refuse)
    }
    fn read_frame(&self, lane: u16, at: u64, out: &mut Frame) -> io::Result<bool> {
        Ok(self.data.lock().unwrap().entry(lane).or_default().read(at, out))
    }
    fn lane_frame_count(&self, lane: u16) -> io::Result<u64> {
        Ok(self.data.lock().unwrap().entry(lane).or_default().len())
    }
    fn write_parity_frame(&self, lane: u16, stripe: u64, frame: &Frame) -> io::Result<()> {
        self.parity_writes.fetch_add(1, SeqCst);
        if self.refuses(REFUSE_WRITES) {
            return Err(io::Error::from_raw_os_error(28));
        }
        let mut parity = self.parity.lock().unwrap();
        let file = parity.entry(lane).or_default();
        file.cached.insert(stripe, *frame);
        file.dirty.insert(stripe, *frame);
        Ok(())
    }
    fn fdatasync_parity(&self, lane: u16) -> io::Result<()> {
        self.parity_syncs.fetch_add(1, SeqCst);
        let refuse = self.refuses(REFUSE_SYNCS) || self.refuses(REFUSE_PARITY_SYNCS);
        self.parity.lock().unwrap().entry(lane).or_default().sync(refuse)
    }
    fn read_parity_frame(&self, lane: u16, stripe: u64, out: &mut Frame) -> io::Result<bool> {
        Ok(self.parity.lock().unwrap().entry(lane).or_default().read(stripe, out))
    }
    fn truncate_lane(&self, lane: u16, data: u64, parity: u64) -> io::Result<()> {
        for (files, len) in [(&self.data, data), (&self.parity, parity)] {
            let mut files = files.lock().unwrap();
            let file = files.entry(lane).or_default();
            file.truncate(len);
            file.sync(false)?;
        }
        Ok(())
    }
}

fn open(disk: &Arc<Disk>, enable_parity: bool) -> Arc<Db> {
    let opts = KibanOmegaOptions { num_lanes: 2, arena_capacity: 256 * 1024, enable_parity, ..Default::default() };
    Arc::new(KibanOmega::open_with_backend(disk.clone(), opts).unwrap())
}

fn save(db: &Db, text: &str) -> MemoryId {
    let (id, token) = db.put_memory_cognitive(AGENT, text, &[1.0, 0.0], &[], 1e-6, 1.0, 100.0, None).unwrap();
    db.wait_durable(token).unwrap();
    id
}

fn text(db: &Db, id: MemoryId) -> Option<String> {
    // Beyond the end of the log is an error, not `None`.
    db.get_id(id).ok().flatten().map(|text| String::from_utf8(text).unwrap())
}

fn branch(db: &Db, agent: u32, trust: TrustTier) -> BranchId {
    let id = if trust.is_tainted() {
        db.fork_tainted_branch(agent, "b", trust, "test").unwrap()
    } else {
        db.fork_memory_branch(agent, "b")
    };
    let draft = ProvenanceDraft::new(trust, "test");
    let time = Bitemporal::point(100.0);
    db.put_memory_on_branch(id, "s", "from a branch", &[1.0, 0.0], &[], 1e-6, 1.0, 100.0, None, time, draft)
        .unwrap();
    id
}

fn has_merged(db: &Db, agent: u32) -> bool {
    db.search_cognitive(agent, "branch", &[1.0, 0.0], 1000.0, 9, HybridWeights::default())
        .iter()
        .any(|hit| text(db, hit.memory_id).as_deref() == Some("from a branch"))
}

/// Calls `change` while the disk fails, lets the disk recover, and cuts the power the moment
/// `change` returns. If it returned `Ok`, `is_there` has to hold on the next open.
fn told_the_truth(
    name: &str,
    prepare: impl Fn(&Db) -> u128,
    change: impl Fn(&Db, u128) -> io::Result<()> + Send + Copy + 'static,
    is_there: impl Fn(&Db, u128) -> bool,
) {
    for fault in [REFUSE_WRITES, REFUSE_SYNCS] {
        let disk = Arc::new(Disk::default());
        let db = open(&disk, true);
        let id = prepare(&db);
        db.sync_all().unwrap();
        assert!(!is_there(&open(&disk.next(true), true), id), "{name} is there before it was made");
        disk.fault.store(fault, SeqCst);
        db.wal().start_background_flusher();
        let (send, returned) = mpsc::channel();
        let (changer, its_disk) = (db.clone(), disk.clone());
        let thread = std::thread::spawn(move || {
            let result = change(&changer, id);
            send.send((result, its_disk.next(true))).unwrap();
        });
        // The flusher goes on trying, so these come by themselves.
        while disk.refused.load(SeqCst) < 20 {
            std::thread::yield_now();
        }
        let early = returned.try_recv().ok();
        let waited = early.is_none();
        disk.fault.store(HEALTHY, SeqCst);
        let (result, disk) = early.unwrap_or_else(|| returned.recv().unwrap());
        thread.join().unwrap();
        db.wal().stop_background_flusher();
        eprintln!("{name}, fault {fault}: waited for the disk: {waited}, then {result:?}");
        if result.is_ok() {
            assert!(is_there(&open(&disk, true), id), "{name} returned Ok and a power cut lost it, fault {fault}");
        }
    }
}

#[test]
fn a_merge_is_not_confirmed_before_it_is_on_disk() {
    told_the_truth(
        "merge",
        |db| branch(db, AGENT, TrustTier::VerifiedAgent).into(),
        |db, id| db.merge_memory_branch(id as BranchId).map(drop),
        |db, _| has_merged(db, AGENT),
    );
}

/// The two agents are in different lanes.
#[test]
fn a_batch_merge_is_not_confirmed_before_it_is_on_disk() {
    told_the_truth(
        "batch merge",
        |db| {
            let other = branch(db, AGENT + 1, TrustTier::VerifiedAgent);
            u128::from(branch(db, AGENT, TrustTier::VerifiedAgent)) << 64 | u128::from(other)
        },
        |db, ids| {
            let ids = [(ids >> 64) as BranchId, ids as BranchId];
            db.merge_memory_branches(&ids).into_iter().try_for_each(|merged| merged.map(drop))
        },
        |db, _| has_merged(db, AGENT) && has_merged(db, AGENT + 1),
    );
}

#[test]
fn a_promotion_is_not_confirmed_before_it_is_on_disk() {
    told_the_truth(
        "promotion",
        |db| branch(db, AGENT, TrustTier::UntrustedExternal).into(),
        |db, id| {
            let id = id as BranchId;
            let digest = db.diff_memory_branch(id)?.diff_digest;
            db.promote_tainted_branch(id, digest, TrustTier::VerifiedAgent, "reviewer").map(drop)
        },
        |db, _| has_merged(db, AGENT),
    );
}

#[test]
fn a_new_embedding_is_not_confirmed_before_it_is_on_disk() {
    told_the_truth(
        "set_embeddings",
        |db| save(db, "embedded").0,
        |db, id| db.set_embeddings(AGENT, &[(MemoryId(id), &[0.0, 1.0])]).map(drop),
        |db, _| {
            let hits = db.search_cognitive(AGENT, "", &[0.0, 1.0], 1000.0, 1, HybridWeights::default());
            hits.first().is_some_and(|hit| hit.semantic_score > 0.5)
        },
    );
}

/// A parity sync fails once, and the next one succeeds. The parity frames the failure marked clean
/// have to be written again, or a later damaged data frame cannot be repaired.
#[test]
fn a_failed_parity_sync_writes_the_parity_frames_again() {
    let disk = Arc::new(Disk::default());
    let config = WalConfig { num_lanes: 1, enable_parity: true, arena_capacity: 64 * 1024, ..Default::default() };
    let engine = WalEngine::new(disk.clone(), config);
    let mut keys = Vec::new();
    for i in 0..8u8 {
        let key = format!("key {i}").into_bytes();
        let val = vec![i + 1; 2_500];
        engine.put(0, b"p", &key, &val, None, None).unwrap();
        keys.push(key);
    }
    engine.flush_lane_for_commit(0).unwrap();
    disk.fault.store(REFUSE_PARITY_SYNCS, SeqCst);
    engine.sync_all().unwrap_err();
    disk.fault.store(HEALTHY, SeqCst);
    engine.sync_all().unwrap();
    drop(engine);

    let disk = disk.next(true);
    assert!(disk.spoil_every_stripe(0) > 0);
    let recovered = WalEngine::recover(disk.as_ref(), 1, 64 * 1024, true).unwrap();
    assert!(recovered.frames_healed_by_parity > 0);
    for key in keys {
        assert!(recovered.state.live_keys.contains_key(key.as_slice()));
    }
}

/// A sync on a cold file fails, the process restarts, and the next one reads the store. That must
/// not depend on what the failed commit staged.
#[test]
fn a_failed_sync_on_cold_files_loses_nothing() {
    for parity in [false, true] {
        let disk = Arc::new(Disk::default());
        disk.cold_enabled.store(true, SeqCst);
        let db = open(&disk, parity);
        let keep = save(&db, "keep");
        let gone = save(&db, "gone");
        let token = db.delete_memory(AGENT, gone).unwrap().unwrap();
        db.wait_durable(token).unwrap();
        db.sync_all().unwrap();
        disk.refuse_cold.store(true, SeqCst);
        db.purge_deleted().unwrap_err();
        disk.refuse_cold.store(false, SeqCst);
        // A power cut while the purge is incomplete loses none of the confirmed state.
        let disk = disk.next(true);
        drop(db);
        let db = open(&disk, parity);
        assert_eq!(text(&db, keep).as_deref(), Some("keep"), "parity {parity}");
        assert_eq!(text(&db, gone), None, "parity {parity}: deleted memory is back");
        // The next purge completes, and a further power cut still holds.
        db.purge_deleted().unwrap();
        let disk = disk.next(true);
        drop(db);
        let db = open(&disk, parity);
        assert_eq!(text(&db, keep).as_deref(), Some("keep"), "parity {parity} after purge");
        assert_eq!(text(&db, gone), None, "parity {parity}: deleted memory is back after purge");
    }
}

/// A sync fails, the process restarts, and the next one saves more. That must not depend on what the
/// first one never got to the disk.
#[test]
fn a_restart_after_a_failed_sync_loses_no_later_save() {
    for parity in [false, true] {
        for unsynced in [1, 3, 100] {
            let disk = Arc::new(Disk::default());
            let db = open(&disk, parity);
            let first = save(&db, "first");
            disk.fault.store(REFUSE_SYNCS, SeqCst);
            for i in 0..unsynced {
                let filler = format!("{i} {}", "x".repeat(1500));
                db.put_memory_cognitive(AGENT, &filler, &[1.0, 0.0], &[], 1e-6, 1.0, 100.0, None).unwrap();
            }
            db.sync_all().unwrap_err();
            drop(db);

            let disk = disk.next(false);
            let db = open(&disk, parity);
            let later = save(&db, "later");
            let db = open(&disk.next(true), parity);
            for (id, saved) in [(first, "first"), (later, "later")] {
                assert_eq!(text(&db, id).as_deref(), Some(saved), "parity {parity}, {unsynced} unsynced");
            }
        }
    }
}

/// Data frames were synced, parity was not. Reopening rebuilds and syncs the parity of every
/// full stripe, so a later bad block in one of them still heals with nothing lost.
fn stale_or_missing_parity_is_rebuilt_before_healing(stale: bool) {
    let disk = Arc::new(Disk::default());
    let config = WalConfig {
        num_lanes: 1,
        enable_parity: true,
        arena_capacity: 64 * 1024,
        ..Default::default()
    };
    let engine = WalEngine::new(disk.clone(), config);
    let mut saved = Vec::new();
    for i in 0..8u8 {
        let key = format!("key {i}").into_bytes();
        let val = vec![i + 1; 2_500];
        engine.put(0, b"p", &key, &val, None, None).unwrap();
        saved.push((key, val));
    }
    if stale {
        engine.sync_all().unwrap();
    } else {
        engine.flush_lane_for_commit(0).unwrap();
    }
    drop(engine);

    let crashed = disk.next(true);
    if stale {
        assert!(crashed.spoil_parity(0, 0), "durable parity was not there to spoil");
    }
    let recovered = WalEngine::recover(crashed.as_ref(), 1, 64 * 1024, true).unwrap();
    assert!(crashed.parity_writes.load(SeqCst) > 0, "parity was not rewritten");
    assert!(crashed.parity_syncs.load(SeqCst) > 0, "parity was not synced");
    let check = |rec: &kiban_omega::wal::RecoveredState| {
        for (key, val) in &saved {
            let entry = rec.state.live_keys.get(key.as_slice()).expect("saved key survived");
            let (_, bytes, _) = rec
                .state
                .manifold
                .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                .expect("saved value survived");
            assert_eq!(bytes, val.as_slice());
        }
    };
    check(&recovered);
    drop(recovered);

    // The rebuilt parity itself survives a power cut and heals a later bad block.
    let after_cut = crashed.next(true);
    assert!(after_cut.spoil_frame(0, 0));
    let healed = WalEngine::recover(after_cut.as_ref(), 1, 64 * 1024, true).unwrap();
    assert_eq!(healed.frames_healed_by_parity, 1);
    check(&healed);
}

#[test]
fn recovery_rebuilds_missing_parity_for_full_stripes() {
    stale_or_missing_parity_is_rebuilt_before_healing(false);
}

#[test]
fn recovery_rebuilds_stale_parity_for_full_stripes() {
    stale_or_missing_parity_is_rebuilt_before_healing(true);
}

/// A clean reopen finds every full stripe's parity in place and writes nothing.
#[test]
fn clean_reopen_does_not_rewrite_matching_parity() {
    let disk = Arc::new(Disk::default());
    let config = WalConfig {
        num_lanes: 1,
        enable_parity: true,
        arena_capacity: 64 * 1024,
        ..Default::default()
    };
    let engine = WalEngine::new(disk.clone(), config);
    for i in 0..8u8 {
        let key = format!("key {i}").into_bytes();
        engine.put(0, b"p", &key, &vec![i + 1; 2_500], None, None).unwrap();
    }
    engine.sync_all().unwrap();
    drop(engine);

    let clean = disk.next(true);
    let recovered = WalEngine::recover(clean.as_ref(), 1, 64 * 1024, true).unwrap();
    let _reopened = WalEngine::from_recovered(clean.clone(), config, recovered);
    assert_eq!(clean.parity_writes.load(SeqCst), 0, "clean reopen rewrote parity");
    assert_eq!(clean.parity_syncs.load(SeqCst), 0, "clean reopen synced parity");
}
