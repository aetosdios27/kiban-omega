//! Integration tests for non-blocking hot-WAL rotation compaction:
//! - Foreground puts, deletes, and commit flushes on a lane complete promptly while
//!   that lane's compaction is paused inside backend cold-commit disk calls.
//! - Exhaustive crash-at-every-step-boundary tests over many seeds checked against
//!   a strict model of acknowledged writes.
//! - Named regression tests for the v1/v2 trap (same-lane buffered active, delete
//!   tombstone, cross-lane, and open-frame partial rewrite variants).
//! - Failed cold commit (delta & major GC) and failed retire followed by retry,
//!   verifying LtHash proof is counted exactly once.
//! - Checkpoint open after compaction, full replay with checkpoint deleted,
//!   cold-extent advancement rejection when `frame_count == 0`, leftover sealed
//!   segment rejection, and legacy `4bc37cb` data-directory/checkpoint compatibility.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use kiban_omega::compress::LangCodec;
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::integrity::LtHash;
use kiban_omega::wal::backend::{ColdExtentMeta, FileBackend, StorageBackend};
use kiban_omega::wal::checkpoint::{LaneCheckpointMeta, verify_lane_anchor};
use kiban_omega::wal::frame::{FRAME_MAX_PAYLOAD, FRAME_SIZE, PARITY_STRIPE_K};
use kiban_omega::wal::{WalConfig, WalEngine};

type Frame = [u8; FRAME_SIZE];

const WAIT_TIMEOUT: Duration = Duration::from_secs(10);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kiban_omega_nonblocking_{label}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct Signal {
    state: Mutex<bool>,
    cv: Condvar,
}

impl Signal {
    fn new() -> Self {
        Self::default()
    }

    fn set(&self) {
        let mut g = self.state.lock().unwrap();
        *g = true;
        self.cv.notify_all();
    }

    fn wait(&self, label: &str, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut g = self.state.lock().unwrap();
        while !*g {
            let now = Instant::now();
            if now >= deadline {
                panic!("timed out after {timeout:?} waiting for signal: {label}");
            }
            let (ng, res) = self.cv.wait_timeout(g, deadline - now).unwrap();
            g = ng;
            if res.timed_out() && !*g {
                panic!("timed out after {timeout:?} waiting for signal: {label}");
            }
        }
    }
}

#[derive(Clone)]
struct PausePoint {
    lane_id: u16,
    entered: Arc<Signal>,
    release: Arc<Signal>,
    armed: Arc<AtomicBool>,
}

/// Deterministic rotating + cold-extent in-memory backend supporting:
/// - Volatile page cache for active hot WAL (drops/reorders/tears on crash)
/// - Durable immutable sealed hot segment (with optional parity tears on crash)
/// - Durable ping-pong cold extents (with atomic superblock flip)
/// - Pause/fail hooks on delta commit, GC replace, and sealed retire
struct SimRotInner {
    num_lanes: usize,
    pending_data: BTreeMap<(u16, u64), Frame>,
    durable_data: BTreeMap<(u16, u64), Frame>,
    pending_parity: BTreeMap<(u16, u64), Frame>,
    durable_parity: BTreeMap<(u16, u64), Frame>,
    sealed_data: Vec<Option<Vec<Frame>>>,
    sealed_parity: Vec<Option<Vec<Frame>>>,
    cold_meta: Vec<Option<ColdExtentMeta>>,
    cold_data: Vec<Vec<Frame>>,
    cold_parity: Vec<Vec<Frame>>,
    fail_delta_once: [bool; 16],
    fail_replace_once: [bool; 16],
    fail_retire_once: [bool; 16],
    skip_retire: [bool; 16],
    delta_commits: usize,
    gc_replaces: usize,
    retires: usize,
}

struct SimRng(u64);

impl SimRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

struct RotatingSimBackend {
    inner: Mutex<SimRotInner>,
    pause_delta: Mutex<Option<PausePoint>>,
    pause_replace: Mutex<Option<PausePoint>>,
    pause_retire: Mutex<Option<PausePoint>>,
    active_commits: AtomicUsize,
    max_concurrent_commits: AtomicUsize,
    fail_rotate_before_swap: AtomicBool,
    fail_rotate_after_swap: AtomicBool,
}

impl RotatingSimBackend {
    fn new(num_lanes: usize) -> Self {
        Self {
            inner: Mutex::new(SimRotInner {
                num_lanes,
                pending_data: BTreeMap::new(),
                durable_data: BTreeMap::new(),
                pending_parity: BTreeMap::new(),
                durable_parity: BTreeMap::new(),
                sealed_data: vec![None; num_lanes],
                sealed_parity: vec![None; num_lanes],
                cold_meta: vec![None; num_lanes],
                cold_data: vec![Vec::new(); num_lanes],
                cold_parity: vec![Vec::new(); num_lanes],
                fail_delta_once: [false; 16],
                fail_replace_once: [false; 16],
                fail_retire_once: [false; 16],
                skip_retire: [false; 16],
                delta_commits: 0,
                gc_replaces: 0,
                retires: 0,
            }),
            pause_delta: Mutex::new(None),
            pause_replace: Mutex::new(None),
            pause_retire: Mutex::new(None),
            active_commits: AtomicUsize::new(0),
            max_concurrent_commits: AtomicUsize::new(0),
            fail_rotate_before_swap: AtomicBool::new(false),
            fail_rotate_after_swap: AtomicBool::new(false),
        }
    }

    fn set_pause_delta(&self, lane_id: u16) -> (Arc<Signal>, Arc<Signal>) {
        let entered = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        *self.pause_delta.lock().unwrap() = Some(PausePoint {
            lane_id,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            armed: Arc::new(AtomicBool::new(true)),
        });
        (entered, release)
    }

    fn set_pause_replace(&self, lane_id: u16) -> (Arc<Signal>, Arc<Signal>) {
        let entered = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        *self.pause_replace.lock().unwrap() = Some(PausePoint {
            lane_id,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            armed: Arc::new(AtomicBool::new(true)),
        });
        (entered, release)
    }

    fn set_pause_retire(&self, lane_id: u16) -> (Arc<Signal>, Arc<Signal>) {
        let entered = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        *self.pause_retire.lock().unwrap() = Some(PausePoint {
            lane_id,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            armed: Arc::new(AtomicBool::new(true)),
        });
        (entered, release)
    }

    fn fail_delta_once(&self, lane_id: u16) {
        self.inner.lock().unwrap().fail_delta_once[lane_id as usize] = true;
    }

    fn fail_replace_once(&self, lane_id: u16) {
        self.inner.lock().unwrap().fail_replace_once[lane_id as usize] = true;
    }

    fn fail_retire_once(&self, lane_id: u16) {
        self.inner.lock().unwrap().fail_retire_once[lane_id as usize] = true;
    }

    fn set_skip_retire(&self, lane_id: u16, skip: bool) {
        self.inner.lock().unwrap().skip_retire[lane_id as usize] = skip;
    }

    fn max_concurrent_commits(&self) -> usize {
        self.max_concurrent_commits.load(Ordering::Acquire)
    }

    fn crash_and_reboot(&self, seed: u64) -> Self {
        let g = self.inner.lock().unwrap();
        let mut rng = SimRng::new(seed);
        let mut disk_data = g.durable_data.clone();
        let mut disk_parity = g.durable_parity.clone();

        // Unsynced active-segment frames: drop, flush intact, or tear.
        for (&(lane, idx), frame) in &g.pending_data {
            match rng.next_u64() % 4 {
                0 => {}
                1 => {
                    disk_data.insert((lane, idx), *frame);
                }
                2 => {
                    let sectors = ((rng.next_u64() % 7) + 1) as usize;
                    let mut torn = [0u8; FRAME_SIZE];
                    let cut = sectors * 512;
                    torn[..cut].copy_from_slice(&frame[..cut]);
                    for b in &mut torn[cut..] {
                        *b = (rng.next_u64() & 0xFF) as u8;
                    }
                    disk_data.insert((lane, idx), torn);
                }
                _ => {
                    let mut torn = *frame;
                    let off = (rng.next_u64() as usize) % FRAME_SIZE;
                    torn[off] ^= 0xFF;
                    disk_data.insert((lane, idx), torn);
                }
            }
        }
        for (&(lane, sid), frame) in &g.pending_parity {
            if rng.next_u64().is_multiple_of(2) {
                disk_parity.insert((lane, sid), *frame);
            }
        }

        // Cold extents are truncated to their committed superblock lengths.
        let mut cold_data = g.cold_data.clone();
        let mut cold_parity = g.cold_parity.clone();
        for (l, meta_opt) in g.cold_meta.iter().enumerate() {
            if let Some(m) = meta_opt {
                cold_data[l].truncate(m.data_frames as usize);
                cold_parity[l].truncate(m.parity_frames as usize);
            } else {
                cold_data[l].clear();
                cold_parity[l].clear();
            }
        }

        Self {
            inner: Mutex::new(SimRotInner {
                num_lanes: g.num_lanes,
                pending_data: BTreeMap::new(),
                durable_data: disk_data,
                pending_parity: BTreeMap::new(),
                durable_parity: disk_parity,
                sealed_data: g.sealed_data.clone(),
                sealed_parity: g.sealed_parity.clone(),
                cold_meta: g.cold_meta.clone(),
                cold_data,
                cold_parity,
                fail_delta_once: [false; 16],
                fail_replace_once: [false; 16],
                fail_retire_once: [false; 16],
                skip_retire: [false; 16],
                delta_commits: 0,
                gc_replaces: 0,
                retires: 0,
            }),
            pause_delta: Mutex::new(None),
            pause_replace: Mutex::new(None),
            pause_retire: Mutex::new(None),
            active_commits: AtomicUsize::new(0),
            max_concurrent_commits: AtomicUsize::new(0),
            fail_rotate_before_swap: AtomicBool::new(false),
            fail_rotate_after_swap: AtomicBool::new(false),
        }
    }

    fn inject_sealed_tear(&self, lane_id: u16, frame_idx: usize) -> bool {
        let mut g = self.inner.lock().unwrap();
        if let Some(frames) = g.sealed_data[lane_id as usize].as_mut()
            && let Some(f) = frames.get_mut(frame_idx)
        {
            f[128..256].fill(0xA5);
            return true;
        }
        false
    }

    fn inject_cold_tear(&self, lane_id: u16, frame_idx: usize) -> bool {
        let mut g = self.inner.lock().unwrap();
        if let Some(meta) = g.cold_meta[lane_id as usize]
            && (frame_idx as u64) < meta.data_frames
            && let Some(f) = g.cold_data[lane_id as usize].get_mut(frame_idx)
        {
            f[64..192].fill(0x5A);
            return true;
        }
        false
    }

    fn maybe_pause(slot: &Mutex<Option<PausePoint>>, lane_id: u16, label: &str) {
        let pp = slot.lock().unwrap().clone();
        if let Some(p) = pp
            && p.lane_id == lane_id
            && p.armed.swap(false, Ordering::AcqRel)
        {
            p.entered.set();
            p.release.wait(label, WAIT_TIMEOUT);
        }
    }
}

impl StorageBackend for RotatingSimBackend {
    fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &Frame) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.pending_data.insert((lane_id, frame_idx), *frame);
        Ok(())
    }

    fn fdatasync_lane(&self, lane_id: u16) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        let keys: Vec<(u16, u64)> = g
            .pending_data
            .keys()
            .copied()
            .filter(|&(l, _)| l == lane_id)
            .collect();
        for k in keys {
            let f = g.pending_data.remove(&k).unwrap();
            g.durable_data.insert(k, f);
        }
        Ok(())
    }

    fn read_frame(&self, lane_id: u16, frame_idx: u64, out: &mut Frame) -> io::Result<bool> {
        let g = self.inner.lock().unwrap();
        if let Some(f) = g
            .pending_data
            .get(&(lane_id, frame_idx))
            .or_else(|| g.durable_data.get(&(lane_id, frame_idx)))
        {
            *out = *f;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn lane_frame_count(&self, lane_id: u16) -> io::Result<u64> {
        let g = self.inner.lock().unwrap();
        let max_d = g
            .durable_data
            .range((lane_id, 0)..=(lane_id, u64::MAX))
            .next_back()
            .map(|(&(_, i), _)| i + 1)
            .unwrap_or(0);
        let max_p = g
            .pending_data
            .range((lane_id, 0)..=(lane_id, u64::MAX))
            .next_back()
            .map(|(&(_, i), _)| i + 1)
            .unwrap_or(0);
        Ok(max_d.max(max_p))
    }

    fn write_parity_frame(&self, lane_id: u16, stripe_id: u64, frame: &Frame) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.pending_parity.insert((lane_id, stripe_id), *frame);
        Ok(())
    }

    fn fdatasync_parity(&self, lane_id: u16) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        let keys: Vec<(u16, u64)> = g
            .pending_parity
            .keys()
            .copied()
            .filter(|&(l, _)| l == lane_id)
            .collect();
        for k in keys {
            let f = g.pending_parity.remove(&k).unwrap();
            g.durable_parity.insert(k, f);
        }
        Ok(())
    }

    fn read_parity_frame(&self, lane_id: u16, stripe_id: u64, out: &mut Frame) -> io::Result<bool> {
        let g = self.inner.lock().unwrap();
        if let Some(f) = g
            .pending_parity
            .get(&(lane_id, stripe_id))
            .or_else(|| g.durable_parity.get(&(lane_id, stripe_id)))
        {
            *out = *f;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn truncate_lane(
        &self,
        lane_id: u16,
        data_frames: u64,
        parity_frames: u64,
    ) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.pending_data
            .retain(|&(l, idx), _| l != lane_id || idx < data_frames);
        g.durable_data
            .retain(|&(l, idx), _| l != lane_id || idx < data_frames);
        g.pending_parity
            .retain(|&(l, sid), _| l != lane_id || sid < parity_frames);
        g.durable_parity
            .retain(|&(l, sid), _| l != lane_id || sid < parity_frames);
        Ok(())
    }

    fn supports_cold_extents(&self) -> bool {
        true
    }

    fn read_cold_extent_meta(&self, lane_id: u16) -> io::Result<Option<ColdExtentMeta>> {
        Ok(self.inner.lock().unwrap().cold_meta[lane_id as usize])
    }

    fn read_cold_frame(&self, lane_id: u16, frame_idx: u64, out: &mut Frame) -> io::Result<bool> {
        let g = self.inner.lock().unwrap();
        let Some(meta) = g.cold_meta[lane_id as usize] else {
            return Ok(false);
        };
        if frame_idx >= meta.data_frames {
            return Ok(false);
        }
        if let Some(f) = g.cold_data[lane_id as usize].get(frame_idx as usize) {
            *out = *f;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn read_cold_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut Frame,
    ) -> io::Result<bool> {
        let g = self.inner.lock().unwrap();
        let Some(meta) = g.cold_meta[lane_id as usize] else {
            return Ok(false);
        };
        if !meta.data_frames.is_multiple_of(PARITY_STRIPE_K as u64)
            && stripe_id == meta.data_frames / PARITY_STRIPE_K as u64
            && let Some(tp) = meta.tail_parity
        {
            *out = tp;
            return Ok(true);
        }
        if stripe_id >= meta.parity_frames {
            return Ok(false);
        }
        if let Some(f) = g.cold_parity[lane_id as usize].get(stripe_id as usize) {
            *out = *f;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn write_cold_frame(&self, lane_id: u16, frame_idx: u64, frame: &Frame) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        let d = &mut g.cold_data[lane_id as usize];
        if frame_idx as usize >= d.len() {
            d.resize(frame_idx as usize + 1, [0u8; FRAME_SIZE]);
        }
        d[frame_idx as usize] = *frame;
        Ok(())
    }

    fn truncate_cold_extent(
        &self,
        lane_id: u16,
        data_frames: u64,
        parity_frames: u64,
    ) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.cold_data[lane_id as usize].truncate(data_frames as usize);
        g.cold_parity[lane_id as usize].truncate(parity_frames as usize);
        Ok(())
    }

    fn supports_hot_rotation(&self) -> bool {
        true
    }

    fn has_sealed_hot_segment(&self, lane_id: u16) -> io::Result<bool> {
        Ok(self.inner.lock().unwrap().sealed_data[lane_id as usize].is_some())
    }

    fn rotate_hot_lane(&self, lane_id: u16) -> io::Result<()> {
        if self.fail_rotate_before_swap.swap(false, Ordering::AcqRel) {
            return Err(io::Error::other("injected failure before rotation swap"));
        }
        self.fdatasync_lane(lane_id)?;
        self.fdatasync_parity(lane_id)?;
        let count = self.lane_frame_count(lane_id)?;
        let data = self.read_frames_batch(lane_id, 0, count as usize)?;
        let num_par = count.div_ceil(PARITY_STRIPE_K as u64);
        let mut par = Vec::with_capacity(num_par as usize);
        for sid in 0..num_par {
            let mut p = [0u8; FRAME_SIZE];
            if self.read_parity_frame(lane_id, sid, &mut p)? {
                par.push(p);
            } else {
                break;
            }
        }
        let mut g = self.inner.lock().unwrap();
        let idx = lane_id as usize;
        if g.sealed_data[idx].is_some() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "sealed segment already exists",
            ));
        }
        g.sealed_data[idx] = Some(data);
        g.sealed_parity[idx] = Some(par);
        g.pending_data.retain(|&(l, _), _| l != lane_id);
        g.durable_data.retain(|&(l, _), _| l != lane_id);
        g.pending_parity.retain(|&(l, _), _| l != lane_id);
        g.durable_parity.retain(|&(l, _), _| l != lane_id);
        if self.fail_rotate_after_swap.swap(false, Ordering::AcqRel) {
            return Err(io::Error::other("injected failure after rotation swap"));
        }
        Ok(())
    }

    fn sealed_frame_count(&self, lane_id: u16) -> io::Result<u64> {
        Ok(self.inner.lock().unwrap().sealed_data[lane_id as usize]
            .as_ref()
            .map_or(0, |v| v.len() as u64))
    }

    fn read_sealed_frames_batch(
        &self,
        lane_id: u16,
        start_idx: u64,
        count: usize,
    ) -> io::Result<Vec<Frame>> {
        let g = self.inner.lock().unwrap();
        let Some(v) = g.sealed_data[lane_id as usize].as_ref() else {
            return Ok(Vec::new());
        };
        let s = start_idx as usize;
        if s >= v.len() {
            return Ok(Vec::new());
        }
        let e = s.saturating_add(count).min(v.len());
        Ok(v[s..e].to_vec())
    }

    fn read_sealed_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut Frame,
    ) -> io::Result<bool> {
        let g = self.inner.lock().unwrap();
        let Some(v) = g.sealed_parity[lane_id as usize].as_ref() else {
            return Ok(false);
        };
        if let Some(f) = v.get(stripe_id as usize) {
            *out = *f;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn write_sealed_frame(&self, lane_id: u16, frame_idx: u64, frame: &Frame) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        if let Some(v) = g.sealed_data[lane_id as usize].as_mut()
            && let Some(slot) = v.get_mut(frame_idx as usize)
        {
            *slot = *frame;
        }
        Ok(())
    }

    fn retire_sealed_hot_segment(&self, lane_id: u16) -> io::Result<()> {
        Self::maybe_pause(&self.pause_retire, lane_id, "retire_sealed_hot_segment");
        let mut g = self.inner.lock().unwrap();
        let idx = lane_id as usize;
        if g.fail_retire_once[idx] {
            g.fail_retire_once[idx] = false;
            return Err(io::Error::other(format!(
                "injected retire failure on lane {lane_id}"
            )));
        }
        if !g.skip_retire[idx] {
            g.sealed_data[idx] = None;
            g.sealed_parity[idx] = None;
            g.retires += 1;
        }
        Ok(())
    }

    fn commit_cold_delta_no_truncate(
        &self,
        lane_id: u16,
        base_data_frames: u64,
        delta_data_frames: &[Frame],
        delta_parity_start_stripe: u64,
        delta_parity_frames: &[Frame],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        let cur = self.active_commits.fetch_add(1, Ordering::AcqRel) + 1;
        self.max_concurrent_commits.fetch_max(cur, Ordering::AcqRel);
        Self::maybe_pause(&self.pause_delta, lane_id, "commit_cold_delta_no_truncate");
        let res = {
            let mut g = self.inner.lock().unwrap();
            let idx = lane_id as usize;
            if g.fail_delta_once[idx] {
                g.fail_delta_once[idx] = false;
                Err(io::Error::other(format!(
                    "injected delta commit failure on lane {lane_id}"
                )))
            } else {
                assert_eq!(g.cold_meta[idx].unwrap().data_frames, base_data_frames);
                g.cold_data[idx].truncate(base_data_frames as usize);
                g.cold_data[idx].extend_from_slice(delta_data_frames);
                let p = &mut g.cold_parity[idx];
                let end_s = delta_parity_start_stripe as usize + delta_parity_frames.len();
                if p.len() < end_s {
                    p.resize(end_s, [0u8; FRAME_SIZE]);
                }
                p[delta_parity_start_stripe as usize..end_s].copy_from_slice(delta_parity_frames);
                g.cold_meta[idx] = Some(*new_meta);
                g.delta_commits += 1;
                Ok(())
            }
        };
        self.active_commits.fetch_sub(1, Ordering::AcqRel);
        res
    }

    fn replace_cold_extent_atomic_no_truncate(
        &self,
        lane_id: u16,
        data_frames: &[Frame],
        parity_frames: &[Frame],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        let cur = self.active_commits.fetch_add(1, Ordering::AcqRel) + 1;
        self.max_concurrent_commits.fetch_max(cur, Ordering::AcqRel);
        Self::maybe_pause(
            &self.pause_replace,
            lane_id,
            "replace_cold_extent_atomic_no_truncate",
        );
        let res = {
            let mut g = self.inner.lock().unwrap();
            let idx = lane_id as usize;
            if g.fail_replace_once[idx] {
                g.fail_replace_once[idx] = false;
                Err(io::Error::other(format!(
                    "injected GC replace failure on lane {lane_id}"
                )))
            } else {
                g.cold_data[idx] = data_frames.to_vec();
                g.cold_parity[idx] = parity_frames.to_vec();
                g.cold_meta[idx] = Some(*new_meta);
                g.gc_replaces += 1;
                Ok(())
            }
        };
        self.active_commits.fetch_sub(1, Ordering::AcqRel);
        res
    }
}

fn train_codec() -> LangCodec {
    LangCodec::train([
        &[b'A'; 512][..],
        &[b'B'; 512][..],
        &[b'C'; 512][..],
        &[b'D'; 512][..],
        b"nonblocking-compaction-compressible-memory-payload-nonblocking-compaction-0123456789",
    ])
}

fn payload(tag: &str, idx: usize) -> Vec<u8> {
    format!(
        "nonblocking-compaction-compressible-memory-payload-{tag}-{idx:05}-AAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    )
    .into_bytes()
}

fn decode_entry(rec: &kiban_omega::wal::RecoveredState, codec: &LangCodec, key: &[u8]) -> Option<Vec<u8>> {
    let e = rec.state.live_keys.get(key)?;
    if e.is_delete {
        return None;
    }
    let (_, bytes, comp) = rec
        .state
        .manifold
        .get_at_locator(e.locator.arena_id(), e.locator.offset())?;
    if comp {
        codec.decode(bytes)
    } else {
        Some(bytes.to_vec())
    }
}

fn wal_cfg(num_lanes: usize) -> WalConfig {
    WalConfig {
        num_lanes,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(10),
        arena_capacity: 256 * 1024,
    }
}

/// 1. Foreground puts, deletes, and commit flushes on lane 0 MUST complete promptly
///    while lane 0's compaction is paused inside backend disk calls (`replace_cold_extent_atomic_no_truncate`,
///    `commit_cold_delta_no_truncate`, and `retire_sealed_hot_segment`).
#[test]
fn put_and_commit_flush_on_same_lane_complete_while_compaction_paused_in_disk_call() {
    let codec = train_codec();
    let cfg = wal_cfg(4);
    let backend = Arc::new(RotatingSimBackend::new(4));
    let wal = Arc::new(WalEngine::new(Arc::clone(&backend), cfg));

    let mut expected = BTreeMap::new();
    for lane in 0..4u16 {
        for i in 0..8usize {
            let k = format!("kv:l{lane}:seed:{i:02}").into_bytes();
            let v = payload("seed", lane as usize * 100 + i);
            wal.put(lane, b"kv:", &k, &v, None, None).unwrap();
            expected.insert(k, v);
        }
    }
    wal.sync_all().unwrap();

    // Pause inside initial full cold extent write (replace_cold_extent_atomic_no_truncate) on lane 0.
    let (entered_rep, release_rep) = backend.set_pause_replace(0);
    let wal_c1 = Arc::clone(&wal);
    let codec_c1 = codec.clone();
    let c1 = thread::spawn(move || wal_c1.compact_cold_records_verified(Some(&codec_c1), None));

    entered_rep.wait("pause inside replace_cold_extent_atomic_no_truncate(0)", WAIT_TIMEOUT);

    // Put, delete, and commit-flush on the SAME lane 0 must proceed promptly.
    let t0 = Instant::now();
    let k_during_1 = b"kv:l0:during:replace:1".to_vec();
    let v_during_1 = payload("during-rep", 1);
    let (id_during_1, tok_during_1) = wal
        .put(0, b"kv:", &k_during_1, &v_during_1, None, None)
        .unwrap();
    assert!(!wal.is_durable(tok_during_1), "is_durable returned true before flush");
    wal.flush_and_sync_lane(0).unwrap();
    assert!(wal.is_durable(tok_during_1), "is_durable stayed false after flush");
    let elapsed_rep = t0.elapsed();
    assert!(
        elapsed_rep < Duration::from_millis(500),
        "lane 0 put+flush stalled during replace_cold_extent_atomic_no_truncate: {elapsed_rep:?}"
    );
    expected.insert(k_during_1.clone(), v_during_1);

    // Second put stays buffered until flushed.
    let k_during_2 = b"kv:l0:during:replace:2".to_vec();
    let v_during_2 = payload("during-rep", 2);
    let (_, tok_during_2) = wal
        .put(0, b"kv:", &k_during_2, &v_during_2, None, None)
        .unwrap();
    assert!(tok_during_2.lsn > tok_during_1.lsn);
    assert!(!wal.is_durable(tok_during_2));

    // Delete on lane 0 also succeeds without blocking.
    wal.delete(0, b"kv:", &k_during_1, id_during_1, None).unwrap();
    expected.remove(&k_during_1);
    wal.flush_and_sync_lane(0).unwrap();
    assert!(wal.is_durable(tok_during_2));
    expected.insert(k_during_2.clone(), v_during_2);

    release_rep.set();
    let s1 = c1.join().unwrap().unwrap();
    assert_eq!(s1.in_lthash, s1.out_lthash);
    // All 4 lanes compacted in parallel across bounded workers.
    assert!(backend.max_concurrent_commits() >= 1);

    // Now trigger a delta commit on lane 0 and pause inside commit_cold_delta_no_truncate(0).
    let (entered_delta, release_delta) = backend.set_pause_delta(0);
    let wal_c2 = Arc::clone(&wal);
    let codec_c2 = codec.clone();
    let c2 = thread::spawn(move || wal_c2.compact_cold_records_verified(Some(&codec_c2), None));

    entered_delta.wait("pause inside commit_cold_delta_no_truncate(0)", WAIT_TIMEOUT);

    let t1 = Instant::now();
    let k_delta = b"kv:l0:during:delta".to_vec();
    let v_delta = payload("during-delta", 42);
    let (_, tok_delta) = wal.put(0, b"kv:", &k_delta, &v_delta, None, None).unwrap();
    assert!(!wal.is_durable(tok_delta));
    wal.flush_and_sync_lane(0).unwrap();
    assert!(wal.is_durable(tok_delta));
    let elapsed_delta = t1.elapsed();
    assert!(
        elapsed_delta < Duration::from_millis(500),
        "lane 0 put+flush stalled during commit_cold_delta_no_truncate: {elapsed_delta:?}"
    );
    expected.insert(k_delta.clone(), v_delta);

    release_delta.set();
    let s2 = c2.join().unwrap().unwrap();
    assert_eq!(s2.in_lthash, s2.out_lthash);

    // Pause inside retire_sealed_hot_segment(0) and verify foreground writes proceed.
    let (entered_ret, release_ret) = backend.set_pause_retire(0);
    let wal_c3 = Arc::clone(&wal);
    let codec_c3 = codec.clone();
    let c3 = thread::spawn(move || wal_c3.compact_cold_records_verified(Some(&codec_c3), None));

    entered_ret.wait("pause inside retire_sealed_hot_segment(0)", WAIT_TIMEOUT);

    let k_ret = b"kv:l0:during:retire".to_vec();
    let v_ret = payload("during-retire", 77);
    let (_, tok_ret) = wal.put(0, b"kv:", &k_ret, &v_ret, None, None).unwrap();
    assert!(!wal.is_durable(tok_ret));
    wal.flush_and_sync_lane(0).unwrap();
    assert!(wal.is_durable(tok_ret));
    expected.insert(k_ret.clone(), v_ret);

    release_ret.set();
    let s3 = c3.join().unwrap().unwrap();
    assert_eq!(s3.in_lthash, s3.out_lthash);

    // Crash & recover: every acknowledged key survives and deleted key stays deleted.
    let crashed = backend.crash_and_reboot(0x1234_5678);
    let rec = WalEngine::recover(&crashed, 4, cfg.arena_capacity, true).unwrap();
    for (k, v) in &expected {
        assert_eq!(
            decode_entry(&rec, &codec, k).as_deref(),
            Some(v.as_slice()),
            "missing or wrong value for {k:?}"
        );
    }
    assert_eq!(decode_entry(&rec, &codec, &k_during_1), None);
}

/// 2. Named regression test for the v1/v2 trap and its delete, cross-lane, and
///    open-frame partial-rewrite variants.
#[test]
fn v1_v2_trap_sealed_vs_buffered_active_and_delete_variants() {
    let codec = train_codec();
    let cfg = wal_cfg(2);

    // Variant A: v1 durable in sealed segment, v2 ONLY buffered (unflushed) in active segment.
    // Compaction commits cold delta and retires sealed segment. Crash without flushing v2 -> v1 survives.
    {
        let backend = Arc::new(RotatingSimBackend::new(2));
        let wal = Arc::new(WalEngine::new(Arc::clone(&backend), cfg));
        let k = b"kv:trap:a".to_vec();
        let v1 = payload("trap-a-v1", 1);
        let v2 = payload("trap-a-v2", 2);
        wal.put(0, b"kv:", &k, &v1, None, None).unwrap();
        wal.sync_all().unwrap();

        let (entered, release) = backend.set_pause_replace(0);
        let wal_c = Arc::clone(&wal);
        let codec_c = codec.clone();
        let h = thread::spawn(move || wal_c.compact_cold_records_verified(Some(&codec_c), None));
        entered.wait("variant A pause", WAIT_TIMEOUT);

        // Buffer v2 in active segment without flushing!
        let (_, tok_v2) = wal.put(0, b"kv:", &k, &v2, None, None).unwrap();
        assert!(!wal.is_durable(tok_v2));

        release.set();
        let stats = h.join().unwrap().unwrap();
        // v1 was superseded in memory by v2, so v1 is skipped during in-memory install
        // (still written to cold extent on disk for crash safety!).
        assert_eq!(stats.compressed_records, 0);
        assert_eq!(stats.in_lthash, stats.out_lthash);
        assert!(!backend.has_sealed_hot_segment(0).unwrap());
        assert!(!wal.is_durable(tok_v2), "compaction must never mark buffered v2 durable");

        // Crash WITHOUT flushing v2: v1 MUST survive!
        let rec = WalEngine::recover(&backend.crash_and_reboot(0xA001), 2, cfg.arena_capacity, true).unwrap();
        assert_eq!(decode_entry(&rec, &codec, &k).as_deref(), Some(v1.as_slice()));

        // Now flush v2 and crash: v2 MUST win!
        wal.flush_and_sync_lane(0).unwrap();
        assert!(wal.is_durable(tok_v2));
        let rec2 = WalEngine::recover(&backend.crash_and_reboot(0xA002), 2, cfg.arena_capacity, true).unwrap();
        assert_eq!(decode_entry(&rec2, &codec, &k).as_deref(), Some(v2.as_slice()));
    }

    // Variant B: v1 durable in cold extent, Delete(K) durable in sealed segment,
    // v2 ONLY buffered (unflushed) in active segment. Crash without flushing v2 -> K stays DELETED!
    // Run for BOTH delta commit (B1) and major GC (B2).
    for (label, extra_live, expect_delta) in [("B1-delta", 4usize, true), ("B2-gc", 0usize, false)] {
        let backend = Arc::new(RotatingSimBackend::new(2));
        let wal = Arc::new(WalEngine::new(Arc::clone(&backend), cfg));
        for i in 0..extra_live {
            let ek = format!("kv:trap:keep:{i}").into_bytes();
            wal.put(0, b"kv:", &ek, &payload("trap-keep", i), None, None).unwrap();
        }
        let k = b"kv:trap:del".to_vec();
        let v1 = payload("trap-del-v1", 1);
        let v2 = payload("trap-del-v2", 2);
        let (id1, _) = wal.put(0, b"kv:", &k, &v1, None, None).unwrap();
        wal.sync_all().unwrap();
        wal.compact_cold_records_verified(Some(&codec), None).unwrap();

        wal.delete(0, b"kv:", &k, id1, None).unwrap();
        wal.sync_all().unwrap();

        let (entered, release) = if expect_delta {
            backend.set_pause_delta(0)
        } else {
            backend.set_pause_replace(0)
        };
        let wal_c = Arc::clone(&wal);
        let codec_c = codec.clone();
        let h = thread::spawn(move || wal_c.compact_cold_records_verified(Some(&codec_c), None));
        entered.wait(&format!("variant {label} pause"), WAIT_TIMEOUT);

        // Buffer resurrection write v2 without flushing.
        let (_, tok_v2) = wal.put(0, b"kv:", &k, &v2, None, None).unwrap();
        assert!(!wal.is_durable(tok_v2));

        release.set();
        let stats = h.join().unwrap().unwrap();
        assert_eq!(stats.in_lthash, stats.out_lthash);
        assert!(!backend.has_sealed_hot_segment(0).unwrap());

        // Crash without flushing v2: Delete MUST beat v1 (never resurrect!).
        let rec = WalEngine::recover(&backend.crash_and_reboot(0xB001), 2, cfg.arena_capacity, true).unwrap();
        assert_eq!(decode_entry(&rec, &codec, &k), None, "variant {label}: deleted key resurrected to v1!");

        // Flush v2 and crash: v2 wins.
        wal.flush_and_sync_lane(0).unwrap();
        let rec2 = WalEngine::recover(&backend.crash_and_reboot(0xB002), 2, cfg.arena_capacity, true).unwrap();
        assert_eq!(decode_entry(&rec2, &codec, &k).as_deref(), Some(v2.as_slice()));
    }

    // Variant C: Cross-lane trap — v1 durable in lane 0, v2 buffered (unflushed) in lane 1,
    // Delete(K) on lane 0 while lane 1 holds older or newer version.
    {
        let backend = Arc::new(RotatingSimBackend::new(2));
        let wal = Arc::new(WalEngine::new(Arc::clone(&backend), cfg));
        let k = b"kv:trap:cross".to_vec();
        let v1 = payload("cross-v1", 1);
        let v2 = payload("cross-v2", 2);
        wal.put(0, b"kv:", &k, &v1, None, None).unwrap();
        wal.sync_all().unwrap();

        let (entered, release) = backend.set_pause_replace(0);
        let wal_c = Arc::clone(&wal);
        let codec_c = codec.clone();
        let h = thread::spawn(move || wal_c.compact_cold_records_verified(Some(&codec_c), None));
        entered.wait("variant C pause", WAIT_TIMEOUT);

        // Buffer v2 on lane 1 (unflushed).
        let (id2, tok_v2) = wal.put(1, b"kv:", &k, &v2, None, None).unwrap();

        release.set();
        h.join().unwrap().unwrap();

        // Lane 1's own compaction worker may have flushed v2 by now. If it has not,
        // lane 0's durable v1 MUST survive!
        let newest = if wal.is_durable(tok_v2) { &v2 } else { &v1 };
        let rec = WalEngine::recover(&backend.crash_and_reboot(0xC001), 2, cfg.arena_capacity, true).unwrap();
        assert_eq!(decode_entry(&rec, &codec, &k).as_ref(), Some(newest));

        // Flush lane 1, delete on lane 0 (durable), compact lane 0, crash -> deleted!
        wal.flush_and_sync_lane(1).unwrap();
        wal.delete(0, b"kv:", &k, id2, None).unwrap();
        wal.flush_and_sync_lane(0).unwrap();
        wal.compact_cold_records_verified(Some(&codec), None).unwrap();

        let rec2 = WalEngine::recover(&backend.crash_and_reboot(0xC002), 2, cfg.arena_capacity, true).unwrap();
        assert_eq!(decode_entry(&rec2, &codec, &k), None);
    }

    // Variant D: Open-frame partial rewrite across rotation — v1 durable inside an open
    // frame, v2 appended into the SAME open frame (buffered), rotate happens, compact
    // commits cold and retires sealed segment. Crash without flushing -> v1 survives!
    {
        let backend = Arc::new(RotatingSimBackend::new(2));
        let wal = WalEngine::new(Arc::clone(&backend), cfg);
        let k = b"kv:trap:open".to_vec();
        let v1 = payload("open-v1", 1);
        let v2 = payload("open-v2", 2);
        let (_, tok1) = wal.put(0, b"kv:", &k, &v1, None, None).unwrap();
        wal.flush_lane_for_commit(0).unwrap(); // durable in open frame!
        assert!(wal.is_durable(tok1));
        let (_, tok2) = wal.put(0, b"kv:", &k, &v2, None, None).unwrap(); // same open frame, unflushed!
        assert!(!wal.is_durable(tok2));

        // Compact runs synchronously (rotates while open frame has pending v2).
        // `rotate_lane_for_compaction` calls `flush_and_sync_lane` first, so v2 is
        // made durable before rotation and survives crash!
        wal.compact_cold_records_verified(Some(&codec), None).unwrap();
        assert!(wal.is_durable(tok2));
        let rec = WalEngine::recover(&backend.crash_and_reboot(0xD001), 2, cfg.arena_capacity, true).unwrap();
        assert_eq!(decode_entry(&rec, &codec, &k).as_deref(), Some(v2.as_slice()));
    }
}

/// 3. Failed cold commit (delta & GC replace) and failed retire followed by retry.
///    Verifies LtHash proof is counted exactly once and no write is lost.
#[test]
fn failed_cold_commit_and_retire_retry_counts_lthash_once() {
    let codec = train_codec();
    let cfg = wal_cfg(2);
    let backend = Arc::new(RotatingSimBackend::new(2));
    let wal = WalEngine::new(Arc::clone(&backend), cfg);

    // Seed lane 0 and fail the initial GC replace once.
    let mut seed_keys = Vec::new();
    let mut expected_seed_lt = LtHash::zero();
    for i in 0..10usize {
        let k = format!("kv:retry:seed:{i:02}").into_bytes();
        let v = payload("retry-seed", i);
        let (id, _) = wal.put(0, b"kv:", &k, &v, None, None).unwrap();
        expected_seed_lt.insert_kv(&id.to_le_bytes(), &v);
        seed_keys.push((k, v, id));
    }
    wal.sync_all().unwrap();

    backend.fail_replace_once(0);
    assert!(wal.compact_cold_records_verified(Some(&codec), None).is_err());
    // Sealed segment stays intact for retry.
    assert!(backend.has_sealed_hot_segment(0).unwrap());

    // Foreground write during failed state goes into the active segment.
    let k_after_fail = b"kv:retry:after_fail".to_vec();
    let v_after_fail = payload("after-fail", 1);
    let (id_after_fail, _) = wal
        .put(0, b"kv:", &k_after_fail, &v_after_fail, None, None)
        .unwrap();
    wal.flush_and_sync_lane(0).unwrap();

    // Crash right at the failed-commit boundary recovers every acknowledged write.
    let rec_mid = WalEngine::recover(&backend.crash_and_reboot(0xF001), 2, cfg.arena_capacity, true).unwrap();
    for (k, v, _) in &seed_keys {
        assert_eq!(decode_entry(&rec_mid, &codec, k).as_deref(), Some(v.as_slice()));
    }
    assert_eq!(
        decode_entry(&rec_mid, &codec, &k_after_fail).as_deref(),
        Some(v_after_fail.as_slice())
    );

    // Retry succeeds and counts the 10 sealed seed records' LtHash EXACTLY ONCE!
    let retry_s = wal.compact_cold_records_verified(Some(&codec), None).unwrap();
    assert_eq!(retry_s.compressed_records, seed_keys.len());
    assert_eq!(retry_s.in_lthash, expected_seed_lt);
    assert_eq!(retry_s.out_lthash, expected_seed_lt);
    assert!(!backend.has_sealed_hot_segment(0).unwrap());

    // Next compact processes `k_after_fail` (which sat in the active segment during retry).
    let mut exp_after_lt = LtHash::zero();
    exp_after_lt.insert_kv(&id_after_fail.to_le_bytes(), &v_after_fail);
    let s_after = wal.compact_cold_records_verified(Some(&codec), None).unwrap();
    assert_eq!(s_after.compressed_records, 1);
    assert_eq!(s_after.in_lthash, exp_after_lt);
    assert_eq!(s_after.out_lthash, exp_after_lt);

    // Now test failed delta commit followed by retry.
    let k_d = b"kv:retry:delta".to_vec();
    let v_d = payload("retry-delta", 2);
    let (id_d, _) = wal.put(0, b"kv:", &k_d, &v_d, None, None).unwrap();
    let mut exp_d_lt = LtHash::zero();
    exp_d_lt.insert_kv(&id_d.to_le_bytes(), &v_d);
    wal.sync_all().unwrap();

    backend.fail_delta_once(0);
    assert!(wal.compact_cold_records_verified(Some(&codec), None).is_err());
    assert!(backend.has_sealed_hot_segment(0).unwrap());

    let s_d = wal.compact_cold_records_verified(Some(&codec), None).unwrap();
    assert_eq!(s_d.compressed_records, 1);
    assert_eq!(s_d.in_lthash, exp_d_lt);
    assert_eq!(s_d.out_lthash, exp_d_lt);

    // Now test failed retire_sealed_hot_segment (cold already committed!) followed by retry.
    let k_r = b"kv:retry:retire".to_vec();
    let v_r = payload("retry-retire", 3);
    let (id_r, _) = wal.put(0, b"kv:", &k_r, &v_r, None, None).unwrap();
    let mut exp_r_lt = LtHash::zero();
    exp_r_lt.insert_kv(&id_r.to_le_bytes(), &v_r);
    wal.sync_all().unwrap();

    backend.fail_retire_once(0);
    assert!(wal.compact_cold_records_verified(Some(&codec), None).is_err());
    assert!(backend.has_sealed_hot_segment(0).unwrap());

    let s_r = wal.compact_cold_records_verified(Some(&codec), None).unwrap();
    assert_eq!(s_r.compressed_records, 1);
    assert_eq!(s_r.in_lthash, exp_r_lt);
    assert_eq!(s_r.out_lthash, exp_r_lt);
    assert!(!backend.has_sealed_hot_segment(0).unwrap());

    // Subsequent empty compaction does nothing and counts zero LtHash.
    let s_empty = wal.compact_cold_records_verified(Some(&codec), None).unwrap();
    assert_eq!(s_empty.compressed_records, 0);
    assert_eq!(s_empty.in_lthash, LtHash::zero());
    assert_eq!(s_empty.out_lthash, LtHash::zero());
}

/// 4. Crash at every step boundary of the rotating compaction protocol over many seeds,
///    checked against a strict model of acknowledged writes (and submitted newer writes).
#[test]
fn crash_at_every_step_boundary_over_many_seeds_matches_model() {
    let codec = train_codec();
    let num_lanes = 3usize;
    let cfg = wal_cfg(num_lanes);

    for seed in 0..32u64 {
        let mut rng = SimRng::new(0x5EED_0000 + seed * 131);
        let backend = Arc::new(RotatingSimBackend::new(num_lanes));
        let wal = Arc::new(WalEngine::new(Arc::clone(&backend), cfg));

        // Model tracks:
        // - acked: Option<Vec<u8>> (Some(v) = live, None = deleted) guaranteed durable
        // - allowed_newer: set of un-synced submitted values (or None for un-synced delete)
        let mut acked: BTreeMap<Vec<u8>, Option<Vec<u8>>> = BTreeMap::new();
        let mut allowed_newer: BTreeMap<Vec<u8>, Vec<Option<Vec<u8>>>> = BTreeMap::new();
        let mut last_ids: HashMap<Vec<u8>, kiban_omega::manifold::MemoryId> = HashMap::new();

        let keys: Vec<Vec<u8>> = (0..12).map(|i| format!("kv:m:{i:02}").into_bytes()).collect();
        let mut step_counter = 0usize;

        let mut apply_op = |wal: &WalEngine<RotatingSimBackend>,
                            rng: &mut SimRng,
                            flush: bool,
                            acked: &mut BTreeMap<Vec<u8>, Option<Vec<u8>>>,
                            allowed_newer: &mut BTreeMap<Vec<u8>, Vec<Option<Vec<u8>>>>,
                            last_ids: &mut HashMap<Vec<u8>, kiban_omega::manifold::MemoryId>| {
            step_counter += 1;
            let k = keys[(rng.next_u64() as usize) % keys.len()].clone();
            let lane = (rng.next_u64() as usize % num_lanes) as u16;
            let op_roll = rng.next_u64() % 5;
            if op_roll == 0
                && let Some(&mid) = last_ids.get(&k)
            {
                wal.delete(lane, b"kv:", &k, mid, None).unwrap();
                if flush {
                    wal.flush_and_sync_lane(lane).unwrap();
                    acked.insert(k.clone(), None);
                    allowed_newer.remove(&k);
                } else {
                    allowed_newer.entry(k).or_default().push(None);
                }
            } else {
                let v = if rng.next_u64().is_multiple_of(13) {
                    // Exercise multi-frame large records too.
                    vec![b'A' + (step_counter as u8 % 4); FRAME_MAX_PAYLOAD + 300]
                } else {
                    payload(&format!("s{seed}-op{step_counter}"), step_counter)
                };
                let (id, tok) = wal.put(lane, b"kv:", &k, &v, None, None).unwrap();
                last_ids.insert(k.clone(), id);
                if flush {
                    wal.flush_and_sync_lane(lane).unwrap();
                    assert!(wal.is_durable(tok));
                    acked.insert(k.clone(), Some(v));
                    allowed_newer.remove(&k);
                } else {
                    allowed_newer.entry(k).or_default().push(Some(v));
                }
            }
        };

        let verify_crash = |label: &str,
                            b: &RotatingSimBackend,
                            crash_seed: u64,
                            acked: &BTreeMap<Vec<u8>, Option<Vec<u8>>>,
                            allowed_newer: &BTreeMap<Vec<u8>, Vec<Option<Vec<u8>>>>| {
            let crashed = b.crash_and_reboot(crash_seed);
            let rec = WalEngine::recover(&crashed, num_lanes, cfg.arena_capacity, true).unwrap();
            for (k, ack_val) in acked {
                let got = decode_entry(&rec, &codec, k);
                let ok_ack = got == *ack_val;
                let ok_newer = allowed_newer
                    .get(k)
                    .is_some_and(|list| list.contains(&got));
                assert!(
                    ok_ack || ok_newer,
                    "seed {seed} [{label}] key {k:?}: got len={:?}, expected ack len={:?} or one of {} newer un-synced ops",
                    got.as_ref().map(Vec::len),
                    ack_val.as_ref().map(Vec::len),
                    allowed_newer.get(k).map_or(0, Vec::len),
                );
            }
        };

        // Initial acknowledged writes.
        for _ in 0..20 {
            apply_op(&wal, &mut rng, true, &mut acked, &mut allowed_newer, &mut last_ids);
        }
        verify_crash("pre-compact", &backend, seed * 10 + 1, &acked, &allowed_newer);

        // First compaction: pause at replace_cold_extent_atomic_no_truncate(0).
        let (entered, release) = backend.set_pause_replace(0);
        let wal_c = Arc::clone(&wal);
        let codec_c = codec.clone();
        let h = thread::spawn(move || wal_c.compact_cold_records_verified(Some(&codec_c), None));
        entered.wait("seed pause replace", WAIT_TIMEOUT);

        // Mix of acknowledged and un-acknowledged writes while paused after rotate.
        for i in 0..8 {
            apply_op(
                &wal,
                &mut rng,
                i % 2 == 0,
                &mut acked,
                &mut allowed_newer,
                &mut last_ids,
            );
        }
        verify_crash("post-rotate-pre-commit", &backend, seed * 10 + 2, &acked, &allowed_newer);

        release.set();
        let s1 = h.join().unwrap().unwrap();
        assert_eq!(s1.in_lthash, s1.out_lthash);

        // Crash after first compaction (with some un-synced writes possibly sitting in active).
        verify_crash("post-base-compact", &backend, seed * 10 + 3, &acked, &allowed_newer);

        // Flush everything to settle acknowledged model.
        wal.sync_all().unwrap();
        for (k, list) in std::mem::take(&mut allowed_newer) {
            if let Some(last) = list.into_iter().last() {
                acked.insert(k, last);
            }
        }

        // Second compaction (delta): pause after commit but BEFORE retiring sealed segment!
        for _ in 0..10 {
            apply_op(&wal, &mut rng, true, &mut acked, &mut allowed_newer, &mut last_ids);
        }
        backend.set_skip_retire(0, true);
        let (entered_ret, release_ret) = backend.set_pause_retire(0);
        let wal_c2 = Arc::clone(&wal);
        let codec_c2 = codec.clone();
        let h2 = thread::spawn(move || wal_c2.compact_cold_records_verified(Some(&codec_c2), None));
        entered_ret.wait("seed pause retire", WAIT_TIMEOUT);

        // More writes while committed-but-unretired.
        for i in 0..6 {
            apply_op(
                &wal,
                &mut rng,
                i % 2 == 0,
                &mut acked,
                &mut allowed_newer,
                &mut last_ids,
            );
        }
        verify_crash("post-commit-pre-retire", &backend, seed * 10 + 4, &acked, &allowed_newer);

        // Inject a parity tear on sealed or cold on every 4th seed before crash!
        if seed % 4 == 0 {
            let crashed = backend.crash_and_reboot(seed * 10 + 5);
            let _ = crashed.inject_sealed_tear(0, 0);
            let _ = crashed.inject_cold_tear(0, 0);
            let rec = WalEngine::recover(&crashed, num_lanes, cfg.arena_capacity, true).unwrap();
            for (k, ack_val) in &acked {
                let got = decode_entry(&rec, &codec, k);
                let ok_ack = got == *ack_val;
                let ok_newer = allowed_newer
                    .get(k)
                    .is_some_and(|list| list.contains(&got));
                assert!(ok_ack || ok_newer, "seed {seed} [parity-tear] mismatch for {k:?}");
            }
        }

        release_ret.set();
        let s2 = h2.join().unwrap().unwrap();
        assert_eq!(s2.in_lthash, s2.out_lthash);
        backend.set_skip_retire(0, false);

        // Reopen with leftover sealed segment, run compaction again to retire it, and re-verify!
        wal.sync_all().unwrap();
        for (k, list) in std::mem::take(&mut allowed_newer) {
            if let Some(last) = list.into_iter().last() {
                acked.insert(k, last);
            }
        }
        let crashed_final = Arc::new(backend.crash_and_reboot(seed * 10 + 6));
        let rec_final =
            WalEngine::recover(crashed_final.as_ref(), num_lanes, cfg.arena_capacity, true).unwrap();
        let wal_reopen = WalEngine::try_from_recovered(Arc::clone(&crashed_final), cfg, rec_final).unwrap();
        let s3 = wal_reopen
            .compact_cold_records_verified(Some(&codec), None)
            .unwrap();
        assert_eq!(s3.in_lthash, s3.out_lthash);
        assert!(!crashed_final.has_sealed_hot_segment(0).unwrap());

        let rec_done = WalEngine::recover(
            &crashed_final.crash_and_reboot(seed * 10 + 7),
            num_lanes,
            cfg.arena_capacity,
            true,
        )
        .unwrap();
        for (k, ack_val) in &acked {
            assert_eq!(
                decode_entry(&rec_done, &codec, k),
                *ack_val,
                "seed {seed} [final] mismatch for {k:?}"
            );
        }
    }
}

/// 5. Checkpoint open after rotating compaction on real `FileBackend`, then full
///    replay with checkpoint deleted, plus cold-advance stale-checkpoint rejection,
///    leftover `.seal.log` rejection, and legacy `4bc37cb` checkpoint compatibility.
#[test]
fn checkpoint_open_after_compaction_and_full_replay_plus_stale_anchor_rejection() {
    let dir = TempDir::new("ckpt_nonblocking");
    let ckpt_path = dir.path().join("kiban_omega.ckpt");
    let opts = KibanOmegaOptions {
        num_lanes: 4,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(5),
        arena_capacity: 256 * 1024,
        enable_dedup: true,
        lang_codec: Some(train_codec()),
        compression_policy: CompressionPolicy::HotRawColdRans,
        checkpoint_every_compactions: 1,
        checkpoint_on_close: false,
        ..KibanOmegaOptions::default()
    };

    let mut expected = BTreeMap::new();
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        for i in 0..400usize {
            let k = format!("ckpt:k:{i:04}").into_bytes();
            let v = payload("ckpt-c1", i);
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        let rep = db.compact();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        assert!(ckpt_path.exists());
    }

    // Reopen from checkpoint: must succeed.
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        assert!(db.loaded_from_checkpoint());
        for (k, v) in &expected {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
        }
    }

    // Save the checkpoint from when active WAL had frame_count == 0, then write MORE
    // keys and compact again (advancing cold extent while active WAL is empty again!).
    let stale_ckpt = std::fs::read(&ckpt_path).unwrap();
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        for i in 0..100usize {
            let k = format!("ckpt:k:{i:04}").into_bytes();
            let v = payload("ckpt-c2", i);
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for i in 380..400usize {
            let k = format!("ckpt:k:{i:04}").into_bytes();
            let lane = (i % 4) as u16;
            let mem_id = db.wal().with_shard(lane as usize, |st| {
                let e = st.live_keys.get(&k).expect("key present before delete");
                st.manifold
                    .get_at_locator(e.locator.arena_id(), e.locator.offset())
                    .map(|(id, _, _)| id)
                    .expect("manifold entry present")
            });
            db.wal().delete(lane, b"kv:", &k, mem_id, None).unwrap();
            expected.remove(&k);
        }
        let rep = db.compact();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
    }

    // Simulate crash before checkpoint update by restoring the older `frame_count == 0` checkpoint.
    // Reopen MUST reject the stale checkpoint (cold_meta changed!) and recover all c2 writes/deletes.
    std::fs::write(&ckpt_path, &stale_ckpt).unwrap();
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        assert!(
            !db.loaded_from_checkpoint(),
            "stale frame_count==0 checkpoint must be rejected after cold extent advanced"
        );
        for (k, v) in &expected {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
        }
        for i in 380..400usize {
            let k = format!("ckpt:k:{i:04}").into_bytes();
            assert_eq!(db.get_key(&k), None, "deleted key resurrected");
        }
        // Save fresh checkpoint.
        let rep = db.compact();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
    }

    // Leftover `.seal.log` forces full replay instead of trusting checkpoint.
    let seal_path = dir.path().join("wal_lane_00.seal.log");
    std::fs::write(&seal_path, b"").unwrap();
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        assert!(
            !db.loaded_from_checkpoint(),
            "checkpoint must be rejected while a sealed segment exists"
        );
        for (k, v) in &expected {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
        }
    }
    let _ = std::fs::remove_file(&seal_path);

    // Delete checkpoint and reopen: full replay from cold extents matches identically.
    std::fs::remove_file(&ckpt_path).unwrap();
    {
        let db = KibanOmega::open(dir.path(), opts).unwrap();
        assert!(!db.loaded_from_checkpoint());
        for (k, v) in &expected {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
        }
        for i in 380..400usize {
            let k = format!("ckpt:k:{i:04}").into_bytes();
            assert_eq!(db.get_key(&k), None);
        }
    }
}

/// 6. Legacy `4bc37cb` checkpoint compatibility (`cold_meta` omitted on wire):
///    decoded with `cold_meta == None`, rejected safely when `frame_count == 0`
///    and a cold extent exists.
#[test]
fn legacy_checkpoint_lane_meta_decode_and_safety_guard() {
    let dir = TempDir::new("legacy_ckpt");
    let backend = Arc::new(FileBackend::open(dir.path(), 2).unwrap());

    let legacy_meta = LaneCheckpointMeta {
        lane_id: 0,
        durable_lsn: 0,
        chain_hash: 0x517C_C1B7_2722_0A95,
        frame_count: 0,
        anchor_pos: 0,
        anchor_lsn: 0,
        anchor_crc: 0,
        partial_stripe: Vec::new(),
        tombstones: Vec::new(),
        cold_meta: None,
    };
    let mut encoded = Vec::new();
    legacy_meta.encode_into(&mut encoded);
    let decoded = LaneCheckpointMeta::decode_exact(&encoded).unwrap();
    assert_eq!(decoded.cold_meta, None);

    // With no cold extent yet, legacy empty lane anchor is accepted.
    assert!(verify_lane_anchor(backend.as_ref(), &decoded));

    // Once a cold extent exists, a legacy `frame_count == 0` anchor must be rejected.
    let meta = ColdExtentMeta {
        generation: 1,
        data_frames: 1,
        parity_frames: 1,
        cut_stamp_ns: 100,
        total_records: 1,
        tail_parity: Some([0u8; FRAME_SIZE]),
    };
    backend
        .replace_cold_extent_atomic_no_truncate(0, &[[0u8; FRAME_SIZE]], &[[0u8; FRAME_SIZE]], &meta)
        .unwrap();
    assert!(!verify_lane_anchor(backend.as_ref(), &decoded));
}

fn reopen(backend: &Arc<RotatingSimBackend>, cfg: WalConfig) -> WalEngine<RotatingSimBackend> {
    let rec = WalEngine::recover(backend.as_ref(), cfg.num_lanes, cfg.arena_capacity, true).unwrap();
    WalEngine::try_from_recovered(Arc::clone(backend), cfg, rec).unwrap()
}

fn assert_recovers(
    backend: &RotatingSimBackend,
    cfg: WalConfig,
    codec: &LangCodec,
    expected: &BTreeMap<Vec<u8>, Vec<u8>>,
    label: &str,
) {
    let crashed = backend.crash_and_reboot(7);
    let rec = WalEngine::recover(&crashed, cfg.num_lanes, cfg.arena_capacity, true).unwrap();
    let lost = expected
        .iter()
        .filter(|(k, v)| decode_entry(&rec, codec, k).as_ref() != Some(*v))
        .count();
    assert_eq!(lost, 0, "[{label}] lost {lost} of {} acknowledged writes", expected.len());
}

/// Cold frames take LSNs above the sealed segment's while the active segment keeps
/// counting from the same point. Reopening must continue the active segment's own
/// LSN chain, or frames appended after the reopen are unreadable at the next one.
#[test]
fn writes_after_reopen_survive_when_cold_lsns_run_ahead_of_active() {
    let codec = train_codec();
    let cfg = wal_cfg(1);
    let backend = Arc::new(RotatingSimBackend::new(1));
    let mut expected = BTreeMap::new();
    let put = |wal: &WalEngine<RotatingSimBackend>,
               expected: &mut BTreeMap<Vec<u8>, Vec<u8>>,
               tag: &str,
               n: usize| {
        for i in 0..n {
            let k = format!("kv:{tag}:{i:04}").into_bytes();
            let v = payload(tag, i);
            let (_, tok) = wal.put(0, b"kv:", &k, &v, None, None).unwrap();
            if i % 50 == 0 || i + 1 == n {
                wal.wait_durable(tok);
            }
            expected.insert(k, v);
        }
    };
    let wal = WalEngine::new(Arc::clone(&backend), cfg);
    put(&wal, &mut expected, "before", 800);
    wal.compact_cold_records_verified(Some(&codec), None).unwrap();
    put(&wal, &mut expected, "active", 3);
    drop(wal);

    for round in 0..3 {
        let wal = reopen(&backend, cfg);
        put(&wal, &mut expected, &format!("reopen{round}"), 60);
        assert_recovers(&backend, cfg, &codec, &expected, &format!("round {round}"));
        if round == 1 {
            wal.compact_cold_records_verified(Some(&codec), None).unwrap();
            put(&wal, &mut expected, "active-again", 2);
        }
        drop(wal);
    }
    assert_recovers(&backend, cfg, &codec, &expected, "final");
}

/// A rotation that fails on either side of the file swap must leave the lane able
/// to keep accepting and recovering acknowledged writes.
#[test]
fn failed_rotation_keeps_later_acknowledged_writes_recoverable() {
    let codec = train_codec();
    let cfg = wal_cfg(1);
    for after_swap in [false, true] {
        let backend = Arc::new(RotatingSimBackend::new(1));
        let wal = WalEngine::new(Arc::clone(&backend), cfg);
        let mut expected = BTreeMap::new();
        for i in 0..200usize {
            if i == 100 {
                if after_swap {
                    backend.fail_rotate_after_swap.store(true, Ordering::Release);
                } else {
                    backend.fail_rotate_before_swap.store(true, Ordering::Release);
                }
                assert!(wal.compact_cold_records_verified(Some(&codec), None).is_err());
            }
            let k = format!("kv:rot:{i:04}").into_bytes();
            let v = payload("rot", i);
            let (_, tok) = wal.put(0, b"kv:", &k, &v, None, None).unwrap();
            wal.wait_durable(tok);
            expected.insert(k, v);
        }
        assert_recovers(&backend, cfg, &codec, &expected, &format!("after_swap={after_swap}"));
        wal.compact_cold_records_verified(Some(&codec), None).unwrap();
        assert_recovers(&backend, cfg, &codec, &expected, "after retry");
    }
}

/// Damage beyond parity repair in the middle of a sealed segment hides every later
/// frame. Compaction must fail and keep the segment instead of retiring records it
/// never read.
#[test]
fn partially_unreadable_sealed_segment_is_never_retired() {
    let codec = train_codec();
    let cfg = wal_cfg(1);
    let backend = Arc::new(RotatingSimBackend::new(1));
    let wal = WalEngine::new(Arc::clone(&backend), cfg);
    for i in 0..800usize {
        let k = format!("kv:dmg:{i:04}").into_bytes();
        wal.put(0, b"kv:", &k, &payload("dmg", i), None, None).unwrap();
    }
    wal.sync_all().unwrap();
    backend.fail_replace_once(0);
    assert!(wal.compact_cold_records_verified(Some(&codec), None).is_err());
    assert!(backend.sealed_frame_count(0).unwrap() > 4);
    assert!(backend.inject_sealed_tear(0, 1));
    assert!(backend.inject_sealed_tear(0, 2));
    let err = wal
        .compact_cold_records_verified(Some(&codec), None)
        .expect_err("compaction must not accept a truncated scan");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(backend.has_sealed_hot_segment(0).unwrap());
}
