//! Standalone WAL reservation prototype:
//! - Grouped prefix-scan reservations (flat-combining wave leader)
//! - Independent per-write reservations (baseline comparison)
//! - Separate contiguous publication frontier (reserved >= published)
//! - Delayed writer, abandoned writer (Drop/abort/panic), and forced watchdog
//!   abandonment safety (zombie writer rejection)
//! - Correctness checks against a serial reference model
//! - Smoke benchmark comparing grouped prefix-scan vs independent reservations
//!
//! NOTE: In-memory prototype only. `published` is RAM visibility, NOT durability.
//! See `docs/wal-reservations.md` for the explicit gap to a real durable WAL.

use std::alloc::Layout;
use std::hint::black_box;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const FRAME_MAGIC: u32 = 0x5257_414C; // "RWAL"
const KIND_DATA: u8 = 1;
const KIND_PAD: u8 = 2;

/// Fixed 24-byte frame header written at the start of every reserved slice:
/// `[magic: u32][kind: u8][reserved: 3B][seq: u64][payload_len: u32][crc32: u32]`
const HEADER_LEN: usize = 24;

const STATE_EMPTY: u8 = 0;
const STATE_RESERVED: u8 = 1;
const STATE_PUBLISHED: u8 = 2;
const STATE_ABANDONED: u8 = 3;

const REQ_PENDING: u8 = 0;
const REQ_GRANTED: u8 = 1;
const REQ_FULL: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveMode {
    GroupedPrefixScan,
    Independent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveError {
    /// Not enough contiguous bytes or slot descriptors left in this fixed arena.
    LogFull,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishError {
    /// Slot was already abandoned (for example, by a watchdog) before publication.
    Abandoned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbandonError {
    OutOfRange,
    AlreadyPublished,
    AlreadyAbandoned,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Frontier {
    pub seq: u64,
    pub offset: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StatsSnapshot {
    pub reserved: Frontier,
    pub published: Frontier,
    pub granted_ops: u64,
    pub global_advances: u64,
    pub groups: u64,
    pub max_batch_size: u64,
    pub published_records: u64,
    pub abandoned_records: u64,
    pub forced_abandoned_records: u64,
    pub abandoned_bytes: u64,
    pub rejected_full: u64,
    pub active_handles: usize,
    pub max_frontier_lag_seqs: u64,
}

/// Decoded committed record returned by contiguous prefix scanning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadRecord {
    pub seq: u64,
    pub offset: u64,
    pub frame_len: usize,
    pub writer_id: u32,
    pub payload: Vec<u8>,
}

/// Summary of scanning a contiguous prefix from `start_seq..end_seq`.
#[derive(Clone, Debug, Default)]
pub struct ScanResult {
    pub records: Vec<ReadRecord>,
    pub skipped_abandoned: u64,
    pub skipped_bytes: u64,
    pub end_frontier: Frontier,
}

/// Deterministic IEEE CRC32 (table-free bitwise is too slow; precompute small 256-entry table).
fn crc32(header_prefix: &[u8], payload: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for i in 0..256u32 {
            let mut c = i;
            for _ in 0..8 {
                c = if (c & 1) != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            t[i as usize] = c;
        }
        t
    });
    let mut crc = !0u32;
    for &b in header_prefix.iter().chain(payload.iter()) {
        crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[inline]
fn encode_header(kind: u8, seq: u64, payload: &[u8]) -> [u8; HEADER_LEN] {
    let mut hdr = [0u8; HEADER_LEN];
    hdr[0..4].copy_from_slice(&FRAME_MAGIC.to_le_bytes());
    hdr[4] = kind;
    // hdr[5..8] reserved zeros
    hdr[8..16].copy_from_slice(&seq.to_le_bytes());
    hdr[16..20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    let c = crc32(&hdr[0..20], payload);
    hdr[20..24].copy_from_slice(&c.to_le_bytes());
    hdr
}

#[inline]
fn frame_len_for_payload(payload_len: usize) -> usize {
    HEADER_LEN
        .checked_add(payload_len)
        .expect("payload length overflow")
}

/// Fixed-capacity byte arena accessed only at strictly disjoint ranges guaranteed
/// by the monotonic reservation allocator.
///
/// Safety invariant:
/// - `ptr` points to a heap allocation of `cap` initialized bytes that never moves
///   or reallocates for the lifetime of `LogBuffer`.
/// - Writers only write within their uniquely granted `[offset, offset + frame_len)`.
/// - Readers only copy from `[offset, offset + frame_len)` for slots whose `state`
///   has been observed as `STATE_PUBLISHED` with `Acquire` ordering.
/// - Readers NEVER read payload bytes of `STATE_ABANDONED` slots, so a zombie writer
///   finishing a late copy after forced abandonment cannot cause a data race with readers.
struct LogBuffer {
    ptr: NonNull<u8>,
    cap: usize,
}

unsafe impl Send for LogBuffer {}
unsafe impl Sync for LogBuffer {}

impl LogBuffer {
    fn new(cap: usize) -> Self {
        let cap = cap.max(1);
        let layout = Layout::from_size_align(cap, 64).expect("valid buffer layout");
        // SAFETY: `cap >= 1` and alignment is a power of two. Zero-initialized so no
        // uninitialized memory can ever exist even for skipped/abandoned regions.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).expect("buffer allocation failed");
        Self { ptr, cap }
    }

    #[inline]
    unsafe fn write_at(&self, offset: usize, src: &[u8]) {
        debug_assert!(offset + src.len() <= self.cap);
        // SAFETY: caller guarantees disjoint range within `self.cap`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(offset), src.len());
        }
    }

    #[inline]
    unsafe fn read_into(&self, offset: usize, dst: &mut [u8]) {
        debug_assert!(offset + dst.len() <= self.cap);
        // SAFETY: caller guarantees happens-before from writer (`STATE_PUBLISHED` Acquire)
        // and no concurrent writes to this finalized range.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr().add(offset), dst.as_mut_ptr(), dst.len());
        }
    }
}

impl Drop for LogBuffer {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.cap, 64).expect("valid buffer layout");
        // SAFETY: matches allocation in `LogBuffer::new`.
        unsafe {
            std::alloc::dealloc(self.ptr.as_ptr(), layout);
        }
    }
}

/// Cache-line-aligned per-slot descriptor avoiding false sharing between writers.
#[repr(C, align(64))]
struct SlotMeta {
    state: AtomicU8,
    handle_alive: AtomicBool,
    writer_id: AtomicU32,
    payload_len: AtomicU32,
    offset: AtomicU64,
    frame_len: AtomicU32,
}

impl SlotMeta {
    fn empty() -> Self {
        Self {
            state: AtomicU8::new(STATE_EMPTY),
            handle_alive: AtomicBool::new(false),
            writer_id: AtomicU32::new(0),
            payload_len: AtomicU32::new(0),
            offset: AtomicU64::new(0),
            frame_len: AtomicU32::new(0),
        }
    }
}

/// Reusable per-thread request node for grouped prefix-scan reservations.
///
/// Safety / ABA freedom:
/// - Stored inside `Arc<GroupReq>` so no raw pointers or ABA hazards exist.
/// - Reused by a thread only after observing `done != REQ_PENDING` with `Acquire`,
///   at which point the leader has already dropped its clone and will never access it again.
#[repr(C, align(64))]
pub struct GroupReq {
    writer_id: u32,
    frame_len: AtomicUsize,
    payload_len: AtomicUsize,
    done: AtomicU8,
    seq: AtomicU64,
    offset: AtomicU64,
}

pub struct GroupWaiter {
    req: Arc<GroupReq>,
    scratch_offsets: Vec<u64>,
    scratch_batch: Vec<Arc<GroupReq>>,
}

impl GroupWaiter {
    pub fn new(writer_id: u32) -> Self {
        Self {
            req: Arc::new(GroupReq {
                writer_id,
                frame_len: AtomicUsize::new(0),
                payload_len: AtomicUsize::new(0),
                done: AtomicU8::new(REQ_PENDING),
                seq: AtomicU64::new(0),
                offset: AtomicU64::new(0),
            }),
            scratch_offsets: Vec::with_capacity(64),
            scratch_batch: Vec::with_capacity(64),
        }
    }
}

struct Collector {
    leader_active: bool,
    queue: Vec<Arc<GroupReq>>,
}

#[derive(Clone, Copy)]
struct AllocHead {
    seq: u64,
    offset: u64,
}

/// Tear-free snapshot of a `(seq, offset)` frontier using an even/odd seqlock.
/// Only one writer at a time calls `store()`.
#[repr(C, align(64))]
struct SeqlockFrontier {
    version: AtomicU64,
    seq: AtomicU64,
    offset: AtomicU64,
    advancing: AtomicBool,
}

impl SeqlockFrontier {
    fn new() -> Self {
        Self {
            version: AtomicU64::new(0),
            seq: AtomicU64::new(0),
            offset: AtomicU64::new(0),
            advancing: AtomicBool::new(false),
        }
    }

    #[inline]
    fn load(&self) -> Frontier {
        loop {
            let v1 = self.version.load(Ordering::Acquire);
            if (v1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let seq = self.seq.load(Ordering::Relaxed);
            let offset = self.offset.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let v2 = self.version.load(Ordering::Relaxed);
            if v1 == v2 {
                return Frontier { seq, offset };
            }
        }
    }

    #[inline]
    fn store(&self, seq: u64, offset: u64) {
        let v = self.version.load(Ordering::Relaxed);
        self.version.store(v.wrapping_add(1), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        self.seq.store(seq, Ordering::Relaxed);
        self.offset.store(offset, Ordering::Relaxed);
        self.version.store(v.wrapping_add(2), Ordering::Release);
    }
}

#[repr(C, align(64))]
struct Counters {
    granted_ops: AtomicU64,
    global_advances: AtomicU64,
    groups: AtomicU64,
    max_batch_size: AtomicU64,
    published_records: AtomicU64,
    abandoned_records: AtomicU64,
    forced_abandoned_records: AtomicU64,
    abandoned_bytes: AtomicU64,
    rejected_full: AtomicU64,
    active_handles: AtomicUsize,
    max_frontier_lag_seqs: AtomicU64,
}

impl Counters {
    fn new() -> Self {
        Self {
            granted_ops: AtomicU64::new(0),
            global_advances: AtomicU64::new(0),
            groups: AtomicU64::new(0),
            max_batch_size: AtomicU64::new(0),
            published_records: AtomicU64::new(0),
            abandoned_records: AtomicU64::new(0),
            forced_abandoned_records: AtomicU64::new(0),
            abandoned_bytes: AtomicU64::new(0),
            rejected_full: AtomicU64::new(0),
            active_handles: AtomicUsize::new(0),
            max_frontier_lag_seqs: AtomicU64::new(0),
        }
    }

    #[inline]
    fn record_max(target: &AtomicU64, value: u64) {
        target.fetch_max(value, Ordering::Relaxed);
    }
}

pub struct ReservationLog {
    mode: ReserveMode,
    buf: LogBuffer,
    slots: Box<[SlotMeta]>,
    max_slots: u64,

    // Reservation high-water mark (may contain holes / delayed / abandoned slots).
    reserved_seq: AtomicU64,
    reserved_frontier_snap: SeqlockFrontier,

    // Mode-specific reservation coordinators.
    collector: Mutex<Collector>,
    independent_alloc: Mutex<AllocHead>,

    // Separate contiguous publication frontier (all slots < published.seq are resolved).
    published: SeqlockFrontier,

    counters: Counters,
}

impl ReservationLog {
    pub fn new(mode: ReserveMode, capacity_bytes: usize, max_slots: usize) -> Self {
        assert!(max_slots >= 1, "max_slots must be >= 1");
        let slots: Vec<SlotMeta> = (0..max_slots).map(|_| SlotMeta::empty()).collect();
        Self {
            mode,
            buf: LogBuffer::new(capacity_bytes),
            slots: slots.into_boxed_slice(),
            max_slots: max_slots as u64,
            reserved_seq: AtomicU64::new(0),
            reserved_frontier_snap: SeqlockFrontier::new(),
            collector: Mutex::new(Collector {
                leader_active: false,
                queue: Vec::with_capacity(64),
            }),
            independent_alloc: Mutex::new(AllocHead { seq: 0, offset: 0 }),
            published: SeqlockFrontier::new(),
            counters: Counters::new(),
        }
    }

    #[inline]
    pub fn mode(&self) -> ReserveMode {
        self.mode
    }

    #[inline]
    pub fn reserved_frontier(&self) -> Frontier {
        self.reserved_frontier_snap.load()
    }

    #[inline]
    pub fn published_frontier(&self) -> Frontier {
        self.published.load()
    }

    pub fn stats(&self) -> StatsSnapshot {
        StatsSnapshot {
            reserved: self.reserved_frontier(),
            published: self.published_frontier(),
            granted_ops: self.counters.granted_ops.load(Ordering::Relaxed),
            global_advances: self.counters.global_advances.load(Ordering::Relaxed),
            groups: self.counters.groups.load(Ordering::Relaxed),
            max_batch_size: self.counters.max_batch_size.load(Ordering::Relaxed),
            published_records: self.counters.published_records.load(Ordering::Relaxed),
            abandoned_records: self.counters.abandoned_records.load(Ordering::Relaxed),
            forced_abandoned_records: self
                .counters
                .forced_abandoned_records
                .load(Ordering::Relaxed),
            abandoned_bytes: self.counters.abandoned_bytes.load(Ordering::Relaxed),
            rejected_full: self.counters.rejected_full.load(Ordering::Relaxed),
            active_handles: self.counters.active_handles.load(Ordering::Acquire),
            max_frontier_lag_seqs: self.counters.max_frontier_lag_seqs.load(Ordering::Relaxed),
        }
    }

    #[inline]
    pub fn is_slot_reclaimable(&self, seq: u64) -> bool {
        if seq >= self.published_frontier().seq {
            return false;
        }
        !self.slots[seq as usize]
            .handle_alive
            .load(Ordering::Acquire)
    }

    /// Reserve a single record using this log's configured mode.
    pub fn reserve(
        &self,
        waiter: &mut GroupWaiter,
        payload_len: usize,
    ) -> Result<Reservation<'_>, ReserveError> {
        match self.mode {
            ReserveMode::GroupedPrefixScan => self.reserve_grouped(waiter, payload_len),
            ReserveMode::Independent => self.reserve_independent(waiter.req.writer_id, payload_len),
        }
    }

    /// Independent baseline: each writer acquires the allocation head for itself
    /// and advances `(reserved_seq, reserved_offset)` once per write.
    pub fn reserve_independent(
        &self,
        writer_id: u32,
        payload_len: usize,
    ) -> Result<Reservation<'_>, ReserveError> {
        let frame_len = frame_len_for_payload(payload_len);
        let (seq, offset) = {
            let mut head = self.independent_alloc.lock().unwrap();
            if head.seq >= self.max_slots
                || head.offset.saturating_add(frame_len as u64) > self.buf.cap as u64
            {
                self.counters.rejected_full.fetch_add(1, Ordering::Relaxed);
                return Err(ReserveError::LogFull);
            }
            let seq = head.seq;
            let offset = head.offset;
            self.init_slot(seq, offset, frame_len, payload_len, writer_id);
            head.seq = seq + 1;
            head.offset = offset + frame_len as u64;
            self.reserved_frontier_snap.store(head.seq, head.offset);
            self.reserved_seq.store(head.seq, Ordering::Release);
            self.counters.granted_ops.fetch_add(1, Ordering::Relaxed);
            self.counters
                .global_advances
                .fetch_add(1, Ordering::Relaxed);
            self.counters.groups.fetch_add(1, Ordering::Relaxed);
            Counters::record_max(&self.counters.max_batch_size, 1);
            self.counters.active_handles.fetch_add(1, Ordering::Release);
            (seq, offset)
        };
        Ok(Reservation {
            log: self,
            seq,
            offset,
            frame_len,
            payload_len,
            writer_id,
            resolved: false,
            alive_released: false,
        })
    }

    /// Grouped prefix-scan reservation: arriving writers enqueue requests into a
    /// wave collector. The leader drains the wave, runs an exclusive prefix scan
    /// over frame lengths, and performs ONE global `(reserved_seq, reserved_offset)`
    /// advance for the entire accepted prefix.
    pub fn reserve_grouped(
        &self,
        waiter: &mut GroupWaiter,
        payload_len: usize,
    ) -> Result<Reservation<'_>, ReserveError> {
        let frame_len = frame_len_for_payload(payload_len);
        let req = &waiter.req;
        req.frame_len.store(frame_len, Ordering::Relaxed);
        req.payload_len.store(payload_len, Ordering::Relaxed);
        req.done.store(REQ_PENDING, Ordering::Relaxed);

        let became_leader = {
            let mut col = self.collector.lock().unwrap();
            col.queue.push(Arc::clone(req));
            if col.leader_active {
                false
            } else {
                col.leader_active = true;
                waiter.scratch_batch.clear();
                std::mem::swap(&mut waiter.scratch_batch, &mut col.queue);
                true
            }
        };

        if became_leader {
            loop {
                self.process_group_batch(&waiter.scratch_batch, &mut waiter.scratch_offsets);
                waiter.scratch_batch.clear();
                let mut col = self.collector.lock().unwrap();
                if col.queue.is_empty() {
                    col.leader_active = false;
                    // Return the capacity so future waves stay allocation-free.
                    if col.queue.capacity() < waiter.scratch_batch.capacity() {
                        std::mem::swap(&mut waiter.scratch_batch, &mut col.queue);
                    }
                    break;
                }
                std::mem::swap(&mut waiter.scratch_batch, &mut col.queue);
            }
        } else {
            let mut spins = 0u32;
            while req.done.load(Ordering::Acquire) == REQ_PENDING {
                if spins < 64 {
                    std::hint::spin_loop();
                } else {
                    thread::yield_now();
                }
                spins = spins.saturating_add(1);
            }
        }

        match req.done.load(Ordering::Acquire) {
            REQ_GRANTED => Ok(Reservation {
                log: self,
                seq: req.seq.load(Ordering::Relaxed),
                offset: req.offset.load(Ordering::Relaxed),
                frame_len,
                payload_len,
                writer_id: req.writer_id,
                resolved: false,
                alive_released: false,
            }),
            REQ_FULL => Err(ReserveError::LogFull),
            other => unreachable!("unexpected group request state: {other}"),
        }
    }

    /// Explicit synchronous batch reservation using an exclusive prefix scan.
    /// Accepts the longest prefix that fits in both byte capacity and slot capacity.
    pub fn reserve_batch(
        &self,
        writer_id: u32,
        payload_lens: &[usize],
    ) -> Vec<Result<Reservation<'_>, ReserveError>> {
        assert!(
            matches!(self.mode, ReserveMode::GroupedPrefixScan),
            "reserve_batch requires GroupedPrefixScan mode"
        );
        if payload_lens.is_empty() {
            return Vec::new();
        }
        let reqs: Vec<Arc<GroupReq>> = payload_lens
            .iter()
            .map(|&plen| {
                Arc::new(GroupReq {
                    writer_id,
                    frame_len: AtomicUsize::new(frame_len_for_payload(plen)),
                    payload_len: AtomicUsize::new(plen),
                    done: AtomicU8::new(REQ_PENDING),
                    seq: AtomicU64::new(0),
                    offset: AtomicU64::new(0),
                })
            })
            .collect();

        let pending_batch = {
            let mut col = self.collector.lock().unwrap();
            for r in &reqs {
                col.queue.push(Arc::clone(r));
            }
            if col.leader_active {
                None
            } else {
                col.leader_active = true;
                Some(std::mem::take(&mut col.queue))
            }
        };

        if let Some(mut batch) = pending_batch {
            let mut prefix_offsets: Vec<u64> = Vec::with_capacity(batch.len());
            loop {
                self.process_group_batch(&batch, &mut prefix_offsets);
                batch.clear();
                let mut col = self.collector.lock().unwrap();
                if col.queue.is_empty() {
                    col.leader_active = false;
                    break;
                }
                std::mem::swap(&mut batch, &mut col.queue);
            }
        } else {
            for r in &reqs {
                let mut spins = 0u32;
                while r.done.load(Ordering::Acquire) == REQ_PENDING {
                    if spins < 64 {
                        std::hint::spin_loop();
                    } else {
                        thread::yield_now();
                    }
                    spins = spins.saturating_add(1);
                }
            }
        }

        reqs.into_iter()
            .map(|r| match r.done.load(Ordering::Acquire) {
                REQ_GRANTED => Ok(Reservation {
                    log: self,
                    seq: r.seq.load(Ordering::Relaxed),
                    offset: r.offset.load(Ordering::Relaxed),
                    frame_len: r.frame_len.load(Ordering::Relaxed),
                    payload_len: r.payload_len.load(Ordering::Relaxed),
                    writer_id: r.writer_id,
                    resolved: false,
                    alive_released: false,
                }),
                REQ_FULL => Err(ReserveError::LogFull),
                other => unreachable!("unexpected group request state: {other}"),
            })
            .collect()
    }

    /// Executed strictly by the single active group leader (no second alloc lock needed).
    fn process_group_batch(&self, batch: &[Arc<GroupReq>], prefix_offsets: &mut Vec<u64>) {
        let base = self.reserved_frontier_snap.load();
        let base_seq = base.seq;
        let base_off = base.offset;
        let rem_slots = self.max_slots.saturating_sub(base_seq) as usize;
        let rem_bytes = (self.buf.cap as u64).saturating_sub(base_off);

        // Exclusive prefix scan over frame lengths in the wave.
        prefix_offsets.clear();
        let mut running = 0u64;
        let mut accepted = 0usize;
        for (i, r) in batch.iter().enumerate() {
            let flen = r.frame_len.load(Ordering::Relaxed) as u64;
            if i < rem_slots && running.checked_add(flen).is_some_and(|next| next <= rem_bytes) {
                prefix_offsets.push(running);
                running += flen;
                accepted += 1;
            } else {
                break;
            }
        }

        if accepted > 0 {
            for (i, r) in batch[..accepted].iter().enumerate() {
                let seq = base_seq + i as u64;
                let off = base_off + prefix_offsets[i];
                let flen = r.frame_len.load(Ordering::Relaxed);
                let plen = r.payload_len.load(Ordering::Relaxed);
                self.init_slot(seq, off, flen, plen, r.writer_id);
                r.seq.store(seq, Ordering::Relaxed);
                r.offset.store(off, Ordering::Relaxed);
            }

            // ONE global reservation advance for the entire accepted prefix.
            self.counters
                .active_handles
                .fetch_add(accepted, Ordering::Release);
            self.reserved_frontier_snap
                .store(base_seq + accepted as u64, base_off + running);
            self.reserved_seq
                .store(base_seq + accepted as u64, Ordering::Release);

            self.counters
                .granted_ops
                .fetch_add(accepted as u64, Ordering::Relaxed);
            self.counters
                .global_advances
                .fetch_add(1, Ordering::Relaxed);
            self.counters.groups.fetch_add(1, Ordering::Relaxed);
            Counters::record_max(&self.counters.max_batch_size, accepted as u64);

            for r in &batch[..accepted] {
                r.done.store(REQ_GRANTED, Ordering::Release);
            }
        }

        let rejected = batch.len() - accepted;
        if rejected > 0 {
            self.counters
                .rejected_full
                .fetch_add(rejected as u64, Ordering::Relaxed);
            for r in &batch[accepted..] {
                r.done.store(REQ_FULL, Ordering::Release);
            }
        }
    }

    #[inline]
    fn init_slot(&self, seq: u64, offset: u64, frame_len: usize, payload_len: usize, writer_id: u32) {
        let slot = &self.slots[seq as usize];
        slot.offset.store(offset, Ordering::Relaxed);
        slot.frame_len.store(frame_len as u32, Ordering::Relaxed);
        slot.payload_len.store(payload_len as u32, Ordering::Relaxed);
        slot.writer_id.store(writer_id, Ordering::Relaxed);
        slot.handle_alive.store(true, Ordering::Relaxed);
        slot.state.store(STATE_RESERVED, Ordering::Release);
    }

    /// Force-abandon a stalled/timed-out reservation from an external watchdog.
    ///
    /// Crucial safety property:
    /// - Uses CAS(`STATE_RESERVED -> STATE_ABANDONED`) so it cannot overwrite an
    ///   already-published record.
    /// - Does NOT touch `self.buf` (because a live zombie writer may still be copying
    ///   into its exclusive slice). Readers never read payload bytes of `STATE_ABANDONED`
    ///   slots, and `handle_alive` remains `true` until the zombie drops its handle.
    pub fn force_abandon(&self, seq: u64) -> Result<(), AbandonError> {
        if seq >= self.reserved_seq.load(Ordering::Acquire) {
            return Err(AbandonError::OutOfRange);
        }
        let slot = &self.slots[seq as usize];
        match slot.state.compare_exchange(
            STATE_RESERVED,
            STATE_ABANDONED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                let flen = slot.frame_len.load(Ordering::Relaxed) as u64;
                self.counters
                    .abandoned_records
                    .fetch_add(1, Ordering::Relaxed);
                self.counters
                    .forced_abandoned_records
                    .fetch_add(1, Ordering::Relaxed);
                self.counters
                    .abandoned_bytes
                    .fetch_add(flen, Ordering::Relaxed);
                self.try_advance_frontier();
                Ok(())
            }
            Err(STATE_PUBLISHED) => Err(AbandonError::AlreadyPublished),
            Err(STATE_ABANDONED) => Err(AbandonError::AlreadyAbandoned),
            Err(other) => unreachable!("unexpected slot state {other} for seq {seq}"),
        }
    }

    /// Advance the contiguous publication frontier over all contiguous resolved
    /// (`Published` or `Abandoned`) slots. Stops at the first `Reserved` hole.
    pub fn try_advance_frontier(&self) -> Frontier {
        loop {
            if self
                .published
                .advancing
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                return self.published.load();
            }

            let mut cur_seq = self.published.seq.load(Ordering::Relaxed);
            let mut cur_off = self.published.offset.load(Ordering::Relaxed);
            let limit = self.reserved_seq.load(Ordering::Acquire);

            let lag = limit.saturating_sub(cur_seq);
            Counters::record_max(&self.counters.max_frontier_lag_seqs, lag);

            while cur_seq < limit {
                let slot = &self.slots[cur_seq as usize];
                let st = slot.state.load(Ordering::Acquire);
                if st == STATE_PUBLISHED || st == STATE_ABANDONED {
                    cur_off += slot.frame_len.load(Ordering::Relaxed) as u64;
                    cur_seq += 1;
                } else {
                    break;
                }
            }

            self.published.store(cur_seq, cur_off);
            self.published.advancing.store(false, Ordering::Release);

            // Re-check after releasing `advancing` to avoid lost-wakeup stalls.
            let new_limit = self.reserved_seq.load(Ordering::Acquire);
            if cur_seq >= new_limit {
                return Frontier {
                    seq: cur_seq,
                    offset: cur_off,
                };
            }
            let next_st = self.slots[cur_seq as usize].state.load(Ordering::Acquire);
            if next_st != STATE_PUBLISHED && next_st != STATE_ABANDONED {
                return Frontier {
                    seq: cur_seq,
                    offset: cur_off,
                };
            }
        }
    }

    /// Read and validate all contiguous committed records in `start_seq..published.seq`.
    /// Abandoned slots are skipped without touching their payload bytes in `LogBuffer`.
    pub fn scan_contiguous(&self, start_seq: u64) -> ScanResult {
        let end = self.published_frontier();
        let mut records = Vec::new();
        let mut skipped_abandoned = 0u64;
        let mut skipped_bytes = 0u64;
        let mut expected_off = if start_seq == 0 {
            0
        } else {
            let prev = &self.slots[(start_seq - 1) as usize];
            prev.offset.load(Ordering::Acquire) + prev.frame_len.load(Ordering::Relaxed) as u64
        };

        for seq in start_seq..end.seq {
            let slot = &self.slots[seq as usize];
            let st = slot.state.load(Ordering::Acquire);
            let off = slot.offset.load(Ordering::Relaxed);
            let flen = slot.frame_len.load(Ordering::Relaxed) as usize;
            let plen = slot.payload_len.load(Ordering::Relaxed) as usize;
            let writer_id = slot.writer_id.load(Ordering::Relaxed);

            assert_eq!(
                off, expected_off,
                "offset gap/overlap at seq {seq}: expected {expected_off}, got {off}"
            );
            assert_eq!(flen, HEADER_LEN + plen, "frame len mismatch at seq {seq}");

            match st {
                STATE_PUBLISHED => {
                    let mut raw = vec![0u8; flen];
                    // SAFETY: `st == STATE_PUBLISHED` (Acquire) happens-after writer's copy.
                    unsafe { self.buf.read_into(off as usize, &mut raw) };

                    let magic = u32::from_le_bytes(raw[0..4].try_into().unwrap());
                    let kind = raw[4];
                    let rec_seq = u64::from_le_bytes(raw[8..16].try_into().unwrap());
                    let rec_plen = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
                    let rec_crc = u32::from_le_bytes(raw[20..24].try_into().unwrap());
                    let payload = raw[HEADER_LEN..].to_vec();
                    let computed = crc32(&raw[0..20], &payload);

                    assert_eq!(magic, FRAME_MAGIC, "bad magic at seq {seq}");
                    assert_eq!(kind, KIND_DATA, "expected DATA frame at seq {seq}");
                    assert_eq!(rec_seq, seq, "seq mismatch inside frame at seq {seq}");
                    assert_eq!(rec_plen, plen, "payload len mismatch at seq {seq}");
                    assert_eq!(rec_crc, computed, "CRC mismatch at seq {seq}");

                    records.push(ReadRecord {
                        seq,
                        offset: off,
                        frame_len: flen,
                        writer_id,
                        payload,
                    });
                }
                STATE_ABANDONED => {
                    // Never read payload bytes of abandoned slots.
                    skipped_abandoned += 1;
                    skipped_bytes += flen as u64;
                }
                other => panic!(
                    "unpublished state {other} exposed behind contiguous frontier {} at seq {seq}",
                    end.seq
                ),
            }

            expected_off += flen as u64;
        }

        assert_eq!(
            expected_off, end.offset,
            "published frontier offset mismatch: expected {expected_off}, got {}",
            end.offset
        );

        ScanResult {
            records,
            skipped_abandoned,
            skipped_bytes,
            end_frontier: end,
        }
    }
}

/// Exclusive write token for one reserved byte range `[offset, offset + frame_len)`.
/// Dropping without publishing automatically abandons the slot so the contiguous
/// publication frontier never stalls permanently.
pub struct Reservation<'a> {
    log: &'a ReservationLog,
    seq: u64,
    offset: u64,
    frame_len: usize,
    payload_len: usize,
    writer_id: u32,
    resolved: bool,
    alive_released: bool,
}

impl<'a> Reservation<'a> {
    #[inline]
    pub fn seq(&self) -> u64 {
        self.seq
    }

    #[inline]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    #[inline]
    pub fn frame_len(&self) -> usize {
        self.frame_len
    }

    #[inline]
    pub fn payload_len(&self) -> usize {
        self.payload_len
    }

    #[inline]
    pub fn writer_id(&self) -> u32 {
        self.writer_id
    }

    /// Copy raw payload bytes into this reservation's exclusive slice (without publishing).
    /// Useful for modeling stalled/partial writes before panic, drop, or forced abandonment.
    pub fn write_partial_payload(&mut self, bytes: &[u8]) {
        assert!(bytes.len() <= self.payload_len, "partial write exceeds reservation");
        // SAFETY: exclusive ownership of `[offset, offset + frame_len)` until resolved/dropped;
        // readers never read payload bytes before `STATE_PUBLISHED`.
        unsafe {
            self.log
                .buf
                .write_at(self.offset as usize + HEADER_LEN, bytes);
        }
    }

    /// Encode header + CRC and copy the full payload into the exclusive slice,
    /// without yet flipping the slot state to `Published`.
    pub fn stage_payload(&mut self, payload: &[u8]) {
        assert_eq!(payload.len(), self.payload_len, "payload len mismatch");
        let hdr = encode_header(KIND_DATA, self.seq, payload);
        // SAFETY: exclusive ownership of `[offset, offset + frame_len)`.
        unsafe {
            self.log.buf.write_at(self.offset as usize, &hdr);
            if !payload.is_empty() {
                self.log
                    .buf
                    .write_at(self.offset as usize + HEADER_LEN, payload);
            }
        }
    }

    /// Stage payload and publish in one step. Consumes the token so double-publish
    /// is impossible at compile time.
    pub fn publish(mut self, payload: &[u8]) -> Result<Frontier, PublishError> {
        self.stage_payload(payload);
        self.commit_staged()
    }

    /// Flip an already-staged reservation from `Reserved -> Published` via CAS.
    /// Fails safely with `PublishError::Abandoned` if a watchdog already abandoned it.
    pub fn commit_staged(mut self) -> Result<Frontier, PublishError> {
        self.resolved = true;
        let slot = &self.log.slots[self.seq as usize];
        let res = slot.state.compare_exchange(
            STATE_RESERVED,
            STATE_PUBLISHED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        self.release_handle_alive();
        match res {
            Ok(_) => {
                self.log
                    .counters
                    .published_records
                    .fetch_add(1, Ordering::Relaxed);
                Ok(self.log.try_advance_frontier())
            }
            Err(STATE_ABANDONED) => Err(PublishError::Abandoned),
            Err(other) => unreachable!("unexpected slot state {other} on publish"),
        }
    }

    /// Explicitly abandon this reservation, writing a skip/pad header if still owned.
    pub fn abort(mut self) -> Frontier {
        let (frontier, _) = self.abort_in_place();
        frontier
    }

    /// Explicitly abandon this reservation and report whether this call won the
    /// `Reserved -> Abandoned` transition (`false` if a watchdog abandoned it first).
    pub fn try_abort(mut self) -> (Frontier, bool) {
        self.abort_in_place()
    }

    fn abort_in_place(&mut self) -> (Frontier, bool) {
        self.resolved = true;
        // Write a pad marker header for diagnostic/offline clarity while we own the slice.
        // Readers still never rely on abandoned payload bytes in memory.
        let hdr = encode_header(KIND_PAD, self.seq, &[]);
        // SAFETY: writer still owns `[offset, offset + frame_len)` and readers never inspect
        // `STATE_ABANDONED` slices.
        unsafe {
            self.log.buf.write_at(self.offset as usize, &hdr);
        }
        let slot = &self.log.slots[self.seq as usize];
        let won = slot
            .state
            .compare_exchange(
                STATE_RESERVED,
                STATE_ABANDONED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok();
        self.release_handle_alive();
        if won {
            self.log
                .counters
                .abandoned_records
                .fetch_add(1, Ordering::Relaxed);
            self.log
                .counters
                .abandoned_bytes
                .fetch_add(self.frame_len as u64, Ordering::Relaxed);
        }
        (self.log.try_advance_frontier(), won)
    }

    fn release_handle_alive(&mut self) {
        if !self.alive_released {
            self.alive_released = true;
            self.log.slots[self.seq as usize]
                .handle_alive
                .store(false, Ordering::Release);
            self.log
                .counters
                .active_handles
                .fetch_sub(1, Ordering::Release);
        }
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if !self.resolved {
            self.abort_in_place();
        } else {
            self.release_handle_alive();
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & payload helpers
// ---------------------------------------------------------------------------

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn make_payload(writer_id: u32, seq: u64, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut s = (writer_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ seq.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ 0xD6E8_FEB8_6659_FD93;
    for i in 0..len {
        let v = (xorshift64(&mut s) ^ (i as u64)) as u8;
        out.push(v);
    }
    out
}

// ---------------------------------------------------------------------------
// Correctness checks vs serial reference
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct RefRecord {
    seq: u64,
    offset: u64,
    frame_len: usize,
    writer_id: u32,
    payload: Vec<u8>,
}

fn check_prefix_scan_serial_ref() {
    let log = ReservationLog::new(ReserveMode::GroupedPrefixScan, 64 * 1024, 64);
    let lens = [0usize, 1, 7, 16, 63, 257, 1024];
    let mut res = log.reserve_batch(7, &lens);

    let mut expected_off = 0u64;
    let mut serial = Vec::new();
    for (i, item) in res.drain(..).enumerate() {
        let r = item.expect("batch reservation should fit");
        let flen = HEADER_LEN + lens[i];
        assert_eq!(r.seq(), i as u64);
        assert_eq!(r.offset(), expected_off);
        assert_eq!(r.frame_len(), flen);
        let payload = make_payload(7, r.seq(), lens[i]);
        serial.push(RefRecord {
            seq: r.seq(),
            offset: expected_off,
            frame_len: flen,
            writer_id: 7,
            payload: payload.clone(),
        });
        expected_off += flen as u64;
        // Published frontier must lag until all predecessors publish.
        let _ = r.publish(&payload).unwrap();
        assert_eq!(
            log.published_frontier(),
            Frontier {
                seq: i as u64 + 1,
                offset: expected_off,
            }
        );
    }

    let stats = log.stats();
    assert_eq!(stats.global_advances, 1, "single batch must do 1 global advance");
    assert_eq!(stats.groups, 1);
    assert_eq!(stats.max_batch_size, lens.len() as u64);
    assert_eq!(stats.active_handles, 0);

    let scan = log.scan_contiguous(0);
    assert_eq!(scan.skipped_abandoned, 0);
    assert_eq!(scan.records.len(), serial.len());
    for (got, want) in scan.records.iter().zip(&serial) {
        assert_eq!(got.seq, want.seq);
        assert_eq!(got.offset, want.offset);
        assert_eq!(got.frame_len, want.frame_len);
        assert_eq!(got.writer_id, want.writer_id);
        assert_eq!(got.payload, want.payload);
    }
}

fn check_delayed_writer_frontier() {
    let log = ReservationLog::new(ReserveMode::GroupedPrefixScan, 16 * 1024, 16);
    let mut batch = log.reserve_batch(3, &[10, 25, 17, 40, 8]);
    let r0 = batch.remove(0).unwrap();
    let r1 = batch.remove(0).unwrap(); // delayed hole
    let r2 = batch.remove(0).unwrap();
    let r3 = batch.remove(0).unwrap();
    let r4 = batch.remove(0).unwrap();

    let end0 = r0.offset() + r0.frame_len() as u64;
    let end4 = r4.offset() + r4.frame_len() as u64;

    let p0 = make_payload(3, r0.seq(), r0.payload_len());
    let p1 = make_payload(3, r1.seq(), r1.payload_len());
    let p2 = make_payload(3, r2.seq(), r2.payload_len());
    let p3 = make_payload(3, r3.seq(), r3.payload_len());
    let p4 = make_payload(3, r4.seq(), r4.payload_len());

    assert_eq!(r0.publish(&p0).unwrap(), Frontier { seq: 1, offset: end0 });
    // Publish out of order behind delayed r1.
    assert_eq!(r2.publish(&p2).unwrap(), Frontier { seq: 1, offset: end0 });
    assert_eq!(r4.publish(&p4).unwrap(), Frontier { seq: 1, offset: end0 });
    assert_eq!(r3.publish(&p3).unwrap(), Frontier { seq: 1, offset: end0 });

    let mid = log.scan_contiguous(0);
    assert_eq!(mid.records.len(), 1);
    assert_eq!(mid.records[0].seq, 0);
    assert_eq!(log.reserved_frontier().seq, 5);
    assert_eq!(log.published_frontier().seq, 1);

    // Delayed writer completes: frontier sweeps past 1, 2, 3, and 4 at once.
    let after = r1.publish(&p1).unwrap();
    assert_eq!(after, Frontier { seq: 5, offset: end4 });
    assert_eq!(log.stats().active_handles, 0);

    let full = log.scan_contiguous(0);
    assert_eq!(full.records.len(), 5);
    assert_eq!(full.records[0].payload, p0);
    assert_eq!(full.records[1].payload, p1);
    assert_eq!(full.records[2].payload, p2);
    assert_eq!(full.records[3].payload, p3);
    assert_eq!(full.records[4].payload, p4);
}

fn check_abandoned_drop_abort_panic() {
    let log = ReservationLog::new(ReserveMode::GroupedPrefixScan, 16 * 1024, 16);
    let mut batch = log.reserve_batch(9, &[16, 32, 24, 20, 12]);
    let r0 = batch.remove(0).unwrap();
    let mut r1 = batch.remove(0).unwrap(); // partial write + silent Drop
    let r2 = batch.remove(0).unwrap(); // explicit abort
    let r3 = batch.remove(0).unwrap(); // partial write + panic unwind
    let r4 = batch.remove(0).unwrap();

    let p0 = make_payload(9, r0.seq(), r0.payload_len());
    let p4 = make_payload(9, r4.seq(), r4.payload_len());
    let end4 = r4.offset() + r4.frame_len() as u64;
    let abandoned_bytes = (r1.frame_len() + r2.frame_len() + r3.frame_len()) as u64;

    r0.publish(&p0).unwrap();
    r4.publish(&p4).unwrap();
    assert_eq!(log.published_frontier().seq, 1);

    r1.write_partial_payload(b"half-baked-1");
    drop(r1);
    // r0 (published) and r1 (abandoned) are contiguous; frontier advances to 2, blocked by r2.
    assert_eq!(log.published_frontier().seq, 2);

    r2.abort();
    // r0, r1, r2 are resolved; frontier advances to 3, blocked by r3.
    assert_eq!(log.published_frontier().seq, 3);

    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let mut r3 = r3;
        r3.write_partial_payload(b"panicking");
        panic!("simulated writer panic");
    }));
    assert!(unwind.is_err());

    // Dropping r3 during unwind automatically unblocks r3 AND r4!
    assert_eq!(log.published_frontier(), Frontier { seq: 5, offset: end4 });

    let scan = log.scan_contiguous(0);
    assert_eq!(scan.records.len(), 2);
    assert_eq!(scan.records[0].seq, 0);
    assert_eq!(scan.records[0].payload, p0);
    assert_eq!(scan.records[1].seq, 4);
    assert_eq!(scan.records[1].payload, p4);
    assert_eq!(scan.skipped_abandoned, 3);
    assert_eq!(scan.skipped_bytes, abandoned_bytes);
    assert_eq!(log.stats().abandoned_records, 3);
    assert_eq!(log.stats().abandoned_bytes, abandoned_bytes);
    assert_eq!(log.stats().active_handles, 0);
}

fn check_forced_abandon_and_zombie_writer() {
    let log = ReservationLog::new(ReserveMode::GroupedPrefixScan, 16 * 1024, 16);
    let mut batch = log.reserve_batch(5, &[16, 32, 24]);
    let r0 = batch.remove(0).unwrap();
    let mut r1 = batch.remove(0).unwrap(); // simulated stalled zombie
    let r2 = batch.remove(0).unwrap();

    let p0 = make_payload(5, r0.seq(), r0.payload_len());
    let p2 = make_payload(5, r2.seq(), r2.payload_len());
    let end2 = r2.offset() + r2.frame_len() as u64;

    assert_eq!(log.force_abandon(99), Err(AbandonError::OutOfRange));

    r0.publish(&p0).unwrap();
    assert_eq!(log.force_abandon(0), Err(AbandonError::AlreadyPublished));

    r2.publish(&p2).unwrap();
    assert_eq!(log.published_frontier().seq, 1);

    // Watchdog forcibly abandons stalled slot 1 while handle `r1` is still alive.
    assert_eq!(log.force_abandon(1), Ok(()));
    assert_eq!(log.force_abandon(1), Err(AbandonError::AlreadyAbandoned));
    assert_eq!(log.published_frontier(), Frontier { seq: 3, offset: end2 });

    // Slot 1 is past the published frontier, yet MUST NOT be marked reclaimable
    // while the zombie writer still holds `r1`.
    assert!(log.is_slot_reclaimable(0));
    assert!(!log.is_slot_reclaimable(1));
    assert!(log.is_slot_reclaimable(2));
    assert_eq!(log.stats().active_handles, 1);

    // Zombie wakes up, writes garbage into its exclusive slice, and tries to publish.
    r1.stage_payload(&[0xDE; 32]);
    let zombie_res = r1.commit_staged();
    assert_eq!(zombie_res, Err(PublishError::Abandoned));

    // After zombie exits, handle lease is released and slot 1 is reclaimable.
    assert!(log.is_slot_reclaimable(1));
    assert_eq!(log.stats().active_handles, 0);
    assert_eq!(log.stats().abandoned_records, 1);
    assert_eq!(log.stats().forced_abandoned_records, 1);

    let scan = log.scan_contiguous(0);
    assert_eq!(scan.records.len(), 2);
    assert_eq!(scan.records[0].payload, p0);
    assert_eq!(scan.records[1].payload, p2);
    assert_eq!(scan.skipped_abandoned, 1);
    assert_eq!(scan.skipped_bytes, (HEADER_LEN + 32) as u64);
}

fn check_partial_prefix_log_full() {
    // Remaining capacity fits 100+24=124 and 120+24=144 (total 268 <= 300),
    // but NOT the 3rd request 40+24=64 (332 > 300).
    let log = ReservationLog::new(ReserveMode::GroupedPrefixScan, 300, 16);
    let mut batch = log.reserve_batch(1, &[100, 120, 40, 10]);
    assert!(batch[0].is_ok());
    assert!(batch[1].is_ok());
    assert_eq!(batch[2].as_ref().err(), Some(&ReserveError::LogFull));
    assert_eq!(batch[3].as_ref().err(), Some(&ReserveError::LogFull));

    assert_eq!(log.reserved_frontier(), Frontier { seq: 2, offset: 268 });
    assert_eq!(log.stats().rejected_full, 2);

    let r1 = batch.remove(1).unwrap();
    let r0 = batch.remove(0).unwrap();
    r0.publish(&[1u8; 100]).unwrap();
    r1.publish(&[2u8; 120]).unwrap();
    assert_eq!(log.published_frontier(), Frontier { seq: 2, offset: 268 });

    // Slot-count exhaustion check.
    let slot_limited = ReservationLog::new(ReserveMode::GroupedPrefixScan, 64 * 1024, 3);
    let b = slot_limited.reserve_batch(2, &[8, 8, 8, 8, 8]);
    let ok_count = b.iter().filter(|x| x.is_ok()).count();
    let err_count = b
        .iter()
        .filter(|x| matches!(x, Err(ReserveError::LogFull)))
        .count();
    assert_eq!(ok_count, 3);
    assert_eq!(err_count, 2);
    drop(b);
    assert_eq!(slot_limited.published_frontier().seq, 3);
    assert_eq!(slot_limited.stats().abandoned_records, 3);
    assert_eq!(slot_limited.stats().active_handles, 0);
}

fn check_concurrent_fuzz_vs_serial(mode: ReserveMode) {
    let threads = 8usize;
    let ops_per_thread = 1500usize;
    let total_ops = threads * ops_per_thread;
    let max_payload = 384usize;
    let cap_bytes = total_ops * (HEADER_LEN + max_payload);
    let log = Arc::new(ReservationLog::new(mode, cap_bytes, total_ops));
    let done_writers = Arc::new(AtomicUsize::new(0));
    // threads writers + 1 reader + 1 watchdog + 1 main coordinator.
    let start = Arc::new(Barrier::new(threads + 3));

    // Concurrent frontier observer checks monotonicity and validates newly visible records.
    let reader_log = Arc::clone(&log);
    let reader_done = Arc::clone(&done_writers);
    let reader_start = Arc::clone(&start);
    let reader = thread::spawn(move || {
        reader_start.wait();
        let mut last = Frontier::default();
        let mut total_seen = 0usize;
        let mut total_skipped = 0u64;
        loop {
            let cur = reader_log.published_frontier();
            assert!(
                cur.seq >= last.seq && cur.offset >= last.offset,
                "frontier regressed: {last:?} -> {cur:?}"
            );
            if cur.seq > last.seq {
                let s = reader_log.scan_contiguous(last.seq);
                assert!(s.end_frontier.seq >= cur.seq);
                total_seen += s.records.len();
                total_skipped += s.skipped_abandoned;
                last = s.end_frontier;
            }
            if reader_done.load(Ordering::Acquire) == threads && last.seq == total_ops as u64 {
                break;
            }
            thread::yield_now();
        }
        (last, total_seen, total_skipped)
    });

    // Occasional watchdog tries to force-abandon stalled slots while writers run.
    let wd_log = Arc::clone(&log);
    let wd_done = Arc::clone(&done_writers);
    let wd_start = Arc::clone(&start);
    let watchdog = thread::spawn(move || {
        wd_start.wait();
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut forced = 0u64;
        while wd_done.load(Ordering::Acquire) < threads {
            let pub_seq = wd_log.published_frontier().seq;
            let res_seq = wd_log.reserved_frontier().seq;
            if res_seq > pub_seq && xorshift64(&mut rng).is_multiple_of(17)
                && wd_log.force_abandon(pub_seq).is_ok() {
                    forced += 1;
                }
            thread::sleep(Duration::from_micros(50));
        }
        forced
    });

    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads {
        let log = Arc::clone(&log);
        let done = Arc::clone(&done_writers);
        let start = Arc::clone(&start);
        handles.push(thread::spawn(move || {
            let mut waiter = GroupWaiter::new(tid as u32);
            let mut rng = (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut committed = Vec::new();
            let mut self_aborted = 0u64;
            let mut zombie_rejected = 0u64;

            start.wait();
            for i in 0..ops_per_thread {
                let plen = (xorshift64(&mut rng) as usize) % (max_payload + 1);
                let mut r = log.reserve(&mut waiter, plen).expect("arena sized for fuzz");
                let seq = r.seq();
                let action = xorshift64(&mut rng) % 100;

                // Simulate delayed writer occasionally to keep frontier behind reserved.
                if action < 8 {
                    thread::yield_now();
                } else if action == 9 && (i % 64 == 0) {
                    thread::sleep(Duration::from_micros(80));
                }

                if (90..94).contains(&action) {
                    // Explicit abort.
                    r.write_partial_payload(&make_payload(tid as u32, seq, plen.min(8)));
                    let (_, won) = r.try_abort();
                    if won {
                        self_aborted += 1;
                    }
                } else if action >= 94 {
                    // Implicit Drop without publishing.
                    r.write_partial_payload(&make_payload(tid as u32, seq, plen.min(4)));
                    drop(r);
                    self_aborted += 1;
                } else {
                    let payload = make_payload(tid as u32, seq, plen);
                    let off = r.offset();
                    let flen = r.frame_len();
                    match r.publish(&payload) {
                        Ok(_) => committed.push(RefRecord {
                            seq,
                            offset: off,
                            frame_len: flen,
                            writer_id: tid as u32,
                            payload,
                        }),
                        Err(PublishError::Abandoned) => zombie_rejected += 1,
                    }
                }
            }
            done.fetch_add(1, Ordering::Release);
            (committed, self_aborted, zombie_rejected)
        }));
    }

    start.wait();
    let mut serial = Vec::new();
    let mut total_self_aborted = 0u64;
    let mut total_zombie_rejected = 0u64;
    for h in handles {
        let (mut c, ab, z) = h.join().unwrap();
        serial.append(&mut c);
        total_self_aborted += ab;
        total_zombie_rejected += z;
    }
    let forced = watchdog.join().unwrap();
    let (reader_last, reader_seen, reader_skipped) = reader.join().unwrap();

    serial.sort_by_key(|r| r.seq);

    let stats = log.stats();
    assert_eq!(stats.reserved.seq, total_ops as u64);
    assert_eq!(stats.published, stats.reserved);
    assert_eq!(reader_last, stats.published);
    assert_eq!(stats.active_handles, 0);
    assert_eq!(
        stats.published_records + stats.abandoned_records,
        total_ops as u64
    );
    assert_eq!(stats.published_records, serial.len() as u64);
    assert_eq!(stats.forced_abandoned_records, forced);
    assert_eq!(reader_seen, serial.len());
    assert_eq!(reader_skipped, stats.abandoned_records);
    // For implicit `drop(r)`, a watchdog may win CAS right before `Drop` runs, so
    // `abandoned_records` is bounded by `[forced, total_self_aborted + forced]`.
    assert!(
        stats.abandoned_records >= forced
            && stats.abandoned_records <= total_self_aborted + forced,
        "abandoned accounting out of bounds: abandoned={}, forced={forced}, self_attempts={total_self_aborted}",
        stats.abandoned_records
    );
    assert!(
        total_self_aborted >= 1,
        "fuzz should exercise voluntary aborts/drops"
    );

    // Exact byte-for-byte comparison vs serial reference oracle.
    let final_scan = log.scan_contiguous(0);
    assert_eq!(final_scan.records.len(), serial.len());
    assert_eq!(final_scan.skipped_abandoned, stats.abandoned_records);
    for (got, want) in final_scan.records.iter().zip(&serial) {
        assert_eq!(got.seq, want.seq);
        assert_eq!(got.offset, want.offset);
        assert_eq!(got.frame_len, want.frame_len);
        assert_eq!(got.writer_id, want.writer_id);
        assert_eq!(got.payload, want.payload);
    }

    if mode == ReserveMode::GroupedPrefixScan {
        assert!(
            stats.global_advances < stats.granted_ops,
            "expected grouped wave coalescing under 8-thread fuzz: advances={}, ops={}",
            stats.global_advances,
            stats.granted_ops
        );
    }

    println!(
        "PASS fuzz ({mode:?}): ops={total_ops}, committed={}, abandoned={} (forced={forced}, zombie_rejected={total_zombie_rejected}), global_advances={}, max_batch={}, max_lag={}",
        serial.len(),
        stats.abandoned_records,
        stats.global_advances,
        stats.max_batch_size,
        stats.max_frontier_lag_seqs,
    );
}

fn check_concurrent_fuzz_accounting_exact(mode: ReserveMode) {
    // Same as above, except no external watchdog, so self_aborted == abandoned_records strictly.
    let threads = 4usize;
    let ops_per_thread = 1000usize;
    let total_ops = threads * ops_per_thread;
    let max_payload = 128usize;
    let cap_bytes = total_ops * (HEADER_LEN + max_payload);
    let log = Arc::new(ReservationLog::new(mode, cap_bytes, total_ops));
    let start = Arc::new(Barrier::new(threads + 1));

    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads {
        let log = Arc::clone(&log);
        let start = Arc::clone(&start);
        handles.push(thread::spawn(move || {
            let mut waiter = GroupWaiter::new(tid as u32);
            let mut rng = (tid as u64 + 11).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let mut aborted = 0u64;
            let mut committed = Vec::new();
            start.wait();
            for _ in 0..ops_per_thread {
                let plen = (xorshift64(&mut rng) as usize) % (max_payload + 1);
                let r = log.reserve(&mut waiter, plen).unwrap();
                let seq = r.seq();
                if xorshift64(&mut rng).is_multiple_of(10) {
                    r.abort();
                    aborted += 1;
                } else {
                    let payload = make_payload(tid as u32, seq, plen);
                    r.publish(&payload).unwrap();
                    committed.push((seq, payload));
                }
            }
            (committed, aborted)
        }));
    }

    start.wait();
    let mut serial = Vec::new();
    let mut total_aborted = 0u64;
    for h in handles {
        let (mut c, ab) = h.join().unwrap();
        serial.append(&mut c);
        total_aborted += ab;
    }
    serial.sort_by_key(|(s, _)| *s);

    let stats = log.stats();
    assert_eq!(stats.abandoned_records, total_aborted);
    assert_eq!(stats.published_records, serial.len() as u64);
    assert_eq!(stats.published, stats.reserved);
    let scan = log.scan_contiguous(0);
    assert_eq!(scan.records.len(), serial.len());
    for (got, (want_seq, want_payload)) in scan.records.iter().zip(&serial) {
        assert_eq!(got.seq, *want_seq);
        assert_eq!(&got.payload, want_payload);
    }
}

fn run_all_checks() {
    check_prefix_scan_serial_ref();
    println!("PASS check_prefix_scan_serial_ref");
    check_delayed_writer_frontier();
    println!("PASS check_delayed_writer_frontier");
    check_abandoned_drop_abort_panic();
    println!("PASS check_abandoned_drop_abort_panic");
    check_forced_abandon_and_zombie_writer();
    println!("PASS check_forced_abandon_and_zombie_writer");
    check_partial_prefix_log_full();
    println!("PASS check_partial_prefix_log_full");
    check_concurrent_fuzz_accounting_exact(ReserveMode::GroupedPrefixScan);
    check_concurrent_fuzz_accounting_exact(ReserveMode::Independent);
    println!("PASS check_concurrent_fuzz_accounting_exact (both modes)");
    check_concurrent_fuzz_vs_serial(ReserveMode::GroupedPrefixScan);
    check_concurrent_fuzz_vs_serial(ReserveMode::Independent);
}

// ---------------------------------------------------------------------------
// Benchmark smoke: grouped prefix-scan vs independent reservations
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BenchResult {
    ops_s: f64,
    p50_ns: u64,
    p99_ns: u64,
    global_advances: u64,
    avg_batch: f64,
    max_batch: u64,
}

fn bench_trial(
    mode: ReserveMode,
    threads: usize,
    total_ops: usize,
    var_payload: bool,
) -> BenchResult {
    let ops_per_thread = total_ops / threads;
    let actual_ops = ops_per_thread * threads;
    let max_payload = if var_payload { 512 } else { 64 };
    let cap_bytes = actual_ops * (HEADER_LEN + max_payload);
    let log = Arc::new(ReservationLog::new(mode, cap_bytes, actual_ops));
    let ready = Barrier::new(threads + 1);
    let start = Barrier::new(threads + 1);

    let mut all_samples = Vec::with_capacity(actual_ops);
    let elapsed = thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|tid| {
                let (log, ready, start) = (&log, &ready, &start);
                scope.spawn(move || {
                    let mut waiter = GroupWaiter::new(tid as u32);
                    let mut buf = [0xA5u8; 512];
                    let mut rng = (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mut samples = Vec::with_capacity(ops_per_thread);
                    ready.wait();
                    start.wait();
                    for i in 0..ops_per_thread {
                        let plen = if var_payload {
                            64 + ((xorshift64(&mut rng) as usize) % (512 - 64 + 1))
                        } else {
                            64
                        };
                        buf[0] = (i & 0xFF) as u8;
                        buf[1] = tid as u8;
                        let t0 = Instant::now();
                        let r = log.reserve(&mut waiter, plen).expect("sized arena");
                        black_box(r.publish(&buf[..plen]).unwrap());
                        samples.push(t0.elapsed().as_nanos() as u64);
                    }
                    (Instant::now(), samples)
                })
            })
            .collect();

        ready.wait();
        let t_start = Instant::now();
        start.wait();
        handles
            .into_iter()
            .map(|h| {
                let (t_end, mut samples) = h.join().unwrap();
                all_samples.append(&mut samples);
                t_end - t_start
            })
            .max()
            .unwrap()
    });

    let stats = log.stats();
    assert_eq!(stats.published.seq, actual_ops as u64);
    assert_eq!(stats.published, stats.reserved);
    assert_eq!(stats.active_handles, 0);

    all_samples.sort_unstable();
    let n = all_samples.len();
    BenchResult {
        ops_s: actual_ops as f64 / elapsed.as_secs_f64(),
        p50_ns: all_samples[n / 2],
        p99_ns: all_samples[n * 99 / 100],
        global_advances: stats.global_advances,
        avg_batch: stats.granted_ops as f64 / stats.groups.max(1) as f64,
        max_batch: stats.max_batch_size,
    }
}

fn run_benchmark_smoke() {
    const TOTAL_OPS: usize = 32_768;
    const ROUNDS: usize = 5;

    println!();
    println!(
        "Benchmark smoke (in-memory only, NO fsync/disk; total_ops={TOTAL_OPS}, warmup=1, rounds={ROUNDS})"
    );
    println!("work,threads,mode,median_ops_s,p50_ns,p99_ns,advances,avg_batch,max_batch");

    for (work, var_payload) in [("fixed-64B", false), ("var-64-512B", true)] {
        for threads in [1usize, 2, 4, 8] {
            // Warmup both modes.
            let _ = bench_trial(ReserveMode::Independent, threads, TOTAL_OPS, var_payload);
            let _ = bench_trial(ReserveMode::GroupedPrefixScan, threads, TOTAL_OPS, var_payload);

            let mut indep = Vec::with_capacity(ROUNDS);
            let mut grouped = Vec::with_capacity(ROUNDS);
            for round in 0..ROUNDS {
                if round % 2 == 0 {
                    indep.push(bench_trial(
                        ReserveMode::Independent,
                        threads,
                        TOTAL_OPS,
                        var_payload,
                    ));
                    grouped.push(bench_trial(
                        ReserveMode::GroupedPrefixScan,
                        threads,
                        TOTAL_OPS,
                        var_payload,
                    ));
                } else {
                    grouped.push(bench_trial(
                        ReserveMode::GroupedPrefixScan,
                        threads,
                        TOTAL_OPS,
                        var_payload,
                    ));
                    indep.push(bench_trial(
                        ReserveMode::Independent,
                        threads,
                        TOTAL_OPS,
                        var_payload,
                    ));
                }
            }

            for (name, mut samples) in [("independent", indep), ("grouped", grouped)] {
                samples.sort_by(|a, b| a.ops_s.total_cmp(&b.ops_s));
                let m = samples[ROUNDS / 2];
                println!(
                    "{work},{threads},{name},{:.0},{},{},{},{:.2},{}",
                    m.ops_s, m.p50_ns, m.p99_ns, m.global_advances, m.avg_batch, m.max_batch
                );
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let verify_only = args.iter().any(|a| a == "--verify-only");
    let bench_only = args.iter().any(|a| a == "--bench-only");

    if !bench_only {
        run_all_checks();
    }
    if !verify_only {
        run_benchmark_smoke();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_scan_matches_serial_reference() {
        check_prefix_scan_serial_ref();
    }

    #[test]
    fn delayed_writer_holds_contiguous_frontier() {
        check_delayed_writer_frontier();
    }

    #[test]
    fn abandoned_drop_abort_panic_unblock_frontier() {
        check_abandoned_drop_abort_panic();
    }

    #[test]
    fn forced_abandon_rejects_zombie_writer() {
        check_forced_abandon_and_zombie_writer();
    }

    #[test]
    fn partial_prefix_handles_log_full() {
        check_partial_prefix_log_full();
    }

    #[test]
    fn concurrent_fuzz_exact_accounting() {
        check_concurrent_fuzz_accounting_exact(ReserveMode::GroupedPrefixScan);
        check_concurrent_fuzz_accounting_exact(ReserveMode::Independent);
    }

    #[test]
    fn concurrent_fuzz_with_watchdog() {
        check_concurrent_fuzz_vs_serial(ReserveMode::GroupedPrefixScan);
        check_concurrent_fuzz_vs_serial(ReserveMode::Independent);
    }
}
