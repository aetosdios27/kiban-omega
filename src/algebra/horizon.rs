//! Sealed Horizon — Non-Monotonicity Boundary for Lock-Free Linearizable Snapshots.
//!
//! Each core publishes a cache-line-padded `AtomicU64` low-watermark `W_c`
//! representing the minimum timestamp of any in-flight (or future) write on
//! core `c`. The global sealed horizon `H = min_c W_c` is computed lock-free.
//!
//! Any snapshot read at timestamp `t <= H` is guaranteed 100% linearizable
//! with zero locks and zero memtable copies because no core can ever publish
//! a new write with timestamp `<= H`.
//!
//! Deflation / GC can safely reclaim tombstones and superseded versions strictly
//! below `min(H, oldest_active_snapshot)`.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::algebra::hlc::HlcStamp;

/// Cache-line-padded atomic watermark to eliminate false sharing across cores.
#[repr(C, align(64))]
struct CachePaddedAtomicU64 {
    value: AtomicU64,
}

impl CachePaddedAtomicU64 {
    const fn new(v: u64) -> Self {
        Self {
            value: AtomicU64::new(v),
        }
    }
}

/// Lock-free global sealed horizon and active snapshot registry.
pub struct SealedHorizon {
    core_watermarks: Box<[CachePaddedAtomicU64]>,
    snapshot_slots: Box<[CachePaddedAtomicU64]>,
}

/// RAII guard for an active snapshot pinned in `SealedHorizon`.
///
/// While alive, `gc_watermark()` will never advance past `self.stamp()`.
pub struct SnapshotGuard<'a> {
    horizon: &'a SealedHorizon,
    slot: usize,
    stamp: HlcStamp,
}

impl<'a> SnapshotGuard<'a> {
    /// Returns the linearizable snapshot timestamp held by this guard.
    #[inline]
    pub const fn stamp(&self) -> HlcStamp {
        self.stamp
    }
}

impl Drop for SnapshotGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.horizon.snapshot_slots[self.slot]
            .value
            .store(u64::MAX, Ordering::Release);
    }
}

impl SealedHorizon {
    /// Default number of lock-free concurrent snapshot slots.
    pub const DEFAULT_SNAPSHOT_SLOTS: usize = 64;

    /// Creates a `SealedHorizon` tracking `num_cores` writer cores.
    ///
    /// All core watermarks start at `HlcStamp::ZERO`.
    pub fn new(num_cores: usize) -> Self {
        Self::with_snapshot_slots(num_cores, Self::DEFAULT_SNAPSHOT_SLOTS)
    }

    /// Creates a `SealedHorizon` with explicit core count and snapshot slot capacity.
    pub fn with_snapshot_slots(num_cores: usize, max_snapshots: usize) -> Self {
        assert!(num_cores > 0, "SealedHorizon requires at least 1 core");
        assert!(
            max_snapshots > 0,
            "SealedHorizon requires at least 1 snapshot slot"
        );

        let core_watermarks = (0..num_cores)
            .map(|_| CachePaddedAtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let snapshot_slots = (0..max_snapshots)
            .map(|_| CachePaddedAtomicU64::new(u64::MAX))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Self {
            core_watermarks,
            snapshot_slots,
        }
    }

    /// Returns the number of tracked writer cores.
    #[inline]
    pub fn num_cores(&self) -> usize {
        self.core_watermarks.len()
    }

    /// Publishes core `core_id`'s monotonic low-watermark `W_c`.
    ///
    /// Uses `fetch_max` with `Release` ordering so `W_c` never regresses.
    #[inline]
    pub fn publish(&self, core_id: usize, watermark: HlcStamp) {
        debug_assert!(core_id < self.core_watermarks.len());
        self.core_watermarks[core_id]
            .value
            .fetch_max(watermark.as_u64(), Ordering::Release);
    }

    /// Reads core `core_id`'s current low-watermark.
    #[inline]
    pub fn core_watermark(&self, core_id: usize) -> HlcStamp {
        HlcStamp::from_u64(self.core_watermarks[core_id].value.load(Ordering::Acquire))
    }

    /// Computes the global sealed horizon `H = min_c W_c` lock-free.
    #[inline]
    pub fn sealed_horizon(&self) -> HlcStamp {
        let mut min_w = u64::MAX;
        for slot in self.core_watermarks.iter() {
            let w = slot.value.load(Ordering::Acquire);
            if w < min_w {
                min_w = w;
            }
        }
        HlcStamp::from_u64(min_w)
    }

    /// Returns `true` if `stamp <= H` (linearizable without locks).
    #[inline]
    pub fn is_sealed(&self, stamp: HlcStamp) -> bool {
        stamp <= self.sealed_horizon()
    }

    /// Acquires a lock-free linearizable snapshot pinned at the current
    /// `sealed_horizon()`. Returns `None` only if all snapshot slots are full.
    pub fn acquire_snapshot(&self) -> Option<SnapshotGuard<'_>> {
        let snap = self.sealed_horizon();
        for (idx, slot) in self.snapshot_slots.iter().enumerate() {
            if slot
                .value
                .compare_exchange(
                    u64::MAX,
                    snap.as_u64(),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return Some(SnapshotGuard {
                    horizon: self,
                    slot: idx,
                    stamp: snap,
                });
            }
        }
        None
    }

    /// Computes the safe garbage-collection watermark `min(H, oldest_active_snapshot)`.
    #[inline]
    pub fn gc_watermark(&self) -> HlcStamp {
        let mut min_ts = self.sealed_horizon().as_u64();
        for slot in self.snapshot_slots.iter() {
            let s = slot.value.load(Ordering::Acquire);
            if s < min_ts {
                min_ts = s;
            }
        }
        HlcStamp::from_u64(min_ts)
    }
}
