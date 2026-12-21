//! Lock-free Hybrid Logical Clock timestamps with zero global sequence counter.
//!
//! Layout: `(hlc_ns << 12) | (core_id & 0x3FF)`
//! - Bits `12..64` (52 bits): monotonic physical-or-logical nanosecond tick.
//! - Bits `0..10` (10 bits): core identifier (up to 1024 cores).
//! - Bits `10..12` (2 bits): reserved (zero).
//!
//! Because every core has a distinct `core_id`, stamps issued by different
//! cores are strictly totally ordered even at identical nanosecond ticks,
//! without any shared atomic counter.

use crate::algebra::lattice::JoinSemilattice;

/// Lock-free, strictly totally ordered 64-bit Hybrid Logical Clock stamp.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct HlcStamp(pub u64);

impl HlcStamp {
    /// Bottom element (no event).
    pub const ZERO: Self = Self(0);
    /// Top sentinel (maximum possible stamp).
    pub const MAX: Self = Self(u64::MAX);

    /// Bit shift for the nanosecond tick component.
    pub const NS_SHIFT: u32 = 12;
    /// Bitmask for the 10-bit core identifier (0..1024).
    pub const CORE_MASK: u64 = 0x3FF;
    /// Maximum representable 52-bit nanosecond tick.
    pub const MAX_NS: u64 = (1u64 << 52) - 1;

    /// Constructs an `HlcStamp` from a 52-bit nanosecond tick and 10-bit core ID.
    #[inline]
    pub const fn new(hlc_ns: u64, core_id: u16) -> Self {
        Self((hlc_ns << Self::NS_SHIFT) | ((core_id as u64) & Self::CORE_MASK))
    }

    /// Returns the raw 64-bit representation.
    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Reconstructs an `HlcStamp` from its raw 64-bit representation.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        Self(raw)
    }

    /// Extracts the 52-bit nanosecond tick component.
    #[inline]
    pub const fn hlc_ns(self) -> u64 {
        self.0 >> Self::NS_SHIFT
    }

    /// Extracts the 10-bit core identifier component.
    #[inline]
    pub const fn core_id(self) -> u16 {
        (self.0 & Self::CORE_MASK) as u16
    }

    /// Returns `true` if this stamp is the bottom element (`ZERO`).
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }
}

impl JoinSemilattice for HlcStamp {
    #[inline]
    fn bottom() -> Self {
        Self::ZERO
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        Self(self.0.max(other.0))
    }

    #[inline]
    fn join_assign(&mut self, other: &Self) {
        self.0 = self.0.max(other.0);
    }
}

/// Per-core, zero-contention Hybrid Logical Clock generator.
///
/// Maintained thread-locally per core; never touches a shared atomic counter.
#[derive(Clone, Debug)]
pub struct CoreHlc {
    core_id: u16,
    last_ns: u64,
}

impl CoreHlc {
    /// Creates a new per-core HLC for `core_id` (masked to 10 bits: `0..1024`).
    #[inline]
    pub const fn new(core_id: u16) -> Self {
        Self {
            core_id: core_id & (HlcStamp::CORE_MASK as u16),
            last_ns: 0,
        }
    }

    /// Reconstructs a per-core HLC from its persisted `(core_id, last_ns)` state.
    #[inline]
    pub const fn from_parts(core_id: u16, last_ns: u64) -> Self {
        Self {
            core_id: core_id & (HlcStamp::CORE_MASK as u16),
            last_ns: last_ns & HlcStamp::MAX_NS,
        }
    }

    /// Returns the core ID of this clock.
    #[inline]
    pub const fn core_id(&self) -> u16 {
        self.core_id
    }

    /// Returns the most recently issued or observed nanosecond tick.
    #[inline]
    pub const fn last_ns(&self) -> u64 {
        self.last_ns
    }

    /// Generates the next strictly increasing `HlcStamp` given a physical
    /// nanosecond reading `now_ns` (truncated to 52 bits).
    #[inline]
    pub fn next(&mut self, now_ns: u64) -> HlcStamp {
        let masked_now = now_ns & HlcStamp::MAX_NS;
        let next_ns = if masked_now > self.last_ns {
            masked_now
        } else {
            self.last_ns.saturating_add(1).min(HlcStamp::MAX_NS)
        };
        self.last_ns = next_ns;
        HlcStamp::new(next_ns, self.core_id)
    }

    /// Advances the local clock to preserve causality upon observing a remote stamp.
    #[inline]
    pub fn observe(&mut self, remote: HlcStamp) {
        let remote_ns = remote.hlc_ns();
        if remote_ns > self.last_ns {
            self.last_ns = remote_ns;
        }
    }
}
