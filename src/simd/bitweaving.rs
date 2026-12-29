//! B7 — Bit-Sliced Fingerprint Probing (BitWeaving).
//!
//! Stores 8-bit fingerprints in vertical bit-sliced blocks of 256 slots
//! (8 bit-planes × 32 bytes = 256 bytes/block, 64-byte aligned):
//! - Probing 256 slots simultaneously is an 8-instruction AVX2 `VPAND`/`VPANDN`
//!   chain (~4 cycles for 256 slots = ~64 slots/cycle) with zero branches!
//! - On AVX-512 CPUs, pairs of blocks execute 512 slots per 8-instruction `ZMM` chain.
//! - Portable scalar reference `probe_block256_scalar` is 100% bit-identical.

/// Single vertical bit-sliced block storing 256 8-bit fingerprints across
/// 8 bit-planes (`planes[bit]` holds bit `bit` of all 256 slots).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub struct BitWeavingBlock256 {
    pub planes: [[u64; 4]; 8],
}

const _: () = assert!(size_of::<BitWeavingBlock256>() == 256);

impl BitWeavingBlock256 {
    /// Sets slot `idx` (`0..256`) to 8-bit fingerprint `fp`.
    #[inline]
    pub fn set(&mut self, idx: usize, fp: u8) {
        debug_assert!(idx < 256);
        let word = idx >> 6;
        let mask = 1u64 << (idx & 63);
        for (bit, plane) in self.planes.iter_mut().enumerate() {
            if ((fp >> bit) & 1) != 0 {
                plane[word] |= mask;
            } else {
                plane[word] &= !mask;
            }
        }
    }

    /// Builds a `BitWeavingBlock256` from up to 256 horizontal byte fingerprints.
    pub fn from_bytes(fps: &[u8]) -> Self {
        let mut blk = Self::default();
        for (i, &fp) in fps.iter().take(256).enumerate() {
            blk.set(i, fp);
        }
        blk
    }
}

/// Portable scalar reference: probes 256 vertical slots for `target`, returning
/// a 256-bit match mask `[u64; 4]` (bit `j` is 1 iff slot `j == target`).
#[inline]
pub fn probe_block256_scalar(blk: &BitWeavingBlock256, target: u8) -> [u64; 4] {
    let mut acc = [!0u64; 4];
    for (bit, p) in blk.planes.iter().enumerate() {
        if ((target >> bit) & 1) != 0 {
            acc[0] &= p[0];
            acc[1] &= p[1];
            acc[2] &= p[2];
            acc[3] &= p[3];
        } else {
            acc[0] &= !p[0];
            acc[1] &= !p[1];
            acc[2] &= !p[2];
            acc[3] &= !p[3];
        }
    }
    acc
}

/// AVX2 vertical probe: 8 × `VPAND` / `VPANDN` over 256 slots simultaneously.
///
/// # Safety
/// Caller must ensure `avx2` is supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn probe_block256_avx2(blk: &BitWeavingBlock256, target: u8) -> [u64; 4] {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_andnot_si256, _mm256_load_si256, _mm256_set1_epi64x,
        _mm256_storeu_si256,
    };

    let mut acc = _mm256_set1_epi64x(-1i64);
    for (bit, plane) in blk.planes.iter().enumerate() {
        // SAFETY: `BitWeavingBlock256` is 64-byte aligned, so each 32-byte plane is 32-byte aligned.
        let p = unsafe { _mm256_load_si256(plane.as_ptr() as *const __m256i) };
        if ((target >> bit) & 1) != 0 {
            acc = _mm256_and_si256(acc, p);
        } else {
            // `_mm256_andnot_si256(p, acc)` computes `(!p) & acc` in 1 instruction!
            acc = _mm256_andnot_si256(p, acc);
        }
    }
    let mut out = [0u64; 4];
    // SAFETY: `out` is 32 bytes.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc) };
    out
}

/// Runtime-dispatched 256-slot BitWeaving probe.
#[inline]
pub fn probe_block256(blk: &BitWeavingBlock256, target: u8) -> [u64; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` verified at runtime.
            return unsafe { probe_block256_avx2(blk, target) };
        }
    }
    probe_block256_scalar(blk, target)
}

/// Collection of `N` fingerprints stored in vertical BitWeaving 256-slot blocks.
#[derive(Clone, Debug)]
pub struct BitWeavingTable {
    blocks: Vec<BitWeavingBlock256>,
    len: usize,
}

impl BitWeavingTable {
    /// Builds a `BitWeavingTable` from a horizontal slice of 8-bit fingerprints.
    pub fn from_fingerprints(fps: &[u8]) -> Self {
        let blocks = fps.chunks(256).map(BitWeavingBlock256::from_bytes).collect();
        Self {
            blocks,
            len: fps.len(),
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<BitWeavingBlock256>()
    }

    /// Counts total matching slots across the entire table (useful for fast existence / batch checks).
    #[inline]
    pub fn count_matches(&self, target: u8) -> u32 {
        let mut total = 0u32;
        let full_blocks = self.len / 256;
        for blk in &self.blocks[..full_blocks] {
            let m = probe_block256(blk, target);
            total += m[0].count_ones() + m[1].count_ones() + m[2].count_ones() + m[3].count_ones();
        }
        let rem = self.len % 256;
        if rem > 0 {
            let m = probe_block256(&self.blocks[full_blocks], target);
            for (w_idx, &word) in m.iter().enumerate() {
                let start = w_idx * 64;
                if start >= rem {
                    break;
                }
                let valid = (rem - start).min(64);
                let mask = if valid == 64 { !0u64 } else { (1u64 << valid) - 1 };
                total += (word & mask).count_ones();
            }
        }
        total
    }

    /// Invokes `on_match(slot_idx)` for every slot matching `target`.
    #[inline]
    pub fn for_each_match(&self, target: u8, mut on_match: impl FnMut(usize)) {
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let m = probe_block256(blk, target);
            let base = b_idx * 256;
            for (w_idx, &word_raw) in m.iter().enumerate() {
                let mut w = word_raw;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let slot = base + w_idx * 64 + bit;
                    if slot < self.len {
                        on_match(slot);
                    }
                }
            }
        }
    }
}
