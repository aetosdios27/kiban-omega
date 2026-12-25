//! Layer B — Prefix-Chopped 1D Optimal Transport Index + 64-Byte Cache-Line-Isomorphic
//! Transport Pockets (`#[repr(C, align(64))]`).
//!
//! Unifies point lookups and ordered range/prefix seeks into one compact
//! order-preserving operator:
//! 1. Strips the run's longest common prefix `lcp` so adversarial 64-byte
//!    shared-prefix keys spread across the full 64-bit dyadic space `[0, 2^64)`.
//! 2. Fits a monotone piecewise-linear spline (RadixSpline) mapping `φ(k) -> pocket_id`
//!    with bounded residual error `|err| <= max_err` (typically `<= 1` pocket).
//! 3. Each 64-byte `TransportPocket` packs 8 slots (`8 × u8` fingerprints +
//!    `8 × u32` locators + `8 × u16` MVCC version masks + `u64 min_coord`) in
//!    exactly 1 cache line, probed via SIMD `probe_fp8` in 1 cycle!

use crate::simd::pocket::prefetch_read;
#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
use crate::simd::pocket::probe_fp8;

/// Number of key slots per 64-byte cache-line-aligned Transport Pocket.
pub const POCKET_SLOTS: usize = 8;

const FP_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const FP_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
/// Runtime-free SSE2 8-slot fingerprint compare on x86-64 (baseline ISA feature).
#[inline(always)]
fn probe_fp8_fast(fps: &[u8; POCKET_SLOTS], target: u8) -> u8 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        use std::arch::x86_64::{
            _mm_cmpeq_epi8, _mm_cvtsi64_si128, _mm_movemask_epi8, _mm_set1_epi8,
        };
        let raw = i64::from_le_bytes(*fps);
        let v = _mm_cvtsi64_si128(raw);
        let t = _mm_set1_epi8(target as i8);
        (_mm_movemask_epi8(_mm_cmpeq_epi8(v, t)) & 0xFF) as u8
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        probe_fp8(fps, target)
    }
}

#[inline(always)]
fn finalize_fp8(mut h: u64) -> u8 {
    h ^= h >> 33;
    h = h.wrapping_mul(FP_MUL1);
    let fp = ((h ^ (h >> 29)) >> 56) as u8;
    fp | u8::from(fp == 0)
}

/// Fast non-zero 8-bit fingerprint (`1..=255`) reusing an already-loaded `coord`.
/// Mixes `suffix.len()` and folds any bytes beyond the first 8 in `u64` chunks
/// so long or shared-prefix suffixes retain uniform fingerprint entropy.
#[inline]
fn suffix_fingerprint(coord: u64, suffix: &[u8]) -> u8 {
    let len = suffix.len();
    let mut h = coord ^ (len as u64).wrapping_mul(FP_SEED);
    if len <= 8 {
        return finalize_fp8(h);
    }
    let mut rest = &suffix[8..];
    while rest.len() >= 8 {
        let chunk: [u8; 8] = rest[..8].try_into().unwrap();
        h = (h ^ u64::from_le_bytes(chunk)).wrapping_mul(FP_SEED);
        h ^= h >> 32;
        rest = &rest[8..];
    }
    if !rest.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rest.len()].copy_from_slice(rest);
        h ^= u64::from_le_bytes(tail);
    }
    finalize_fp8(h)
}

#[inline(always)]
fn probe_pocket_slot<F>(pocket: &TransportPocket, fp: u8, verify_key: &mut F) -> Option<u32>
where
    F: FnMut(u32) -> bool,
{
    let mut mask = probe_fp8_fast(&pocket.fingerprints, fp);
    while mask != 0 {
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let loc = pocket.locators[slot];
        if verify_key(loc) {
            return Some(loc);
        }
    }
    None
}

/// Exact 64-byte cache-line-isomorphic Transport Pocket (`#[repr(C, align(64))]`).
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct TransportPocket {
    /// 1-byte non-zero fingerprints (`1..=255`; `0` = empty slot).
    pub fingerprints: [u8; POCKET_SLOTS],
    /// Compact 32-bit locator / index into the run's key/value array.
    pub locators: [u32; POCKET_SLOTS],
    /// 16-bit MVCC temporal epoch bitmask per slot (branchless visibility).
    pub version_mask: [u16; POCKET_SLOTS],
    /// Minimum prefix-chopped dyadic coordinate `φ(k)` in this pocket.
    pub min_coord: u64,
}

const _: () = assert!(std::mem::size_of::<TransportPocket>() == 64);

impl Default for TransportPocket {
    fn default() -> Self {
        Self {
            fingerprints: [0u8; POCKET_SLOTS],
            locators: [u32::MAX; POCKET_SLOTS],
            version_mask: [0u16; POCKET_SLOTS],
            min_coord: u64::MAX,
        }
    }
}

impl TransportPocket {
    /// Branchless MVCC visibility check: returns `Some(version_epoch)` for the
    /// newest visible version `<= snapshot_mask` in 2 cycles with 0 branches.
    #[inline]
    pub const fn visible_epoch(&self, slot: usize, snapshot_mask: u16) -> Option<u32> {
        let masked = self.version_mask[slot] & snapshot_mask;
        if masked == 0 {
            None
        } else {
            Some(15 - masked.leading_zeros())
        }
    }
}

/// Computes a non-zero 8-bit fingerprint (`1..=255`) for a key.
#[inline]
pub fn pocket_fingerprint(key: &[u8]) -> u8 {
    suffix_fingerprint(dyadic_coord(key), key)
}

/// Maps a prefix-chopped byte suffix into a big-endian 64-bit dyadic coordinate `φ(k)`.
#[inline]
pub fn dyadic_coord(suffix: &[u8]) -> u64 {
    if suffix.len() >= 8 {
        let arr: [u8; 8] = suffix[..8].try_into().unwrap();
        u64::from_be_bytes(arr)
    } else {
        let mut buf = [0u8; 8];
        buf[..suffix.len()].copy_from_slice(suffix);
        u64::from_be_bytes(buf)
    }
}

/// Single knot `(x = coord, y = pocket_id, slope = dy/dx)` in the monotone
/// piecewise-linear transport map. Fits in exactly 16 bytes (4 knots/cache line).
#[derive(Clone, Copy, Debug)]
struct SplineKnot {
    x: u64,
    y: u32,
    slope: f32,
}

/// Online greedy monotone piecewise-linear spline (RadixSpline) builder.
struct SplineBuilder {
    knots: Vec<SplineKnot>,
    err_lim: f64,
    seg_start_x: u64,
    seg_start_y: u32,
    upper_slope: f64,
    lower_slope: f64,
    prev_coord: u64,
}

impl SplineBuilder {
    fn new(err_lim: f64, cap_hint: usize) -> Self {
        Self {
            knots: Vec::with_capacity(cap_hint.clamp(2, 64)),
            err_lim,
            seg_start_x: 0,
            seg_start_y: 0,
            upper_slope: f64::INFINITY,
            lower_slope: 0.0,
            prev_coord: 0,
        }
    }

    #[inline]
    fn push(&mut self, y: usize, x: u64) {
        if y == 0 {
            self.seg_start_x = x;
            self.seg_start_y = 0;
            self.knots.push(SplineKnot {
                x,
                slope: 0.0,
                y: 0,
            });
        } else if x != self.seg_start_x {
            let dx = (x - self.seg_start_x) as f64;
            let dy = (y as u32 - self.seg_start_y) as f64;
            let cur_upper = (dy + self.err_lim) / dx;
            let cur_lower = (dy - self.err_lim).max(0.0) / dx;

            if cur_lower > self.upper_slope || cur_upper < self.lower_slope {
                let prev_y = (y - 1) as u32;
                let prev_x = self.prev_coord;
                if self.knots.last().is_none_or(|k| k.x != prev_x) {
                    self.knots.push(SplineKnot {
                        x: prev_x,
                        slope: 0.0,
                        y: prev_y,
                    });
                }
                self.seg_start_x = prev_x;
                self.seg_start_y = prev_y;
                let ndx = (x - self.seg_start_x).max(1) as f64;
                let ndy = (y as u32 - self.seg_start_y) as f64;
                self.upper_slope = (ndy + self.err_lim) / ndx;
                self.lower_slope = (ndy - self.err_lim).max(0.0) / ndx;
            } else {
                if cur_upper < self.upper_slope {
                    self.upper_slope = cur_upper;
                }
                if cur_lower > self.lower_slope {
                    self.lower_slope = cur_lower;
                }
            }
        }
        self.prev_coord = x;
    }

    fn finish(mut self, num_pockets: usize, max_coord: u64) -> Vec<SplineKnot> {
        if num_pockets > 1 && self.knots.last().is_none_or(|k| k.x != max_coord) {
            self.knots.push(SplineKnot {
                x: max_coord,
                slope: 0.0,
                y: (num_pockets - 1) as u32,
            });
        }
        // Precompute f32 segment slopes once (16B knots, zero u128 division on reads).
        for i in 0..self.knots.len().saturating_sub(1) {
            let k0 = self.knots[i];
            let k1 = self.knots[i + 1];
            let dx = (k1.x - k0.x).max(1) as f64;
            let dy = (k1.y - k0.y) as f64;
            self.knots[i].slope = (dy / dx) as f32;
        }
        self.knots
    }
}

/// Maximum radix directory precision (12 bits = 4,096 buckets = 16 KB).
const MAX_RADIX_BITS: u32 = 12;

/// Prefix-Chopped 1D Optimal Transport Index + 64B Transport Pockets.
#[derive(Clone, Debug)]
pub struct TransportIndex {
    common_prefix: Vec<u8>,
    min_coord: u64,
    max_coord: u64,
    shift: u32,
    radix_size: usize,
    radix_table: Vec<u32>,
    knots: Vec<SplineKnot>,
    pockets: Vec<TransportPocket>,
    max_err: usize,
    num_keys: usize,
}

impl TransportIndex {
    /// Builds a `TransportIndex` from a **sorted** slice of `(key, locator)` pairs.
    ///
    /// `error_bound`: target spline error in pockets (typically `1` or `2`).
    pub fn build<K: AsRef<[u8]>>(sorted_items: &[(K, u32)], error_bound: usize) -> Self {
        let n = sorted_items.len();
        if n == 0 {
            return Self {
                common_prefix: Vec::new(),
                min_coord: 0,
                max_coord: 0,
                shift: 0,
                radix_size: 1,
                radix_table: vec![0; 2],
                knots: Vec::new(),
                pockets: Vec::new(),
                max_err: 0,
                num_keys: 0,
            };
        }

        // 1. Compute longest common prefix across the sorted run (first vs last key!).
        let first = sorted_items[0].0.as_ref();
        let last = sorted_items[n - 1].0.as_ref();
        let lcp_len = first
            .iter()
            .zip(last.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let common_prefix = first[..lcp_len].to_vec();

        // 2. Pack keys directly into contiguous 64-byte Transport Pockets (no default
        //    pre-fill of full pockets) while building the RadixSpline online in 1 pass.
        let num_pockets = n.div_ceil(POCKET_SLOTS);
        let mut pockets = Vec::with_capacity(num_pockets);
        let mut spline = SplineBuilder::new(error_bound.max(1) as f64, num_pockets);

        let full_count = n / POCKET_SLOTS;
        for p_idx in 0..full_count {
            let base = p_idx * POCKET_SLOTS;
            let chunk = &sorted_items[base..base + POCKET_SLOTS];
            // Overlap suffix cache misses for the next pocket's keys.
            if p_idx + 1 < full_count {
                let next = &sorted_items[base + POCKET_SLOTS..base + 2 * POCKET_SLOTS];
                for item in next {
                    let k = item.0.as_ref();
                    if k.len() > lcp_len {
                        // SAFETY: `lcp_len < k.len()`.
                        prefetch_read(unsafe { k.as_ptr().add(lcp_len) });
                    }
                }
            }

            let mut fps = [0u8; POCKET_SLOTS];
            let mut locs = [0u32; POCKET_SLOTS];

            let (k0, l0) = (&chunk[0].0, chunk[0].1);
            let s0 = &k0.as_ref()[lcp_len..];
            let p_min_coord = dyadic_coord(s0);
            fps[0] = suffix_fingerprint(p_min_coord, s0);
            locs[0] = l0;

            for slot in 1..POCKET_SLOTS {
                let (key_ref, loc) = (&chunk[slot].0, chunk[slot].1);
                let suffix = &key_ref.as_ref()[lcp_len..];
                let coord = dyadic_coord(suffix);
                fps[slot] = suffix_fingerprint(coord, suffix);
                locs[slot] = loc;
            }

            pockets.push(TransportPocket {
                fingerprints: fps,
                locators: locs,
                version_mask: [0x0001u16; POCKET_SLOTS],
                min_coord: p_min_coord,
            });
            spline.push(p_idx, p_min_coord);
        }

        let rem = &sorted_items[full_count * POCKET_SLOTS..];
        if !rem.is_empty() {
            let mut pocket = TransportPocket::default();
            let s0 = &rem[0].0.as_ref()[lcp_len..];
            let p_min_coord = dyadic_coord(s0);
            pocket.min_coord = p_min_coord;
            pocket.fingerprints[0] = suffix_fingerprint(p_min_coord, s0);
            pocket.locators[0] = rem[0].1;
            pocket.version_mask[0] = 0x0001;
            for (slot, (key_ref, loc)) in rem.iter().enumerate().skip(1) {
                let suffix = &key_ref.as_ref()[lcp_len..];
                let coord = dyadic_coord(suffix);
                pocket.fingerprints[slot] = suffix_fingerprint(coord, suffix);
                pocket.locators[slot] = *loc;
                pocket.version_mask[slot] = 0x0001;
            }
            pockets.push(pocket);
            spline.push(full_count, p_min_coord);
        }

        let min_coord = pockets[0].min_coord;
        let max_coord = pockets[num_pockets - 1].min_coord;

        // 3. Finalize knots and precompute f64 slopes.
        let knots = spline.finish(num_pockets, max_coord);

        // 4. Build adaptive Radix directory over `knots` (1..=12 bits) for O(1) knot lookup.
        let radix_bits = knots
            .len()
            .next_power_of_two()
            .trailing_zeros()
            .clamp(1, MAX_RADIX_BITS);
        let radix_size = 1usize << radix_bits;
        let range = max_coord.saturating_sub(min_coord);
        let leading = range.leading_zeros();
        let shift = (64u32.saturating_sub(leading)).saturating_sub(radix_bits);
        let mut radix_table = vec![0u32; radix_size + 1];
        let mut prev_bucket = 0usize;
        for (k_idx, knot) in knots.iter().enumerate() {
            let b = (((knot.x - min_coord) >> shift) as usize).min(radix_size - 1);
            radix_table[(prev_bucket + 1)..=b].fill(k_idx as u32);
            prev_bucket = b;
        }
        radix_table[(prev_bucket + 1)..=radix_size].fill(knots.len() as u32);

        // 5. Compute exact observed max prediction error in one monotonic streaming pass
        //    (matches `predict_pocket` identically, with zero radix lookups or divisions).
        let mut observed_max_err = 0usize;
        if num_pockets > 1 && knots.len() >= 2 {
            let last_p = num_pockets - 1;
            let mut k = 1usize;
            for (p_id, pocket) in pockets.iter().enumerate() {
                let c = pocket.min_coord;
                let pred = if c <= min_coord {
                    0
                } else if c >= max_coord {
                    last_p
                } else {
                    while k < knots.len() && knots[k].x < c {
                        k += 1;
                    }
                    let k0 = knots[k - 1];
                    let off = c - k0.x;
                    (k0.y as usize + ((off as f32) * k0.slope) as usize).min(last_p)
                };
                observed_max_err = observed_max_err.max(pred.abs_diff(p_id));
            }
        }

        Self {
            common_prefix,
            min_coord,
            max_coord,
            shift,
            radix_size,
            radix_table,
            knots,
            pockets,
            max_err: observed_max_err,
            num_keys: n,
        }
    }

    #[inline]
    pub const fn num_keys(&self) -> usize {
        self.num_keys
    }

    #[inline]
    pub fn num_pockets(&self) -> usize {
        self.pockets.len()
    }

    #[inline]
    pub const fn max_error_pockets(&self) -> usize {
        self.max_err
    }

    #[inline]
    pub fn common_prefix_len(&self) -> usize {
        self.common_prefix.len()
    }

    /// Pure index overhead in bits/key (spline knots + radix directory + common prefix,
    /// excluding the pockets themselves).
    pub fn spline_bits_per_key(&self) -> f64 {
        if self.num_keys == 0 {
            return 0.0;
        }
        let bytes = self.common_prefix.len()
            + self.radix_table.len() * 4
            + self.knots.len() * std::mem::size_of::<SplineKnot>();
        (bytes as f64 * 8.0) / (self.num_keys as f64)
    }

    /// Total memory including 64B Transport Pockets.
    pub fn total_memory_bytes(&self) -> usize {
        self.common_prefix.len()
            + self.radix_table.len() * 4
            + self.knots.len() * std::mem::size_of::<SplineKnot>()
            + self.pockets.len() * std::mem::size_of::<TransportPocket>()
    }

    #[inline(always)]
    fn strip_prefix<'a>(&self, key: &'a [u8]) -> Option<&'a [u8]> {
        let lcp = self.common_prefix.len();
        if lcp == 0 {
            return Some(key);
        }
        if key.len() < lcp {
            return None;
        }
        let (head, tail) = key.split_at(lcp);
        if head == self.common_prefix.as_slice() {
            Some(tail)
        } else {
            None
        }
    }

    /// Evaluates `F̂(coord) -> expected_pocket_id` in ~3–5 ns (`O(1)` radix lookup + linear interp).
    #[inline]
    pub fn predict_pocket(&self, coord: u64) -> usize {
        let num_p = self.pockets.len();
        if num_p <= 1 || coord <= self.min_coord {
            return 0;
        }
        if coord >= self.max_coord {
            return num_p - 1;
        }
        let b = ((coord - self.min_coord) >> self.shift) as usize;
        debug_assert!(b < self.radix_size);
        let lo = self.radix_table[b] as usize;
        let hi = self.radix_table[b + 1] as usize;

        // Narrow to knot pair `[k-1, k]` straddling `coord`.
        let mut k = lo;
        if hi - lo <= 16 {
            while k < hi && self.knots[k].x < coord {
                k += 1;
            }
        } else {
            let mut l = lo;
            let mut r = hi;
            while l < r {
                let mid = l + ((r - l) >> 1);
                if self.knots[mid].x < coord {
                    l = mid + 1;
                } else {
                    r = mid;
                }
            }
            k = l;
        }
        debug_assert!(k > 0 && k < self.knots.len());
        let k0 = self.knots[k - 1];
        let off = coord - k0.x;
        (k0.y as usize + ((off as f32) * k0.slope) as usize).min(num_p - 1)
    }

    /// Prefetches the predicted 64B Transport Pocket for `key` into L1 cache
    /// (used by the B8 16-way coroutine prefetch pipeline!).
    #[inline]
    pub fn prefetch_key(&self, key: &[u8]) -> Option<(usize, u64, u8)> {
        if self.pockets.is_empty() {
            return None;
        }
        let suffix = self.strip_prefix(key)?;
        let coord = dyadic_coord(suffix);
        if coord < self.min_coord {
            return None;
        }
        let fp = suffix_fingerprint(coord, suffix);
        let pred = self.predict_pocket(coord);
        // SAFETY: `pred < self.pockets.len()`.
        prefetch_read(unsafe { self.pockets.as_ptr().add(pred) });
        Some((pred, coord, fp))
    }

    /// Completes a point lookup given a prefetched `(pred_pocket, coord, fp)`,
    /// using `verify_key(locator)` to confirm exact key equality on fingerprint match.
    #[inline]
    pub fn probe_prefetched<F>(&self, pred: usize, coord: u64, fp: u8, verify_key: F) -> Option<u32>
    where
        F: FnMut(u32) -> bool,
    {
        self.probe_within(usize::MAX, pred, coord, fp, verify_key).flatten()
    }

    /// Like [`Self::probe_prefetched`], but gives up (`None`) after moving `steps` times to a
    /// neighbouring pocket.
    ///
    /// Only the 8 bytes after the common prefix tell pockets apart, so all keys that agree in
    /// them (`sessions/...`) share a coordinate. Among those there is nothing to steer by, and
    /// a lookup would walk past every one of their pockets.
    #[inline]
    pub(crate) fn probe_within<F>(
        &self,
        mut steps: usize,
        pred: usize,
        coord: u64,
        fp: u8,
        mut verify_key: F,
    ) -> Option<Option<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        let num_p = self.pockets.len();
        if num_p == 0 {
            return Some(None);
        }
        let mut step = || {
            let left = steps > 0;
            steps = steps.wrapping_sub(1);
            left.then_some(())
        };
        let pred = pred.min(num_p - 1);
        let mut p = pred;

        if self.pockets[p].min_coord <= coord {
            // Fast path: probe the predicted (prefetched) pocket first so exact hits
            // never touch `pockets[p + 1]` (avoids a second cache-line read on cold DRAM!).
            if let Some(loc) = probe_pocket_slot(&self.pockets[p], fp, &mut verify_key) {
                return Some(Some(loc));
            }
            while p + 1 < num_p && self.pockets[p + 1].min_coord <= coord {
                step()?;
                p += 1;
            }
        } else {
            // Over-predicted: step left to the rightmost pocket with `min_coord <= coord`.
            while p > 0 && self.pockets[p].min_coord > coord {
                step()?;
                p -= 1;
            }
            if self.pockets[p].min_coord > coord {
                return Some(None);
            }
            if let Some(loc) = probe_pocket_slot(&self.pockets[p], fp, &mut verify_key) {
                return Some(Some(loc));
            }
        }
        // `p` is the last pocket that can hold the key. Go left through those that share
        // its coordinate; `pred` has been probed.
        if p != pred
            && self.pockets[pred].min_coord <= coord
            && let Some(loc) = probe_pocket_slot(&self.pockets[p], fp, &mut verify_key)
        {
            return Some(Some(loc));
        }
        while p > 0 && self.pockets[p].min_coord == coord {
            step()?;
            p -= 1;
            if p != pred
                && let Some(loc) = probe_pocket_slot(&self.pockets[p], fp, &mut verify_key)
            {
                return Some(Some(loc));
            }
        }
        Some(None)
    }

    /// Direct point lookup `get(key)` verifying exact key match via `verify_key(locator)`.
    #[inline]
    pub fn get<F>(&self, key: &[u8], verify_key: F) -> Option<u32>
    where
        F: FnMut(u32) -> bool,
    {
        if self.pockets.is_empty() {
            return None;
        }
        let suffix = self.strip_prefix(key)?;
        let coord = dyadic_coord(suffix);
        if coord < self.min_coord {
            return None;
        }
        let fp = suffix_fingerprint(coord, suffix);
        let pred = self.predict_pocket(coord);
        self.probe_prefetched(pred, coord, fp, verify_key)
    }

    /// Returns the starting pocket index for an ordered range/prefix scan.
    #[inline]
    pub fn seek_pocket(&self, prefix: &[u8]) -> usize {
        if self.pockets.is_empty() {
            return 0;
        }
        let lcp = self.common_prefix.len();
        if prefix.len() <= lcp {
            return if prefix <= self.common_prefix.as_slice() {
                0
            } else {
                self.pockets.len()
            };
        }
        if &prefix[..lcp] < self.common_prefix.as_slice() {
            return 0;
        }
        if &prefix[..lcp] > self.common_prefix.as_slice() {
            return self.pockets.len();
        }
        let coord = dyadic_coord(&prefix[lcp..]);
        let mut p = self.predict_pocket(coord);
        while p > 0 && self.pockets[p].min_coord >= coord {
            p -= 1;
        }
        p
    }

    /// Direct slice access to contiguous 64-byte pockets for zero-merge sequential range scans.
    #[inline]
    pub fn pockets(&self) -> &[TransportPocket] {
        &self.pockets
    }

    /// Serializes this `TransportIndex` into `out` in a compact, versioned little-endian
    /// binary representation so checkpoint reload skips spline fitting and fingerprint hashing.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.common_prefix.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.common_prefix);
        out.extend_from_slice(&self.min_coord.to_le_bytes());
        out.extend_from_slice(&self.max_coord.to_le_bytes());
        out.extend_from_slice(&self.shift.to_le_bytes());
        out.extend_from_slice(&(self.radix_size as u32).to_le_bytes());
        out.extend_from_slice(&(self.max_err as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_keys as u64).to_le_bytes());
        out.extend_from_slice(&(self.radix_table.len() as u32).to_le_bytes());
        for &r in &self.radix_table {
            out.extend_from_slice(&r.to_le_bytes());
        }
        out.extend_from_slice(&(self.knots.len() as u32).to_le_bytes());
        for k in &self.knots {
            out.extend_from_slice(&k.x.to_le_bytes());
            out.extend_from_slice(&k.y.to_le_bytes());
            out.extend_from_slice(&k.slope.to_bits().to_le_bytes());
        }
        out.extend_from_slice(&(self.pockets.len() as u32).to_le_bytes());
        for p in &self.pockets {
            out.extend_from_slice(&p.fingerprints);
            for &loc in &p.locators {
                out.extend_from_slice(&loc.to_le_bytes());
            }
            for &vm in &p.version_mask {
                out.extend_from_slice(&vm.to_le_bytes());
            }
            out.extend_from_slice(&p.min_coord.to_le_bytes());
        }
    }

    /// Decodes a `TransportIndex` previously written by [`Self::encode_into`], returning
    /// `(index, bytes_consumed)`. Returns `None` on truncation or structural inconsistency.
    pub fn decode_from(buf: &[u8]) -> Option<(Self, usize)> {
        let mut c = 0usize;
        let read_u32 = |c: &mut usize| -> Option<u32> {
            let s = buf.get(*c..*c + 4)?;
            *c += 4;
            Some(u32::from_le_bytes(s.try_into().ok()?))
        };
        let read_u64 = |c: &mut usize| -> Option<u64> {
            let s = buf.get(*c..*c + 8)?;
            *c += 8;
            Some(u64::from_le_bytes(s.try_into().ok()?))
        };

        let lcp_len = read_u32(&mut c)? as usize;
        let common_prefix = buf.get(c..c.checked_add(lcp_len)?)?.to_vec();
        c += lcp_len;
        let min_coord = read_u64(&mut c)?;
        let max_coord = read_u64(&mut c)?;
        let shift = read_u32(&mut c)?;
        let radix_size = read_u32(&mut c)? as usize;
        let max_err = read_u32(&mut c)? as usize;
        let num_keys = read_u64(&mut c)? as usize;

        let radix_len = read_u32(&mut c)? as usize;
        if radix_size == 0 || !radix_size.is_power_of_two() || radix_len != radix_size + 1 {
            return None;
        }
        let radix_bytes = radix_len.checked_mul(4)?;
        let radix_slice = buf.get(c..c.checked_add(radix_bytes)?)?;
        let mut radix_table = Vec::with_capacity(radix_len);
        for chunk in radix_slice.as_chunks::<4>().0 {
            radix_table.push(u32::from_le_bytes(*chunk));
        }
        c += radix_bytes;

        let knots_len = read_u32(&mut c)? as usize;
        let knots_bytes = knots_len.checked_mul(16)?;
        let knots_slice = buf.get(c..c.checked_add(knots_bytes)?)?;
        let mut knots = Vec::with_capacity(knots_len);
        for chunk in knots_slice.as_chunks::<16>().0 {
            let x = u64::from_le_bytes(chunk[0..8].try_into().ok()?);
            let y = u32::from_le_bytes(chunk[8..12].try_into().ok()?);
            let slope = f32::from_bits(u32::from_le_bytes(chunk[12..16].try_into().ok()?));
            knots.push(SplineKnot { x, y, slope });
        }
        c += knots_bytes;

        let pockets_len = read_u32(&mut c)? as usize;
        let expected_pockets = num_keys.div_ceil(POCKET_SLOTS);
        if pockets_len != expected_pockets {
            return None;
        }
        let pockets_bytes = pockets_len.checked_mul(64)?;
        let pockets_slice = buf.get(c..c.checked_add(pockets_bytes)?)?;
        let mut pockets = Vec::with_capacity(pockets_len);
        for chunk in pockets_slice.as_chunks::<64>().0 {
            let fingerprints: [u8; POCKET_SLOTS] = chunk[0..8].try_into().ok()?;
            let mut locators = [0u32; POCKET_SLOTS];
            for (i, slot) in locators.iter_mut().enumerate() {
                *slot = u32::from_le_bytes(chunk[8 + i * 4..12 + i * 4].try_into().ok()?);
            }
            let mut version_mask = [0u16; POCKET_SLOTS];
            for (i, slot) in version_mask.iter_mut().enumerate() {
                *slot = u16::from_le_bytes(chunk[40 + i * 2..42 + i * 2].try_into().ok()?);
            }
            let min_coord = u64::from_le_bytes(chunk[56..64].try_into().ok()?);
            pockets.push(TransportPocket {
                fingerprints,
                locators,
                version_mask,
                min_coord,
            });
        }
        c += pockets_bytes;

        if pockets_len > 0 && knots.len() > 1 {
            // Sanity-check all knot y indices are in bounds.
            let max_y = (pockets_len - 1) as u32;
            if knots.iter().any(|k| k.y > max_y) {
                return None;
            }
        }
        if shift >= 64 {
            return None;
        }

        Some((
            Self {
                common_prefix,
                min_coord,
                max_coord,
                shift,
                radix_size,
                radix_table,
                knots,
                pockets,
                max_err,
                num_keys,
            },
            c,
        ))
    }
}
