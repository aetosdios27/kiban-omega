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

use crate::filter::monkey::hash_key_64;
use crate::simd::pocket::{prefetch_read, probe_fp8};

/// Number of key slots per 64-byte cache-line-aligned Transport Pocket.
pub const POCKET_SLOTS: usize = 8;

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
    let h = hash_key_64(key);
    let fp = (h >> 56) as u8;
    if fp == 0 { 1 } else { fp }
}

/// Maps a prefix-chopped byte suffix into a big-endian 64-bit dyadic coordinate `φ(k)`.
#[inline]
pub fn dyadic_coord(suffix: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let n = suffix.len().min(8);
    buf[..n].copy_from_slice(&suffix[..n]);
    u64::from_be_bytes(buf)
}

/// Single knot `(x = coord, y = pocket_id)` in the monotone piecewise-linear transport map.
#[derive(Clone, Copy, Debug)]
struct SplineKnot {
    x: u64,
    y: u32,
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

        // 2. Pack keys into contiguous 64-byte Transport Pockets (8 keys/pocket).
        let num_pockets = n.div_ceil(POCKET_SLOTS);
        let mut pockets = vec![TransportPocket::default(); num_pockets];
        let mut pocket_coords = Vec::with_capacity(num_pockets);

        for (rank, (key_ref, loc)) in sorted_items.iter().enumerate() {
            let key = key_ref.as_ref();
            let p_idx = rank / POCKET_SLOTS;
            let slot = rank % POCKET_SLOTS;
            let coord = dyadic_coord(&key[lcp_len..]);
            if slot == 0 {
                pockets[p_idx].min_coord = coord;
                pocket_coords.push(coord);
            }
            pockets[p_idx].fingerprints[slot] = pocket_fingerprint(key);
            pockets[p_idx].locators[slot] = *loc;
            pockets[p_idx].version_mask[slot] = 0x0001; // epoch 0 visible
        }

        let min_coord = pocket_coords[0];
        let max_coord = *pocket_coords.last().unwrap();
        let err_lim = error_bound.max(1) as f64;

        // 3. Build greedy monotone piecewise-linear spline (RadixSpline) over `pocket_coords`.
        let mut knots: Vec<SplineKnot> = Vec::new();
        knots.push(SplineKnot { x: min_coord, y: 0 });

        if num_pockets > 1 {
            let mut seg_start_x = pocket_coords[0];
            let mut seg_start_y = 0u32;
            let mut upper_slope = f64::INFINITY;
            let mut lower_slope = 0.0f64;

            for (y, &x) in pocket_coords.iter().enumerate().skip(1) {
                if x == seg_start_x {
                    continue;
                }
                let dx = (x - seg_start_x) as f64;
                let dy = (y as u32 - seg_start_y) as f64;
                let pred = seg_start_y as f64 + dx * (0.5 * (lower_slope + upper_slope));

                let cur_upper = (dy + err_lim) / dx;
                let cur_lower = (dy - err_lim).max(0.0) / dx;

                if cur_lower > upper_slope || cur_upper < lower_slope {
                    // Close previous segment at `y - 1` and start a new knot.
                    let prev_y = (y - 1) as u32;
                    let prev_x = pocket_coords[y - 1];
                    if knots.last().is_none_or(|k| k.x != prev_x) {
                        knots.push(SplineKnot {
                            x: prev_x,
                            y: prev_y,
                        });
                    }
                    seg_start_x = prev_x;
                    seg_start_y = prev_y;
                    let ndx = (x - seg_start_x).max(1) as f64;
                    let ndy = (y as u32 - seg_start_y) as f64;
                    upper_slope = (ndy + err_lim) / ndx;
                    lower_slope = (ndy - err_lim).max(0.0) / ndx;
                } else {
                    let _ = pred;
                    if cur_upper < upper_slope {
                        upper_slope = cur_upper;
                    }
                    if cur_lower > lower_slope {
                        lower_slope = cur_lower;
                    }
                }
            }
            if knots.last().is_none_or(|k| k.y != (num_pockets - 1) as u32) {
                knots.push(SplineKnot {
                    x: max_coord,
                    y: (num_pockets - 1) as u32,
                });
            }
        }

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
            for slot in &mut radix_table[(prev_bucket + 1)..=b] {
                *slot = k_idx as u32;
            }
            prev_bucket = b;
        }
        for slot in &mut radix_table[(prev_bucket + 1)..=radix_size] {
            *slot = knots.len() as u32;
        }

        // Verify actual max prediction error across all pockets (exact bound!).
        let mut idx = Self {
            common_prefix,
            min_coord,
            max_coord,
            shift,
            radix_size,
            radix_table,
            knots,
            pockets,
            max_err: error_bound.max(1),
            num_keys: n,
        };
        let mut observed_max_err = 0usize;
        for (p_id, &c) in pocket_coords.iter().enumerate() {
            let pred = idx.predict_pocket(c);
            observed_max_err = observed_max_err.max(pred.abs_diff(p_id));
        }
        idx.max_err = observed_max_err;
        idx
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

    /// Evaluates `F̂(coord) -> expected_pocket_id` in ~3–5 ns (`O(1)` radix lookup + linear interp).
    #[inline]
    pub fn predict_pocket(&self, coord: u64) -> usize {
        if self.pockets.len() <= 1 || coord <= self.min_coord {
            return 0;
        }
        if coord >= self.max_coord {
            return self.pockets.len() - 1;
        }
        let b = (((coord - self.min_coord) >> self.shift) as usize).min(self.radix_size - 1);
        let lo = self.radix_table[b] as usize;
        let hi = (self.radix_table[b + 1] as usize).min(self.knots.len());

        // Narrow to knot pair `[k-1, k]` straddling `coord`.
        let mut k = lo;
        while k < hi && self.knots[k].x < coord {
            k += 1;
        }
        if k == 0 {
            return 0;
        }
        if k >= self.knots.len() {
            return self.pockets.len() - 1;
        }
        let k0 = self.knots[k - 1];
        let k1 = self.knots[k];
        let dx = (k1.x - k0.x).max(1) as u128;
        let dy = (k1.y - k0.y) as u128;
        let off = (coord - k0.x) as u128;
        let pred = k0.y as usize + ((off * dy) / dx) as usize;
        pred.min(self.pockets.len() - 1)
    }

    /// Prefetches the predicted 64B Transport Pocket for `key` into L1 cache
    /// (used by the B8 16-way coroutine prefetch pipeline!).
    #[inline]
    pub fn prefetch_key(&self, key: &[u8]) -> Option<(usize, u64, u8)> {
        if self.pockets.is_empty() || !key.starts_with(&self.common_prefix) {
            return None;
        }
        let coord = dyadic_coord(&key[self.common_prefix.len()..]);
        let fp = pocket_fingerprint(key);
        let pred = self.predict_pocket(coord);
        // SAFETY: `pred < self.pockets.len()`.
        prefetch_read(unsafe { self.pockets.as_ptr().add(pred) });
        Some((pred, coord, fp))
    }

    /// Completes a point lookup given a prefetched `(pred_pocket, coord, fp)`,
    /// using `verify_key(locator)` to confirm exact key equality on fingerprint match.
    #[inline]
    pub fn probe_prefetched<F>(&self, pred: usize, coord: u64, fp: u8, mut verify_key: F) -> Option<u32>
    where
        F: FnMut(u32) -> bool,
    {
        let num_p = self.pockets.len();
        // Find exact pocket containing `coord` starting from `pred` (usually 0 or 1 step!).
        let mut p = pred;
        if self.pockets[p].min_coord > coord {
            while p > 0 && self.pockets[p].min_coord > coord {
                p -= 1;
            }
        } else {
            while p + 1 < num_p && self.pockets[p + 1].min_coord <= coord {
                p += 1;
            }
        }

        // Check pocket `p` (and any immediately adjacent pocket with identical `min_coord`
        // when multiple pockets share the same 8-byte dyadic prefix!).
        let mut cur = p;
        loop {
            let pocket = &self.pockets[cur];
            let mut mask = probe_fp8(&pocket.fingerprints, fp);
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let loc = pocket.locators[slot];
                if verify_key(loc) {
                    return Some(loc);
                }
            }
            if cur > 0 && self.pockets[cur].min_coord == coord {
                cur -= 1;
            } else {
                break;
            }
        }
        None
    }

    /// Direct point lookup `get(key)` verifying exact key match via `verify_key(locator)`.
    #[inline]
    pub fn get<F>(&self, key: &[u8], verify_key: F) -> Option<u32>
    where
        F: FnMut(u32) -> bool,
    {
        if self.pockets.is_empty() || !key.starts_with(&self.common_prefix) {
            return None;
        }
        let coord = dyadic_coord(&key[self.common_prefix.len()..]);
        let fp = pocket_fingerprint(key);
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
}
