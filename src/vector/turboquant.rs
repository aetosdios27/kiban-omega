//! TurboQuant + QJL (ICLR '26) + Extended RaBitQ (SIGMOD '25) Online Vector Index.
//!
//! Zero-codebook-training, online, provably unbiased low-bit vector quantization:
//! 1. **FWHT Random Orthogonal Rotation** (`P`, see [`RandomHadamardRotation`]) spreads energy
//!    uniformly across `d_pad` coordinates (`~ N(0, 1/d_pad)`).
//! 2. **Stage 1 (MSE-optimal `B`-bit scalar quantizer, `B ∈ {1, 2, 3, 4}`):**
//!    Quantizes rotated unit-vector coordinates using analytical Lloyd-Max Gaussian
//!    centroids scaled by `1 / sqrt(d_pad)` — zero offline training, 100% online. A product with
//!    the code is scaled by `||x|| / <x / ||x||, code>`, which makes it right on average. `x` is what
//!    is left of a vector without the index's center, and the query goes without it too: what they
//!    all have in common would only add noise to what tells them apart.
//! 3. **Stage 2 (1-bit QJL / RaBitQ Unbiased Residual Sketch, optional):**
//!    Rotates the quantization residual `r = x_rot - dequant(q)` by an independent
//!    FWHT `P_qjl`, storing `sign(P_qjl · r)` (1 bit/dim) plus exact RaBitQ scale
//!    `qjl_scale = ||r||_2^2 / ||P_qjl · r||_1` so
//!    `E[<y_rot, dequant(q)> + qjl_scale · <sign(P_qjl · r), P_qjl · y>] == <x, y>`
//!    with **zero bias**.
//! 4. **Blocks of 32 similar vectors**, which `AVX2 VPSHUFB` FastScan compares with a query at
//!    once. A vector goes to the block with the closest mean, and a full block splits into two
//!    halves, so nothing ever has to be trained or rebuilt. The means are codes in blocks of 32
//!    too: a search scans them first, and then looks into the most promising blocks only.
//! 5. **Native `O(1)` Deletes & Updates** — zero graph degradation (unlike HNSW). A block that has
//!    few vectors left gives them to others.

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::retrieval::names::Ids;
use crate::simd::pocket::prefetch_read;
use crate::simd::select::{find_at_least, guess_least};
use crate::simd::vector::{
    dot_f32, fastscan_4bit_small_lut_32, fastscan_scores_32, qjl_asymmetric_dot, sum_2bit_codes_32,
};
use crate::vector::fwht::RandomHadamardRotation;

/// Vectors in a full block.
pub(super) const LANES: usize = 32;
/// A block with fewer vectors than this is given up, unless it is the only one.
const FEWEST: usize = 8;
/// A search looks into so many blocks before it asks whether others can have anything better.
const LOOK_INTO: usize = 128;
/// How far from a block's mean its best vector can be expected, in standard deviations.
const REACH: f32 = 3.0;
/// Where a deleted vector is.
const NOWHERE: u32 = u32::MAX;

/// Analytical Lloyd-Max MSE-optimal centroids for `N(0, 1)` at 1, 2, 3, and 4 bits.
const CENTROIDS_1BIT: [f32; 2] = [-0.797_884_6, 0.797_884_6];

const CENTROIDS_2BIT: [f32; 4] = [-1.510_417_6, -0.452_780_04, 0.452_780_04, 1.510_417_6];

const CENTROIDS_3BIT: [f32; 8] = [
    -2.151_945_8,
    -1.343_909_3,
    -0.756_005_2,
    -0.245_094_2,
    0.245_094_2,
    0.756_005_2,
    1.343_909_3,
    2.151_945_8,
];

const CENTROIDS_4BIT: [f32; 16] = [
    -2.732_594,
    -2.069_016,
    -1.618_046,
    -1.256_229,
    -0.942_340,
    -0.656_758,
    -0.388_052,
    -0.128_398,
    0.128_398,
    0.388_052,
    0.656_758,
    0.942_340,
    1.256_229,
    1.618_046,
    2.069_016,
    2.732_594,
];

#[inline]
const fn centroids_for_bits(bits: usize) -> &'static [f32] {
    match bits {
        1 => &CENTROIDS_1BIT,
        2 => &CENTROIDS_2BIT,
        3 => &CENTROIDS_3BIT,
        4 => &CENTROIDS_4BIT,
        _ => panic!("TurboQuant stage1_bits must be 1, 2, 3, or 4"),
    }
}

/// How much of a unit vector is left in its code: `<x, code>`, on average.
const KEPT: [f32; 4] = [std::f32::consts::FRAC_2_PI, 0.882_518, 0.965_460, 0.990_499];

/// `x + ROUND`, for an `x` from 0 to 255, has the closest integer to `x` as its lowest byte.
/// Compilers turn that into vector instructions, unlike `round` and `as u8`.
const ROUND: f32 = 8_388_608.0;

/// Compiles a function a second time for CPUs with AVX2, and calls the one that fits.
macro_rules! with_avx2 {
    ($(#[$doc:meta])* $vis:vis fn $name:ident<const $n:ident: usize>($($arg:ident: $type:ty),*) $(-> $out:ty)? $body:block) => {
        $(#[$doc])*
        $vis fn $name<const $n: usize>($($arg: $type),*) $(-> $out)? {
            #[inline(always)]
            fn plain<const $n: usize>($($arg: $type),*) $(-> $out)? $body
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                #[target_feature(enable = "avx2")]
                fn faster<const $n: usize>($($arg: $type),*) $(-> $out)? {
                    plain::<$n>($($arg),*)
                }
                // SAFETY: AVX2 is there.
                return unsafe { faster::<$n>($($arg),*) };
            }
            plain::<$n>($($arg),*)
        }
    };
}

/// Calls a function that is generic over the bits per coordinate.
macro_rules! by_bits {
    ($bits:expr, $name:ident($($arg:expr),*)) => {
        match $bits {
            1 => $name::<1>($($arg),*),
            2 => $name::<2>($($arg),*),
            3 => $name::<3>($($arg),*),
            _ => $name::<4>($($arg),*),
        }
    };
}

/// The codes of eight coordinates from the `BITS` bytes that hold them.
#[inline(always)]
fn unpack<const BITS: usize>(bytes: [u8; BITS]) -> [usize; 8] {
    let mut all = [0; 4];
    all[..BITS].copy_from_slice(&bytes);
    let all = u32::from_le_bytes(all) as usize;
    std::array::from_fn(|i| all >> (i * BITS) & ((1 << BITS) - 1))
}

with_avx2! {
    /// Writes the code of a unit vector, and returns the product of the two.
    pub(super) fn encode<const BITS: usize>(x: &[f32], code: &mut [u8]) -> f32 {
        let centroids = centroids_for_bits(BITS);
        let up = (x.len() as f32).sqrt();
        let mut products = [0.0f32; 8];
        for (x, bytes) in x.as_chunks::<8>().0.iter().zip(code.as_chunks_mut::<BITS>().0) {
            let mut codes = [0u32; 8];
            for next in centroids.windows(2) {
                let between = 0.5 * (next[0] + next[1]);
                for (code, x) in codes.iter_mut().zip(x) {
                    *code += u32::from(x * up > between);
                }
            }
            let mut all = 0;
            for (i, code) in codes.into_iter().enumerate() {
                products[i] += x[i] * centroids[code as usize];
                all |= code << (i * BITS);
            }
            bytes.copy_from_slice(&all.to_le_bytes()[..BITS]);
        }
        products.iter().sum::<f32>() / up
    }
}

with_avx2! {
    /// Makes one lookup table for every `N` coordinates of `y`, whose codes are 4 bits together.
    /// Returns `offset` and `scale`: `offset + sum * scale` is the product of `y` and a code, if
    /// `sum` is that of the entries for the code.
    pub(super) fn tabulate<const N: usize>(y: &[f32], luts: &mut Vec<[u8; 16]>) -> (f32, f32) {
        let bits = 4 / N;
        let centroids = centroids_for_bits(bits);
        let patterns: [[f32; 16]; N] = std::array::from_fn(|i| {
            std::array::from_fn(|entry| centroids[entry >> (i * bits) & (centroids.len() - 1)])
        });
        // The centroids are symmetric, so the entries of a table go from `-largest * span` up to
        // `largest * span`, and are moved up to start at 0.
        let largest = centroids[centroids.len() - 1];
        let nibbles = y.as_chunks::<N>().0;
        let spans: Vec<f32> = nibbles.iter().map(|y| y.iter().map(|y| y.abs()).sum()).collect();
        let (mut most, mut total) = (1e-12f32, 0.0);
        for eight in spans.chunks(8) {
            let sum: f32 = eight.iter().sum();
            total += sum;
            most = most.max(sum);
        }
        // Entries of eight tables have to fit into 8 bits together, and those of all into 16, even
        // if all of them are rounded up.
        let up = ((255.0 - 8.0 * 0.5) / most).min((65_535.0 - 0.5 * nibbles.len() as f32) / total.max(1e-12))
            / (2.0 * largest);
        luts.clear();
        luts.reserve(nibbles.len());
        for (y, span) in nibbles.iter().zip(&spans) {
            let mut entries = [span * largest * up; 16];
            for (y, pattern) in y.iter().zip(&patterns) {
                let y = y * up;
                for (entry, centroid) in entries.iter_mut().zip(pattern) {
                    *entry += y * centroid;
                }
            }
            luts.push(entries.map(|entry| (entry + ROUND).to_bits() as u8));
        }
        let down = 1.0 / (y.len() as f32).sqrt();
        (-total * largest * down, down / up)
    }
}

/// The product of `y` and the code in a lane of a block.
fn product<const BITS: usize>(codes: &[u8], lane: usize, y: &[f32]) -> f32 {
    let centroids = centroids_for_bits(BITS);
    let mut products = [0.0f32; 8];
    let rows = codes.as_chunks::<LANES>().0.as_chunks::<BITS>().0;
    for (rows, y) in rows.iter().zip(y.as_chunks::<8>().0) {
        let codes = unpack::<BITS>(std::array::from_fn(|i| rows[i][lane]));
        for i in 0..8 {
            products[i] += y[i] * centroids[codes[i]];
        }
    }
    products.iter().sum::<f32>() / (y.len() as f32).sqrt()
}

/// Adds up the codes in some lanes of a block, bit `i` of `lanes` being for lane `i`.
fn sum_lanes<const BITS: usize>(codes: &[u8], lanes: u32, sums: &mut [f32]) {
    let centroids = centroids_for_bits(BITS);
    let rows = codes.as_chunks::<LANES>().0.as_chunks::<BITS>().0;
    for (rows, sums) in rows.iter().zip(sums.as_chunks_mut::<8>().0) {
        *sums = [0.0; 8];
        for lane in ones(lanes) {
            let codes = unpack::<BITS>(std::array::from_fn(|i| rows[i][lane]));
            for (sum, code) in sums.iter_mut().zip(codes) {
                *sum += centroids[code];
            }
        }
    }
}

/// What the code leaves of a unit vector.
pub(super) fn residual<const BITS: usize>(x: &[f32], code: &[u8], left: &mut [f32]) {
    let centroids = centroids_for_bits(BITS);
    let down = 1.0 / (x.len() as f32).sqrt();
    let eights = x.as_chunks::<8>().0.iter().zip(left.as_chunks_mut::<8>().0);
    for ((x, left), bytes) in eights.zip(code.as_chunks::<BITS>().0) {
        let codes = unpack::<BITS>(*bytes);
        for i in 0..8 {
            left[i] = x[i] - centroids[codes[i]] * down;
        }
    }
}

/// The places of the bits that are set.
fn ones(mut bits: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let i = bits.trailing_zeros() as usize;
        bits &= bits.wrapping_sub(1);
        (i < 32).then_some(i)
    })
}

/// Configuration for [`TurboQuantIndex`].
#[derive(Clone, Copy, Debug)]
pub struct TurboQuantConfig {
    pub dim: usize,
    /// Stage-1 scalar quantization bit-width (`1`, `2`, `3`, or `4` bits/dim).
    pub stage1_bits: u8,
    /// Whether to attach the Stage-2 1-bit QJL/RaBitQ unbiased residual sketch.
    pub enable_qjl: bool,
    /// Deterministic PRNG seed for FWHT orthogonal rotations `P` and `P_qjl`.
    pub seed: u64,
}

impl TurboQuantConfig {
    pub fn new(dim: usize, stage1_bits: u8, enable_qjl: bool) -> Self {
        assert!(
            matches!(stage1_bits, 1..=4),
            "stage1_bits must be 1, 2, 3, or 4"
        );
        Self {
            dim,
            stage1_bits,
            enable_qjl,
            seed: 0x70AB_0C0A_1234_5678,
        }
    }
}

/// Search hit returned by [`TurboQuantIndex::search`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VectorHit {
    pub id: u64,
    pub score: f32,
}

/// Prepared rotated query buffers (reusable across searches).
#[derive(Clone, Debug, Default)]
pub struct PreparedQuery {
    pub y_rot: Vec<f32>,
    pub y_qjl: Vec<f32>,
    pub luts: Vec<[u8; 16]>,
    pub lut_offset: f32,
    pub lut_scale: f32,
    /// The query's product with the center of the index.
    pub base: f32,
}

/// The best `pool` of the vectors looked at so far, and up to as many again that no longer are.
struct Best {
    pool: usize,
    k: usize,
    found: Vec<(usize, f32)>,
    /// Vectors with this score or less are not among the best `pool`, ..
    min: f32,
    /// .. and those with less than this not among the best `k`.
    bar: f32,
}

impl Best {
    fn new(k: usize, pool: usize) -> Self {
        let found = Vec::with_capacity(pool * 2 + 64);
        Self { pool, k, found, min: f32::NEG_INFINITY, bar: f32::NEG_INFINITY }
    }

    fn cut(&mut self) {
        let best_first = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1);
        if self.found.len() >= self.pool {
            self.min = self.found.select_nth_unstable_by(self.pool - 1, best_first).1.1;
            self.found.truncate(self.pool);
        }
        if self.found.len() >= self.k {
            self.bar = self.found.select_nth_unstable_by(self.k - 1, best_first).1.1;
        }
    }

    fn cut_if_long(&mut self) {
        if self.found.len() >= self.pool * 2 + 32 {
            self.cut();
        }
    }
}

/// What turns the products with 32 codes into those with their vectors.
#[derive(Clone, Copy, Debug)]
struct Factors {
    times: [f32; LANES],
    plus: [f32; LANES],
}

impl Factors {
    const NONE: Self = Self { times: [0.0; LANES], plus: [0.0; LANES] };

    fn get(&self, lane: usize) -> [f32; 2] {
        [self.times[lane], self.plus[lane]]
    }

    fn set(&mut self, lane: usize, [times, plus]: [f32; 2]) {
        (self.times[lane], self.plus[lane]) = (times, plus);
    }
}

/// Up to 32 vectors that are compared with a query at once, similar ones if possible.
#[derive(Clone, Debug)]
struct Block {
    /// The codes, transposed: byte `i` of the one in lane `l` is at `i * 32 + l`. Eight
    /// coordinates take as many bytes as a coordinate has bits, the first ones the lowest bits.
    codes: Box<[u8]>,
    /// The vectors have the first lanes.
    len: usize,
    slots: [u32; LANES],
    factors: Factors,
}

impl Block {
    fn new(bytes: usize) -> Self {
        Self {
            codes: vec![0; bytes].into_boxed_slice(),
            len: 0,
            slots: [0; LANES],
            factors: Factors::NONE,
        }
    }

    /// The lanes in use, as bits.
    fn lanes(&self) -> u32 {
        ((1u64 << self.len) - 1) as u32
    }
}

pub(super) fn write_lane(codes: &mut [u8], lane: usize, code: &[u8]) {
    for (row, byte) in codes.as_chunks_mut::<LANES>().0.iter_mut().zip(code) {
        row[lane] = *byte;
    }
}

fn read_lane(codes: &[u8], lane: usize) -> Vec<u8> {
    codes.as_chunks::<LANES>().0.iter().map(|row| row[lane]).collect()
}

/// The means of 32 blocks.
#[derive(Clone, Debug)]
struct Means {
    /// The codes of their directions, like those in a [`Block`].
    codes: Box<[u8]>,
    /// What makes them products with the mean's direction.
    directions: Factors,
    /// What makes them what can be expected of the vector that is the best one of the block for a
    /// query in the direction of the mean, ..
    best: Factors,
    /// .. and the standard deviation of that.
    spreads: [f32; LANES],
}

/// Online, zero-training TurboQuant + QJL + Extended RaBitQ vector index.
#[derive(Clone, Debug)]
pub struct TurboQuantIndex {
    cfg: TurboQuantConfig,
    /// Subtracted from vectors and queries.
    center: Vec<f32>,
    rot_s1: RandomHadamardRotation,
    rot_qjl: RandomHadamardRotation,
    d_pad: usize,
    qjl_words: usize,
    /// External `id` per internal slot.
    slot_ids: Ids,
    /// Where the vector of a slot is, `block * 32 + lane`, or [`NOWHERE`].
    places: Vec<u32>,
    /// `||x||_2` per slot, without the center (Stage-1 quantizes the unit vector `x / ||x||_2`).
    norms: Vec<f32>,
    /// Stage-2 exact RaBitQ scale `||r||_2^2 / ||P_qjl · r||_1` per slot (0 if `!enable_qjl`).
    qjl_scales: Vec<f32>,
    /// Flat Stage-2 packed 1-bit sign sketches (`slot * qjl_words .. (slot + 1) * qjl_words`).
    qjl_bits: Vec<u64>,
    /// None is empty.
    blocks: Vec<Block>,
    /// One for every 32 blocks.
    means: Vec<Means>,
    /// The slots of the ids that are not their own slot.
    id_to_slot: HashMap<u64, usize>,
    live_count: usize,
}

impl TurboQuantIndex {
    pub fn new(cfg: TurboQuantConfig) -> Self {
        Self::with_center(cfg, vec![0.0; cfg.dim])
    }

    /// An index for vectors around `center`, the closer the better. Scores stay what they are.
    pub fn with_center(cfg: TurboQuantConfig, center: Vec<f32>) -> Self {
        assert_eq!(center.len(), cfg.dim, "center dimension mismatch");
        // A complete packed group needs up to eight coordinates. Preserve the
        // input dimension while padding both rotations to the same group size.
        let rot_s1 = RandomHadamardRotation::with_min_padding(cfg.dim, cfg.seed, 8);
        let rot_qjl = RandomHadamardRotation::with_min_padding(cfg.dim, cfg.seed ^ 0xA5A5_5A5A_F0F0_0F0F, 8);
        let d_pad = rot_s1.padded_dim();
        let qjl_words = d_pad.div_ceil(64);
        Self {
            cfg,
            center,
            rot_s1,
            rot_qjl,
            d_pad,
            qjl_words,
            slot_ids: Ids::default(),
            places: Vec::new(),
            norms: Vec::new(),
            qjl_scales: Vec::new(),
            qjl_bits: Vec::new(),
            blocks: Vec::new(),
            means: Vec::new(),
            id_to_slot: HashMap::new(),
            live_count: 0,
        }
    }

    /// Number of groups of similar vectors that a search chooses from.
    #[inline]
    pub fn ivf_cluster_count(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn config(&self) -> TurboQuantConfig {
        self.cfg
    }

    #[inline]
    pub fn center(&self) -> &[f32] {
        &self.center
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.cfg.dim
    }

    /// Total allocated dense slot capacity (including tombstoned slots).
    #[inline]
    pub fn slot_len(&self) -> usize {
        self.slot_ids.len()
    }

    fn bits(&self) -> usize {
        self.cfg.stage1_bits as usize
    }

    /// Bytes of a code.
    fn code_bytes(&self) -> usize {
        self.d_pad / 8 * self.bits()
    }

    /// Bytes per vector for its code, its sketch and their factors. [`Self::memory_bytes`] has the
    /// rest as well.
    pub fn quantized_bytes_per_vector(&self) -> f64 {
        let qjl_bytes = if self.cfg.enable_qjl {
            self.qjl_words * 8 + 4
        } else {
            0
        };
        (self.code_bytes() + qjl_bytes + 4 + 8) as f64 // +4 for f32 norm, +8 for its factors
    }

    /// Total heap bytes consumed by quantized vectors + metadata, without the `HashMap`.
    pub fn memory_bytes(&self) -> usize {
        let block = self.code_bytes() * LANES;
        self.blocks.len() * (block + size_of::<Block>())
            + self.means.len() * (block + size_of::<Means>())
            + self.qjl_bits.len() * 8
            + self.norms.len() * 4
            + self.qjl_scales.len() * 4
            + self.slot_ids.ram_bytes()
            + self.places.len() * 4
    }

    fn slot_of(&self, id: u64) -> Option<usize> {
        let own = usize::try_from(id).ok().filter(|&slot| slot < self.slot_ids.len() && self.slot_ids.at(slot) == id);
        own.or_else(|| self.id_to_slot.get(&id).copied())
    }

    /// Online insert or update for `id`. A vector that is not finite is never found.
    pub fn upsert(&mut self, id: u64, vec: &[f32]) {
        assert_eq!(vec.len(), self.cfg.dim, "embedding dimension mismatch");
        let slot = self.slot_of(id).unwrap_or_else(|| {
            let slot = self.slot_ids.len();
            if id != slot as u64 {
                self.id_to_slot.insert(id, slot);
            }
            self.slot_ids.push(id);
            self.places.push(NOWHERE);
            self.norms.push(0.0);
            self.qjl_scales.push(0.0);
            if self.cfg.enable_qjl {
                self.qjl_bits.resize(self.slot_ids.len() * self.qjl_words, 0);
            }
            slot
        });
        self.take_out(slot);
        let mut x = PreparedQuery::default();
        let mut code = vec![0; self.code_bytes()];
        if let Some(factors) = self.encode_slot(slot, vec, &mut x.y_rot, &mut code) {
            self.tabulate(&mut x);
            self.put(slot, &code, factors, &x);
        }
    }

    /// Native `O(1)` delete (zero graph degradation).
    pub fn delete(&mut self, id: u64) -> bool {
        self.slot_of(id).is_some_and(|slot| self.take_out(slot))
    }

    /// The ids of the vectors that are compared together with that of `id`, itself among them.
    pub(crate) fn next_to(&self, id: u64) -> impl Iterator<Item = u64> {
        let place = self.slot_of(id).map(|slot| self.places[slot]).filter(|&p| p != NOWHERE);
        let block = place.map(|place| &self.blocks[place as usize / LANES]);
        block.into_iter().flat_map(|b| &b.slots[..b.len]).map(|&slot| self.slot_ids.at(slot as usize))
    }

    /// Without the center.
    fn centered(&self, vec: &[f32]) -> Vec<f32> {
        vec.iter().zip(&self.center).map(|(x, center)| x - center).collect()
    }

    /// Keeps what a vector needs besides a place. Its rotated direction goes to `x`, the code of
    /// that to `code`, and the result is what turns products with the code into scores.
    fn encode_slot(&mut self, slot: usize, vec: &[f32], x: &mut Vec<f32>, code: &mut [u8]) -> Option<[f32; 2]> {
        let vec = self.centered(vec);
        let (norm, plus) = (dot_f32(&vec, &vec).sqrt(), dot_f32(&vec, &self.center));
        if !norm.is_finite() || !plus.is_finite() {
            return None;
        }
        self.norms[slot] = norm;
        x.clear();
        x.resize(self.d_pad, 0.0);
        if norm > 1e-12 {
            self.rot_s1.rotate_into(&vec, x);
            let inv_norm = 1.0 / norm;
            for x in x.iter_mut() {
                *x *= inv_norm;
            }
        }
        let kept = by_bits!(self.bits(), encode(x, code));
        if self.cfg.enable_qjl {
            self.sketch(slot, x, code);
        }
        Some([if kept > 0.0 { norm / kept } else { 0.0 }, plus])
    }

    /// Stage 2: 1-bit QJL / RaBitQ residual sketch in original space rotated by `P_qjl`.
    fn sketch(&mut self, slot: usize, x: &[f32], code: &[u8]) {
        let mut left = vec![0.0f32; self.d_pad];
        by_bits!(self.bits(), residual(x, code, &mut left));
        for left in &mut left {
            *left *= self.norms[slot];
        }
        let mut rotated = vec![0.0f32; self.d_pad];
        self.rot_s1.inverse_rotate_into(&left, &mut rotated);
        // All of the padded residual, so that its product with the padded query stays the same.
        self.rot_qjl.rotate_in_place(&mut rotated);
        let square = dot_f32(&rotated, &rotated);
        let l1: f32 = rotated.iter().map(|v| v.abs()).sum();
        // Exact RaBitQ/QJL unbiased scale: ||r||_2^2 / ||r_qjl||_1
        self.qjl_scales[slot] = if l1 > 1e-12 { square / l1 } else { 0.0 };
        let words = &mut self.qjl_bits[slot * self.qjl_words..(slot + 1) * self.qjl_words];
        for (word, rotated) in words.iter_mut().zip(rotated.chunks(64)) {
            *word = rotated.iter().rev().fold(0, |word, &v| word << 1 | u64::from(v >= 0.0));
        }
    }

    /// Makes the lookup tables for `y.y_rot`. There are none for 3 bits.
    fn tabulate(&self, y: &mut PreparedQuery) {
        (y.lut_offset, y.lut_scale) = match self.bits() {
            1 => tabulate::<4>(&y.y_rot, &mut y.luts),
            2 => tabulate::<2>(&y.y_rot, &mut y.luts),
            4 => tabulate::<1>(&y.y_rot, &mut y.luts),
            _ => (0.0, 1.0),
        };
    }

    /// The products of `y` with all 32 codes of a block, after `factors`. Returns which of them are
    /// above `min`, also for lanes that are not in use. `next` is what this will be called with.
    #[inline]
    fn products(
        &self,
        codes: &[u8],
        next: &[u8],
        y: &PreparedQuery,
        factors: &Factors,
        min: f32,
        out: &mut [f32; LANES],
    ) -> u32 {
        if self.bits() == 3 {
            let mut above = 0;
            for (lane, out) in out.iter_mut().enumerate() {
                *out = product::<3>(codes, lane, &y.y_rot) * factors.times[lane] + factors.plus[lane];
                above |= u32::from(*out > min) << lane;
            }
            return above;
        }
        let mut sums = [0; LANES];
        fastscan_4bit_small_lut_32(codes, next, &y.luts, &mut sums);
        fastscan_scores_32(&sums, [y.lut_offset, y.lut_scale], [&factors.times, &factors.plus], min, out)
    }

    /// Adds up the codes in some lanes, not yet divided by `sqrt(d_pad)`.
    fn sum(&self, codes: &[u8], lanes: u32, sums: &mut Vec<f32>) {
        sums.resize(self.d_pad, 0.0);
        if self.bits() == 2 {
            sum_2bit_codes_32(codes, lanes, [CENTROIDS_2BIT[2], CENTROIDS_2BIT[3]], sums);
        } else {
            by_bits!(self.bits(), sum_lanes(codes, lanes, sums));
        }
    }

    /// Gives a vector a place in the block whose mean has the direction closest to that of `x`.
    fn put(&mut self, slot: usize, code: &[u8], factors: [f32; 2], x: &PreparedQuery) {
        let mut to = self.nearest(x).unwrap_or_else(|| self.push_block());
        if self.blocks[to].len == LANES {
            let other = self.split(to);
            if self.closeness(other, x) > self.closeness(to, x) {
                to = other;
            }
        }
        let block = &mut self.blocks[to];
        let lane = block.len;
        write_lane(&mut block.codes, lane, code);
        block.slots[lane] = slot as u32;
        block.factors.set(lane, factors);
        block.len += 1;
        self.places[slot] = (to * LANES + lane) as u32;
        self.live_count += 1;
        self.update_mean(to);
    }

    fn nearest(&self, x: &PreparedQuery) -> Option<usize> {
        let mut nearest = (f32::NEG_INFINITY, None);
        let mut scores = [0.0; LANES];
        for (i, means) in self.means.iter().enumerate() {
            let next = self.means.get(i + 1).map_or(&means.codes, |next| &next.codes);
            let first = i * LANES;
            let used = u32::MAX >> (LANES - (self.blocks.len() - first).min(LANES));
            let above = self.products(&means.codes, next, x, &means.directions, nearest.0, &mut scores);
            for lane in ones(above & used) {
                if scores[lane] > nearest.0 {
                    nearest = (scores[lane], Some(first + lane));
                }
            }
        }
        // Without a direction it does not matter where.
        nearest.1.or((!self.blocks.is_empty()).then_some(0))
    }

    /// What `nearest` compares.
    fn closeness(&self, block: usize, x: &PreparedQuery) -> f32 {
        let (means, lane) = (&self.means[block / LANES], block % LANES);
        by_bits!(self.bits(), product(&means.codes, lane, &x.y_rot)) * means.directions.times[lane]
    }

    fn push_block(&mut self) -> usize {
        let bytes = self.code_bytes() * LANES;
        if self.blocks.len().is_multiple_of(LANES) {
            self.means.push(Means {
                codes: vec![0; bytes].into_boxed_slice(),
                directions: Factors::NONE,
                best: Factors::NONE,
                spreads: [0.0; LANES],
            });
        }
        self.blocks.push(Block::new(bytes));
        self.blocks.len() - 1
    }

    /// Works out the mean of a block after its vectors changed.
    fn update_mean(&mut self, b: usize) {
        let block = &self.blocks[b];
        let (n, d) = (block.len as f32, self.d_pad as f32);
        let mut mean = Vec::new();
        self.sum(&block.codes, block.lanes(), &mut mean);
        let square = dot_f32(&mean, &mean) / d;
        // A code is `kept` of its vector plus noise. The noise of different codes does not add up,
        // so this is the square of the sum of the vectors themselves, over that of their number.
        let kept = KEPT[self.bits() - 1];
        let r2 = (n + (square - n * kept) / (kept * kept)) / (n * n);
        let r2 = r2.clamp(1e-6, 1.0);
        let inv = 1.0 / (square * d).sqrt().max(1e-12);
        for x in &mut mean {
            *x *= inv;
        }
        let mut code = vec![0; self.code_bytes()];
        let left = by_bits!(self.bits(), encode(&mean, &mut code));
        // Turns a product with the code into the one with the mean of the unit vectors.
        let size = if left > 0.0 { square.sqrt() / (kept * n * left) } else { 0.0 };
        // Independent upper bounds on a block's best vector: the longest residual gives the largest
        // directional term and spread, and the largest `plus` gives the largest center-alignment
        // term. Picking a single vector under-estimates blocks where residual length and `plus`
        // trade off (as on unit spheres around a non-zero center).
        let lanes = (0..block.len).map(|lane| block.factors.get(lane));
        let longest = kept * lanes.clone().map(|[times, _]| times).fold(0.0f32, f32::max);
        let plus = lanes.map(|[_, plus]| plus).fold(f32::NEG_INFINITY, f32::max);

        let (means, lane) = (&mut self.means[b / LANES], b % LANES);
        write_lane(&mut means.codes, lane, &code);
        means.directions.times[lane] = size / r2.sqrt();
        means.best.set(lane, [longest * size, plus]);
        means.spreads[lane] = longest * ((1.0 - r2) / d).sqrt();
    }

    /// Moves half of the vectors of a full block to a new one, and returns that. The halves are as
    /// different as a few rounds of balanced 2-means can make them.
    fn split(&mut self, b: usize) -> usize {
        let codes = &self.blocks[b].codes;
        let mut lean = PreparedQuery::default();
        let mut scores = [0.0f32; LANES];
        let mut order: [usize; LANES] = std::array::from_fn(|lane| lane);
        let as_is = Factors { times: [1.0; LANES], plus: [0.0; LANES] };
        // Puts the lanes in order of their products with `lean`.
        let mut sort = |lean: &mut PreparedQuery| {
            self.tabulate(lean);
            self.products(codes, codes, lean, &as_is, 0.0, &mut scores);
            order.sort_unstable_by(|&i, &j| scores[i].total_cmp(&scores[j]).then(i.cmp(&j)));
            order
        };
        // One end is the vector farthest from the mean, the other the one farthest from that.
        self.sum(codes, u32::MAX, &mut lean.y_rot);
        let mut low = 1 << sort(&mut lean)[0];
        self.sum(codes, low, &mut lean.y_rot);
        let mut high = 1 << sort(&mut lean)[0];
        let mut other = Vec::new();
        for _ in 0..4 {
            self.sum(codes, high, &mut lean.y_rot);
            self.sum(codes, low, &mut other);
            let [up, down] = [&lean.y_rot, &other].map(|x| 1.0 / dot_f32(x, x).sqrt().max(1e-12));
            for (x, other) in lean.y_rot.iter_mut().zip(&other) {
                *x = *x * up - other * down;
            }
            let order = sort(&mut lean);
            let before = high;
            [low, high] = [&order[..LANES / 2], &order[LANES / 2..]]
                .map(|half| half.iter().fold(0, |all, &lane| all | 1 << lane));
            if high == before {
                break;
            }
        }

        let new = self.push_block();
        let [old_block, new_block] = self.blocks.get_disjoint_mut([b, new]).unwrap();
        let (stay, go) = (ones(low), ones(high));
        let halves: [(usize, usize); LANES / 2] = {
            let mut both = stay.zip(go);
            std::array::from_fn(|_| both.next().unwrap())
        };
        let rows = old_block.codes.as_chunks_mut::<LANES>().0.iter_mut();
        for (old, new) in rows.zip(new_block.codes.as_chunks_mut::<LANES>().0) {
            let from = *old;
            for (i, &(stays, goes)) in halves.iter().enumerate() {
                (old[i], new[i]) = (from[stays], from[goes]);
            }
        }
        let (slots, factors) = (old_block.slots, old_block.factors);
        for (i, &(stays, goes)) in halves.iter().enumerate() {
            for (block, at, lane) in [(&mut *old_block, b, stays), (&mut *new_block, new, goes)] {
                block.slots[i] = slots[lane];
                block.factors.set(i, factors.get(lane));
                self.places[slots[lane] as usize] = (at * LANES + i) as u32;
            }
        }
        (old_block.len, new_block.len) = (LANES / 2, LANES / 2);
        self.update_mean(b);
        self.update_mean(new);
        new
    }

    /// Whether the vector had a place.
    fn take_out(&mut self, slot: usize) -> bool {
        let place = std::mem::replace(&mut self.places[slot], NOWHERE);
        if place == NOWHERE {
            return false;
        }
        self.live_count -= 1;
        let (b, lane) = (place as usize / LANES, place as usize % LANES);
        let block = &mut self.blocks[b];
        block.len -= 1;
        let last = block.len;
        if lane != last {
            for row in block.codes.as_chunks_mut::<LANES>().0 {
                row[lane] = row[last];
            }
            block.slots[lane] = block.slots[last];
            block.factors.set(lane, block.factors.get(last));
            self.places[block.slots[lane] as usize] = place;
        }
        if last >= FEWEST || (self.blocks.len() == 1 && last > 0) {
            self.update_mean(b);
            return true;
        }
        // The few that are left move to other blocks.
        let block = self.remove_block(b);
        for lane in 0..block.len {
            let mut x = PreparedQuery::default();
            self.sum(&block.codes, 1 << lane, &mut x.y_rot);
            self.tabulate(&mut x);
            self.live_count -= 1;
            self.put(block.slots[lane] as usize, &read_lane(&block.codes, lane), block.factors.get(lane), &x);
        }
        true
    }

    /// The last block gets the place of the one that is removed.
    fn remove_block(&mut self, b: usize) -> Block {
        let block = self.blocks.swap_remove(b);
        let last = self.blocks.len();
        if b != last {
            for (lane, &slot) in self.blocks[b].slots[..self.blocks[b].len].iter().enumerate() {
                self.places[slot as usize] = (b * LANES + lane) as u32;
            }
            let from = &self.means[last / LANES];
            let (code, lane) = (read_lane(&from.codes, last % LANES), last % LANES);
            let (direction, best, spread) = (from.directions.get(lane), from.best.get(lane), from.spreads[lane]);
            let (to, lane) = (&mut self.means[b / LANES], b % LANES);
            write_lane(&mut to.codes, lane, &code);
            to.directions.set(lane, direction);
            to.best.set(lane, best);
            to.spreads[lane] = spread;
        }
        self.means.truncate(last.div_ceil(LANES));
        block
    }

    /// Prepares query rotations and `VPSHUFB` 4-bit FastScan lookup tables once per query.
    pub fn prepare_query(&self, query: &[f32]) -> PreparedQuery {
        let mut pq = PreparedQuery::default();
        self.prepare_query_into(query, &mut pq);
        pq
    }

    /// Prepares query rotations and `VPSHUFB` 4-bit FastScan lookup tables into an existing
    /// [`PreparedQuery`] buffer, avoiding per-query intermediate allocations.
    pub fn prepare_query_into(&self, query: &[f32], pq: &mut PreparedQuery) {
        let query = self.prepare_stage1(query, pq);
        if self.cfg.enable_qjl {
            pq.y_qjl.resize(self.d_pad, 0.0);
            self.rot_qjl.rotate_into(&query, &mut pq.y_qjl);
        }
    }

    /// The same without what the sketches need. Returns the query without the center.
    fn prepare_stage1(&self, query: &[f32], pq: &mut PreparedQuery) -> Vec<f32> {
        assert_eq!(query.len(), self.cfg.dim, "query dimension mismatch");
        pq.base = dot_f32(query, &self.center);
        let query = self.centered(query);
        pq.y_qjl.clear();
        pq.y_rot.resize(self.d_pad, 0.0);
        self.rot_s1.rotate_into(&query, &mut pq.y_rot);
        self.tabulate(pq);
        query
    }

    /// Where a slot's vector is.
    fn place(&self, slot: usize) -> Option<(&Block, usize)> {
        let place = self.places[slot];
        (place != NOWHERE).then(|| (&self.blocks[place as usize / LANES], place as usize % LANES))
    }

    /// Exact float Stage-1 inner product for a single slot (used for QJL reranking & bias
    /// evaluation). The sketch corrects what is missing in the code, so without one the estimate
    /// is scaled to be right on average.
    fn stage1_exact_slot(&self, slot: usize, pq: &PreparedQuery) -> f32 {
        let Some((block, lane)) = self.place(slot) else {
            return 0.0;
        };
        let [times, plus] = block.factors.get(lane);
        let times = if self.cfg.enable_qjl { self.norms[slot] } else { times };
        by_bits!(self.bits(), product(&block.codes, lane, &pq.y_rot)) * times + plus + pq.base
    }

    /// Computes only the Stage-2 QJL residual correction `qjl_scale * <sign(P_qjl r), P_qjl y>`
    /// for a dense `slot` (returns `0.0` if QJL is disabled or the slot is tombstoned).
    #[inline]
    pub fn qjl_correction_slot(&self, slot: usize, pq: &PreparedQuery) -> f32 {
        if !self.cfg.enable_qjl || self.places[slot] == NOWHERE {
            return 0.0;
        }
        let bits = &self.qjl_bits[slot * self.qjl_words..(slot + 1) * self.qjl_words];
        self.qjl_scales[slot] * qjl_asymmetric_dot(bits, &pq.y_qjl)
    }

    /// Computes the full unbiased TurboQuant + QJL inner-product estimate for a dense `slot`
    /// without a `HashMap` lookup. Returns `0.0` for tombstoned slots.
    #[inline]
    pub fn estimate_inner_product_slot(&self, slot: usize, pq: &PreparedQuery) -> f32 {
        self.stage1_exact_slot(slot, pq) + self.qjl_correction_slot(slot, pq)
    }

    /// Computes the full unbiased TurboQuant + QJL inner-product estimate for a given `id`.
    pub fn estimate_inner_product(&self, id: u64, pq: &PreparedQuery) -> Option<f32> {
        let slot = self.slot_of(id)?;
        self.place(slot)?;
        Some(self.estimate_inner_product_slot(slot, pq))
    }

    /// Batch Stage-1 inner-product estimation for every dense slot in `0..self.slot_len()`.
    /// Tombstoned slots are written as `0.0`.
    pub fn score_all_stage1_prepared(&self, pq: &PreparedQuery) -> Vec<f32> {
        let mut all = vec![0.0f32; self.slot_ids.len()];
        let mut scores = [0.0; LANES];
        for (b, block) in self.blocks.iter().enumerate() {
            let next = self.blocks.get(b + 1).map_or(&block.codes, |next| &next.codes);
            let mut factors = block.factors;
            let slots = &block.slots[..block.len];
            if self.cfg.enable_qjl {
                for (times, &slot) in factors.times.iter_mut().zip(slots) {
                    *times = self.norms[slot as usize];
                }
            }
            self.products(&block.codes, next, pq, &factors, f32::INFINITY, &mut scores);
            for (&slot, score) in slots.iter().zip(scores) {
                all[slot as usize] = score + pq.base;
            }
        }
        all
    }

    /// Batch inner-product estimation for every dense slot in `0..self.slot_len()`,
    /// combining AVX2 `VPSHUFB` 32-vector FastScan (Stage 1) with AVX2 1-bit QJL residual
    /// correction (Stage 2, when enabled) with zero `HashMap` lookups.
    pub fn score_all_prepared(&self, pq: &PreparedQuery) -> Vec<f32> {
        let mut all = self.score_all_stage1_prepared(pq);
        if self.cfg.enable_qjl {
            for (slot, score) in all.iter_mut().enumerate() {
                *score += self.qjl_correction_slot(slot, pq);
            }
        }
        all
    }

    /// Top-`k` inner-product search: AVX2 `VPSHUFB` FastScan Stage-1 over the most promising blocks
    /// + Stage-2 unbiased QJL reranking over the top `rerank_k` candidates.
    pub fn search(&self, query: &[f32], k: usize, rerank_k: usize) -> Vec<VectorHit> {
        self.search_with_nprobe(query, k, rerank_k, 0)
    }

    /// Top-`k` Stage-1 candidate search, skipping Stage-2 QJL reranking when the caller immediately
    /// rescores candidates in exact `f16`/`f32` precision.
    pub fn search_stage1(&self, query: &[f32], k: usize) -> Vec<VectorHit> {
        let mut hits: Vec<VectorHit> = self.candidates(query, k, k, None).collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits
    }

    /// The best `pool` by their codes, in no particular order, for a caller who picks the `k` that
    /// are really the best.
    pub(crate) fn candidates(
        &self,
        query: &[f32],
        k: usize,
        pool: usize,
        among: Option<&dyn Fn(u64) -> bool>,
    ) -> impl Iterator<Item = VectorHit> {
        let mut pq = PreparedQuery::default();
        self.prepare_stage1(query, &mut pq);
        let best = self.scan(&pq, k, pool, 0, among);
        best.into_iter().map(move |(slot, score)| VectorHit { id: self.slot_ids.at(slot), score: score + pq.base })
    }

    /// Top-`k` inner-product search that looks into exactly `nprobe` blocks, or as many as seem to
    /// be worth it if that is 0.
    pub fn search_with_nprobe(
        &self,
        query: &[f32],
        k: usize,
        rerank_k: usize,
        nprobe: usize,
    ) -> Vec<VectorHit> {
        let pq = self.prepare_query(query);
        let cand_k = if self.cfg.enable_qjl { rerank_k.max(k) } else { k };
        let mut results: Vec<VectorHit> = self
            .scan(&pq, k, cand_k, nprobe, None)
            .into_iter()
            .map(|(slot, score)| {
                // Stage-2 unbiased QJL residual correction on top candidates
                let score = if self.cfg.enable_qjl {
                    self.estimate_inner_product_slot(slot, &pq)
                } else {
                    score + pq.base
                };
                VectorHit { id: self.slot_ids.at(slot), score }
            })
            .collect();
        results.sort_by(|a, b| b.score.total_cmp(&a.score));
        results.truncate(k);
        results
    }

    /// The `pool` slots with the best Stage-1 scores, without `y.base`, in no particular order. It
    /// looks into more blocks as long as those could have one of the best `k`.
    fn scan(
        &self,
        y: &PreparedQuery,
        k: usize,
        pool: usize,
        nprobe: usize,
        among: Option<&dyn Fn(u64) -> bool>,
    ) -> Vec<(usize, f32)> {
        if k == 0 || self.live_count == 0 {
            return Vec::new();
        }
        let mut best = Best::new(k.min(self.live_count), pool.max(k).min(self.live_count));
        let first = if nprobe > 0 { nprobe } else { LOOK_INTO };
        if self.blocks.len() <= first {
            let all: Vec<u32> = (0..self.blocks.len() as u32).collect();
            self.look_into(&all, y, None, among, &mut best);
        } else {
            let ranks = self.ranks(y);
            let by_rank = |a: &u32, b: &u32| -> Ordering {
                ranks[*b as usize].total_cmp(&ranks[*a as usize]).then(a.cmp(b))
            };
            let mut order = Vec::new();
            find_at_least(&ranks, guess_least(&ranks, first), None, &mut order);
            if order.len() < first {
                order.clear();
                order.extend(0..self.blocks.len() as u32);
            }
            order.select_nth_unstable_by(first - 1, by_rank);
            order.truncate(first);
            sort_by_rank(&mut order, &ranks);
            self.look_into(&order, y, None, among, &mut best);
            if nprobe == 0 {
                // Whatever else could have one of the best.
                best.cut();
                let last = order[first - 1];
                order.clear();
                find_at_least(&ranks, best.bar, None, &mut order);
                order.retain(|b| by_rank(b, &last).is_gt());
                sort_by_rank(&mut order, &ranks);
                self.look_into(&order, y, Some(&ranks), among, &mut best);
            }
        }
        best.cut();
        best.found
    }

    /// For every block, the best product with `y` that can be expected in it.
    fn ranks(&self, y: &PreparedQuery) -> Vec<f32> {
        let reach = REACH * dot_f32(&y.y_rot, &y.y_rot).sqrt();
        let mut ranks = vec![0.0; self.means.len() * LANES];
        for (i, ranks) in ranks.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
            let means = &self.means[i];
            let next = self.means.get(i + 1).map_or(&means.codes, |next| &next.codes);
            self.products(&means.codes, next, y, &means.best, f32::INFINITY, ranks);
            for (rank, spread) in ranks.iter_mut().zip(&means.spreads) {
                *rank += spread * reach;
            }
        }
        ranks.truncate(self.blocks.len());
        ranks
    }

    /// Adds what some blocks have that counts to `best`. With `ranks`, which have to be descending
    /// then, it stops where they are lower than what is needed.
    fn look_into(
        &self,
        blocks: &[u32],
        y: &PreparedQuery,
        ranks: Option<&[f32]>,
        among: Option<&dyn Fn(u64) -> bool>,
        best: &mut Best,
    ) {
        let mut scores = [0.0; LANES];
        for (i, &b) in blocks.iter().enumerate() {
            if ranks.is_some_and(|ranks| ranks[b as usize] < best.bar) {
                break;
            }
            if let Some(&soon) = blocks.get(i + 2) {
                let soon = &self.blocks[soon as usize];
                prefetch_read(&raw const soon.codes);
                for part in [&soon.factors.times, &soon.factors.plus] {
                    prefetch_read(&raw const part[0]);
                    prefetch_read(&raw const part[16]);
                }
            }
            let block = &self.blocks[b as usize];
            let next = blocks.get(i + 1).map_or(&block.codes, |&next| &self.blocks[next as usize].codes);
            let above = self.products(&block.codes, next, y, &block.factors, best.min, &mut scores);
            // After the first few blocks hardly any vector is still good enough.
            for lane in ones(above & block.lanes()) {
                let slot = block.slots[lane] as usize;
                if among.is_none_or(|among| among(self.slot_ids.at(slot))) {
                    best.found.push((slot, scores[lane]));
                }
            }
            best.cut_if_long();
        }
    }
}

/// Puts the blocks with the highest rank first, and those with the same one in order.
fn sort_by_rank(blocks: &mut [u32], ranks: &[f32]) {
    // As numbers, which are compared without a look at `ranks`.
    let key = |&b: &u32| {
        let bits = ranks[b as usize].to_bits();
        // Like in `total_cmp`, but the other way around.
        let rank = if bits >> 31 == 0 { !bits ^ (1 << 31) } else { bits };
        u64::from(rank) << 32 | u64::from(b)
    };
    let mut keys: Vec<u64> = blocks.iter().map(key).collect();
    keys.sort_unstable();
    for (b, key) in blocks.iter_mut().zip(keys) {
        *b = key as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_normal(&mut self) -> f32 {
            // Irwin-Hall approximation to N(0, 1)
            let mut s = 0.0f32;
            for _ in 0..12 {
                s += (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            }
            s - 6.0
        }
        fn unit_vec(&mut self, dim: usize) -> Vec<f32> {
            let mut v: Vec<f32> = (0..dim).map(|_| self.next_normal()).collect();
            let n = dot_f32(&v, &v).sqrt().max(1e-12);
            for x in &mut v {
                *x /= n;
            }
            v
        }
    }

    #[test]
    fn blocks_are_sorted_by_total_order() {
        let ranks = [1.5, -0.0, 0.0, f32::NEG_INFINITY, -2.0, 1.5, f32::NAN, f32::INFINITY, -f32::NAN, -1e-40, 3e-39];
        let mut sorted: Vec<u32> = (0..ranks.len() as u32).rev().collect();
        sort_by_rank(&mut sorted, &ranks);
        let mut want = sorted.clone();
        want.sort_by(|&a, &b| ranks[b as usize].total_cmp(&ranks[a as usize]).then(a.cmp(&b)));
        assert_eq!(sorted, want);
        assert_eq!(sorted[..4], [6, 7, 0, 5]);
    }

    #[test]
    fn tiny_dimensions_use_complete_fastscan_groups() {
        for dim in 1..=8 {
            for bits in 1..=4 {
                let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(dim, bits, true));
                let mut query = vec![0.0; dim];
                for i in 0..dim {
                    query[i] = 1.0;
                    idx.upsert(i as u64, &query);
                    query[i] = 0.0;
                }
                query[0] = 1.0;
                let hits = idx.search_stage1(&query, 1);
                assert_eq!(hits[0].id, 0, "dim={dim} bits={bits}");
                assert!(hits[0].score.is_finite());
            }
        }
    }

    #[test]
    fn turboquant_qjl_unbiased_inner_product_and_high_recall() {
        let dim = 384usize;
        let n = 1_000usize;
        let mut rng = Rng(0x70AB_0001_CAFE_BEEF);
        let vecs: Vec<Vec<f32>> = (0..n).map(|_| rng.unit_vec(dim)).collect();
        let query = rng.unit_vec(dim);

        for &bits in &[1u8, 2, 3, 4] {
            let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(dim, bits, true));
            for (i, v) in vecs.iter().enumerate() {
                idx.upsert(i as u64, v);
            }
            let pq = idx.prepare_query(&query);
            let mut bias_sum = 0.0f64;
            let mut sq_err_sum = 0.0f64;
            for (i, v) in vecs.iter().enumerate() {
                let exact = dot_f32(v, &query);
                let est = idx.estimate_inner_product(i as u64, &pq).unwrap();
                let err = (est - exact) as f64;
                bias_sum += err;
                sq_err_sum += err * err;
            }
            let mean_bias = (bias_sum / n as f64).abs();
            let rmse = (sq_err_sum / n as f64).sqrt();
            assert!(
                mean_bias < 0.01,
                "TurboQuant B={bits}+QJL mean bias too large: {mean_bias}"
            );
            assert!(
                rmse < 0.08,
                "TurboQuant B={bits}+QJL RMSE too large: {rmse}"
            );
        }
    }

    #[test]
    fn turboquant_o1_delete_and_update() {
        let dim = 64usize;
        let mut rng = Rng(0xDE1E_7E00_1234);
        let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(dim, 2, true));

        let v0 = rng.unit_vec(dim);
        let v1 = rng.unit_vec(dim);
        let v2 = rng.unit_vec(dim);
        idx.upsert(10, &v0);
        idx.upsert(20, &v1);
        idx.upsert(30, &v2);
        assert_eq!(idx.len(), 3);

        // Nearest to v0 must be id=10
        let hits = idx.search(&v0, 1, 16);
        assert_eq!(hits[0].id, 10);

        // Delete id=10 -> must never appear again
        assert!(idx.delete(10));
        assert_eq!(idx.len(), 2);
        let hits_after = idx.search(&v0, 3, 16);
        assert!(hits_after.iter().all(|h| h.id != 10));

        // Update id=20 to v0 -> id=20 now becomes top hit for v0
        idx.upsert(20, &v0);
        let hits_upd = idx.search(&v0, 1, 16);
        assert_eq!(hits_upd[0].id, 20);
    }

    #[test]
    fn turboquant_ivf_online_upsert_delete_update_and_unbiased_recall() {
        let dim = 64usize;
        let n = 4_500usize; // crosses IVF_BUILD_THRESHOLD = 4_096
        let mut rng = Rng(0x17F0_2026_CAFE_1234);
        let centers: Vec<Vec<f32>> = (0..32).map(|_| rng.unit_vec(dim)).collect();
        let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(dim, 2, true));

        let inv_sqrt_dim = 1.0f32 / (dim as f32).sqrt();
        for i in 0..n {
            let c = &centers[i % centers.len()];
            let mut v: Vec<f32> = c
                .iter()
                .map(|&x| x + rng.next_normal() * (0.45 * inv_sqrt_dim))
                .collect();
            let norm = dot_f32(&v, &v).sqrt().max(1e-12);
            for x in &mut v {
                *x /= norm;
            }
            idx.upsert(i as u64, &v);
            vecs.push(v);
        }

        assert!(
            idx.ivf_cluster_count() > 0,
            "IVF should activate above IVF_BUILD_THRESHOLD"
        );
        assert_eq!(idx.len(), n);

        // 1. Verify unbiased inner-product estimation + score_all_stage1_prepared consistency in IVF mode.
        let q = vecs[123].clone();
        check(&idx);
        let pq = idx.prepare_query(&q);
        let all_s1 = idx.score_all_stage1_prepared(&pq);
        assert_eq!(all_s1.len(), n);
        let mut bias_sum = 0.0f64;
        for (i, v) in vecs.iter().enumerate() {
            let exact = dot_f32(v, &q);
            let est = idx.estimate_inner_product(i as u64, &pq).unwrap();
            bias_sum += (est - exact) as f64;
            let s1_exact = idx.stage1_exact_slot(i, &pq);
            assert!(
                (all_s1[i] - s1_exact).abs() < 0.08,
                "score_all_stage1_prepared mismatch at slot {i}: {} vs {}",
                all_s1[i],
                s1_exact
            );
        }
        let mean_bias = (bias_sum / n as f64).abs();
        assert!(mean_bias < 0.01, "IVF mean bias too large: {mean_bias}");

        // 2. Verify high top-5 recall via IVF search + rerank.
        let mut hits_ok = 0usize;
        let n_queries = 20usize;
        for qi in 0..n_queries {
            let query = &vecs[qi * 197];
            let mut exact: Vec<(u64, f32)> = vecs
                .iter()
                .enumerate()
                .map(|(i, v)| (i as u64, dot_f32(v, query)))
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let truth: std::collections::HashSet<u64> =
                exact[..5].iter().map(|&(id, _)| id).collect();
            let pool = idx.search(query, 64, 128);
            let mut reranked: Vec<(u64, f32)> = pool
                .iter()
                .map(|h| (h.id, dot_f32(&vecs[h.id as usize], query)))
                .collect();
            reranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            hits_ok += reranked
                .iter()
                .take(5)
                .filter(|&&(id, _)| truth.contains(&id))
                .count();
        }
        let recall = hits_ok as f64 / (n_queries * 5) as f64;
        assert!(recall >= 0.95, "IVF Rerank@5 too low: {recall:.3}");

        // 3. Verify online delete, cross-cluster update, and re-insert of deleted ID.
        let target_id = 42u64;
        let target_vec = vecs[target_id as usize].clone();
        assert!(idx.delete(target_id));
        assert_eq!(idx.len(), n - 1);
        assert!(idx.estimate_inner_product(target_id, &pq).is_none());
        let after_del = idx.search(&target_vec, 10, 64);
        assert!(after_del.iter().all(|h| h.id != target_id));

        // Re-insert deleted ID with a brand new vector (cross-cluster).
        let new_vec = rng.unit_vec(dim);
        idx.upsert(target_id, &new_vec);
        assert_eq!(idx.len(), n);
        let after_reins = idx.search(&new_vec, 1, 32);
        assert_eq!(after_reins[0].id, target_id);

        // Update an existing live ID to a distant vector (forces cross-cluster move).
        let moved_id = 777u64;
        let far_vec = rng.unit_vec(dim);
        idx.upsert(moved_id, &far_vec);
        let after_move = idx.search(&far_vec, 1, 32);
        assert_eq!(after_move[0].id, moved_id);
    }

    /// Whatever the index keeps about where its vectors are has to fit together.
    fn check(idx: &TurboQuantIndex) {
        let mut in_blocks = 0;
        for (b, block) in idx.blocks.iter().enumerate() {
            assert!((FEWEST..=LANES).contains(&block.len) || idx.blocks.len() == 1 && block.len > 0);
            for (lane, &slot) in block.slots[..block.len].iter().enumerate() {
                assert_eq!(idx.places[slot as usize] as usize, b * LANES + lane);
            }
            in_blocks += block.len;
        }
        assert_eq!(in_blocks, idx.len());
        assert_eq!(idx.places.iter().filter(|&&place| place != NOWHERE).count(), in_blocks);
        assert_eq!(idx.means.len(), idx.blocks.len().div_ceil(LANES));
        // The means are those of what is in the blocks now.
        let mut fresh = idx.clone();
        for b in 0..idx.blocks.len() {
            fresh.update_mean(b);
            let (was, is, lane) = (&idx.means[b / LANES], &fresh.means[b / LANES], b % LANES);
            assert_eq!(read_lane(&was.codes, lane), read_lane(&is.codes, lane));
            assert_eq!(was.directions.get(lane), is.directions.get(lane));
            assert_eq!(was.best.get(lane), is.best.get(lane));
            assert_eq!(was.spreads[lane], is.spreads[lane]);
        }
    }

    /// `n` vectors around `centers` random ones, `noise` times as far from them as those are long.
    fn around(rng: &mut Rng, dim: usize, n: usize, centers: usize, noise: f32) -> Vec<Vec<f32>> {
        let centers: Vec<Vec<f32>> = (0..centers).map(|_| rng.unit_vec(dim)).collect();
        (0..n)
            .map(|_| {
                let center = &centers[rng.next_u64() as usize % centers.len()];
                let length = 0.5 + rng.next_normal().abs();
                center.iter().zip(rng.unit_vec(dim)).map(|(c, x)| (c + x * noise) * length).collect()
            })
            .collect()
    }

    #[test]
    fn blocks_stay_in_order_through_inserts_updates_and_deletes() {
        let mut rng = Rng(0xB10C_5EED_0000_0001);
        for (bits, dim) in [(2, 48), (2, 100), (1, 64), (3, 24), (4, 32)] {
            let vecs = around(&mut rng, dim, 3000, 40, 0.8);
            let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(dim, bits, bits == 4));
            let mut live: HashMap<u64, usize> = HashMap::new();
            // Grows, shrinks to nothing, and grows again.
            for (step, deletes) in [(1500, 20), (1200, 95), (700, 30), (800, 100)] {
                for _ in 0..step {
                    let id = if rng.next_u64() % 100 < 30 && !live.is_empty() {
                        *live.keys().min_by_key(|&&id| id ^ (rng.0 & 0x3FF)).unwrap()
                    } else {
                        rng.next_u64() % 900
                    };
                    if rng.next_u64() % 100 < deletes {
                        assert_eq!(idx.delete(id), live.remove(&id).is_some());
                    } else {
                        let v = rng.next_u64() as usize % vecs.len();
                        idx.upsert(id, &vecs[v]);
                        live.insert(id, v);
                    }
                    assert_eq!(idx.len(), live.len());
                }
                check(&idx);
                let query = &vecs[rng.next_u64() as usize % vecs.len()];
                let pq = idx.prepare_query(query);
                // Every entry of a table is at most half a step off, and 3 bits don't have any.
                let largest = idx.blocks.iter().flat_map(|block| block.factors.times).fold(0.0, f32::max);
                let off = 0.5 * pq.luts.len() as f32 * pq.lut_scale * largest + 1e-4;
                let mut all: Vec<(u64, f32)> =
                    live.keys().map(|&id| (id, idx.estimate_inner_product(id, &pq).unwrap())).collect();
                all.sort_by(|a, b| b.1.total_cmp(&a.1));
                // Looking into all blocks finds what is best by the estimates.
                let hits = idx.search_with_nprobe(query, 10, 60, usize::MAX);
                assert_eq!(hits.len(), live.len().min(10));
                for (hit, (_, best)) in hits.iter().zip(&all) {
                    assert!(live.contains_key(&hit.id));
                    assert!((hit.score - best).abs() <= off, "{bits} bits: {} {best} {off}", hit.score);
                }
                let scores = idx.score_all_prepared(&pq);
                assert_eq!(scores.len(), idx.slot_len());
                for (slot, &score) in scores.iter().enumerate() {
                    match idx.estimate_inner_product(idx.slot_ids.at(slot), &pq) {
                        Some(estimate) => assert!((estimate - score).abs() <= off, "{estimate} {score} {off}"),
                        None => assert_eq!(score, 0.0),
                    }
                }
            }
        }
    }

    #[test]
    fn deleting_everything_leaves_an_empty_index_that_still_works() {
        let mut rng = Rng(0xDE1E_7E00_0000_0002);
        let vecs = around(&mut rng, 32, 400, 5, 0.5);
        let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(32, 2, false));
        for _ in 0..2 {
            for (i, v) in vecs.iter().enumerate() {
                idx.upsert(i as u64, v);
            }
            assert!(idx.ivf_cluster_count() >= vecs.len() / LANES);
            for i in 0..vecs.len() {
                assert!(idx.delete(i as u64) && !idx.delete(i as u64));
                check(&idx);
            }
            assert!(idx.is_empty() && idx.ivf_cluster_count() == 0);
            assert!(idx.search_stage1(&vecs[0], 5).is_empty());
        }
    }

    #[test]
    fn vectors_without_a_direction_or_that_are_not_finite_do_no_harm() {
        let mut rng = Rng(0x0F1A_17E0_0000_0003);
        let vecs = around(&mut rng, 40, 300, 5, 0.5);
        let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(40, 2, false));
        for (i, v) in vecs.iter().enumerate() {
            idx.upsert(i as u64, v);
        }
        idx.upsert(1000, &[0.0; 40]);
        for (id, bad) in [(1001, f32::NAN), (1002, f32::INFINITY), (0, f32::NEG_INFINITY)] {
            let mut v = vecs[0].clone();
            v[7] = bad;
            idx.upsert(id, &v);
        }
        check(&idx);
        assert_eq!(idx.len(), 300);
        for query in &vecs[1..20] {
            let hits = idx.search_stage1(query, 300);
            assert_eq!(hits.len(), 300);
            assert!(hits.iter().all(|hit| hit.score.is_finite() && (1..=1000).contains(&hit.id)));
            assert!(hits.windows(2).all(|two| two[0].score >= two[1].score));
        }
        assert!(idx.search_stage1(&[f32::NAN; 40], 5).is_empty());
        assert_eq!(idx.search_stage1(&[0.0; 40], 5).len(), 5);
        assert!(idx.search_stage1(&vecs[0], 0).is_empty());
    }

    /// The share of the 10 best, of those that count, that are among the candidates for them.
    fn recall(idx: &TurboQuantIndex, vecs: &[Vec<f32>], queries: &[Vec<f32>], among: Option<&dyn Fn(u64) -> bool>) -> f64 {
        let mut found = 0;
        for query in queries {
            let mut all: Vec<(u64, f32)> = (0u64..)
                .zip(vecs)
                .filter(|(id, _)| among.is_none_or(|among| among(*id)))
                .map(|(id, v)| (id, dot_f32(v, query)))
                .collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1));
            let got: Vec<u64> = idx.candidates(query, 30, 124, among).map(|hit| hit.id).collect();
            assert!(got.iter().all(|&id| among.is_none_or(|among| among(id))));
            // Those that don't count make it stop with fewer than there is room for, but never with
            // fewer than were asked for.
            assert!((all.len().min(30)..=124).contains(&got.len()));
            found += all[..10].iter().filter(|best| got.contains(&best.0)).count();
        }
        found as f64 / (queries.len() * 10) as f64
    }

    #[test]
    fn the_best_are_found_whether_vectors_have_neighbours_or_not() {
        let mut rng = Rng(0x5EA2_C4E5_0000_0004);
        // Vectors in clear groups, in vague ones, and without any.
        for (groups, noise) in [(150, 0.4), (150, 1.2), (6000, 0.01)] {
            let mut vecs = around(&mut rng, 64, 6060, groups, noise);
            let queries = vecs.split_off(6000);
            let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(64, 2, false));
            for (i, v) in vecs.iter().enumerate() {
                idx.upsert(i as u64, v);
            }
            assert!(idx.ivf_cluster_count() > LOOK_INTO);
            let all = recall(&idx, &vecs, &queries, None);
            assert!(all > 0.97, "{groups} groups, {noise} noise: {all}");
            // One in 40 counts. Blocks have few of them, so many blocks have to be looked into.
            let some = recall(&idx, &vecs, &queries, Some(&|id| id % 40 == 3));
            assert!(some > 0.99, "{groups} groups, {noise} noise, few of them: {some}");
        }
    }

    #[test]
    fn a_code_without_a_sketch_is_right_on_average() {
        let mut rng = Rng(0xB1A5_0000_0000_0005);
        for bits in 1..=4 {
            let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(96, bits, false));
            let (mut sum, mut off) = (0.0, 0.0);
            for id in 0..4000 {
                let v = &around(&mut rng, 96, 1, 1, 0.7)[0];
                idx.upsert(id, v);
                // Nothing is lost along the vector itself.
                let own = idx.estimate_inner_product(id, &idx.prepare_query(v)).unwrap();
                assert!((own / dot_f32(v, v) - 1.0).abs() < 1e-4, "{bits} bits: {own}");
                // What is lost in other directions is as often too much as too little.
                let near: Vec<f32> = v.iter().zip(rng.unit_vec(96)).map(|(v, x)| v + x).collect();
                let product = dot_f32(v, &near);
                sum += product;
                off += idx.estimate_inner_product(id, &idx.prepare_query(&near)).unwrap() - product;
            }
            // Without its factor even a 4-bit code is 1% too short, and a 1-bit code 36%.
            assert!((off / sum).abs() < 0.005, "{bits} bits: {}", off / sum);
        }
    }

    #[test]
    fn nonzero_center_estimates_filter_delete_and_split() {
        let mut rng = Rng(0xCE17_E200_0000_0006);
        let dim = 64usize;
        // Large shared center so subtracting it is essential and any missing `plus`/`base` term fails.
        let center: Vec<f32> = rng.unit_vec(dim).into_iter().map(|x| x * 5.0).collect();

        for (bits, enable_qjl) in [(2, false), (2, true), (3, false), (4, true)] {
            let mut idx =
                TurboQuantIndex::with_center(TurboQuantConfig::new(dim, bits, enable_qjl), center.clone());
            assert_eq!(idx.center(), center.as_slice());

            let offsets = around(&mut rng, dim, 600, 16, 0.45);
            let mut vecs: Vec<Vec<f32>> = offsets
                .into_iter()
                .map(|o| center.iter().zip(o).map(|(c, x)| c + 0.35 * x).collect())
                .collect();
            // Edge case: a vector equal to the center itself (zero residual).
            vecs[0] = center.clone();

            for (i, v) in vecs.iter().enumerate() {
                idx.upsert(i as u64, v);
            }
            assert!(idx.ivf_cluster_count() >= 18, "expected multiple block splits");
            check(&idx);

            // Check estimates on a regular shifted query and on `query == center`.
            let q_shifted: Vec<f32> = center
                .iter()
                .zip(rng.unit_vec(dim))
                .map(|(c, x)| c + 0.35 * x)
                .collect();
            for query in [&q_shifted, &center] {
                let pq = idx.prepare_query(query);
                let all_s1 = idx.score_all_stage1_prepared(&pq);
                let all_full = idx.score_all_prepared(&pq);
                let largest = idx.blocks.iter().flat_map(|b| b.factors.times).fold(0.0, f32::max);
                let off = 0.5 * pq.luts.len() as f32 * pq.lut_scale * largest + 1e-3;
                let mut bias_sum = 0.0f64;
                for (i, v) in vecs.iter().enumerate() {
                    let exact = dot_f32(v, query);
                    let est = idx.estimate_inner_product(i as u64, &pq).unwrap();
                    let s1 = idx.stage1_exact_slot(i, &pq);
                    assert!((all_s1[i] - s1).abs() <= off, "bits={bits} qjl={enable_qjl} slot={i}");
                    assert!((all_full[i] - est).abs() <= off, "bits={bits} qjl={enable_qjl} slot={i}");
                    bias_sum += (est - exact) as f64;
                }
                // Vector 0 equals `center`, so its inner product must be exact.
                let v0_est = idx.estimate_inner_product(0, &pq).unwrap();
                assert!(
                    (v0_est - dot_f32(&center, query)).abs() < 1e-4,
                    "center vector estimate off: {v0_est} vs {}",
                    dot_f32(&center, query)
                );
                let mean_bias = (bias_sum / vecs.len() as f64).abs();
                assert!(mean_bias < 0.05, "bits={bits} qjl={enable_qjl} mean_bias={mean_bias}");
            }

            // Filtered search over 1-in-15 vectors must return only allowed IDs and high recall.
            let queries: Vec<Vec<f32>> = (0..25)
                .map(|j| {
                    vecs[j * 20 + 1]
                        .iter()
                        .zip(rng.unit_vec(dim))
                        .map(|(v, n)| v + 0.08 * n)
                        .collect()
                })
                .collect();
            let filtered = recall(&idx, &vecs, &queries, Some(&|id| id % 15 == 4));
            assert!(filtered > 0.98, "bits={bits} qjl={enable_qjl} filtered recall={filtered}");

            // Delete enough vectors to trigger block merges/re-insertions, update some, and re-check.
            let mut live: HashMap<u64, Vec<f32>> =
                vecs.iter().enumerate().map(|(i, v)| (i as u64, v.clone())).collect();
            for id in 0..420u64 {
                assert!(idx.delete(id));
                live.remove(&id);
            }
            for id in 420..460u64 {
                let updated: Vec<f32> = center
                    .iter()
                    .zip(rng.unit_vec(dim))
                    .map(|(c, x)| c + 0.5 * x)
                    .collect();
                idx.upsert(id, &updated);
                live.insert(id, updated);
            }
            check(&idx);
            assert_eq!(idx.len(), live.len());
            let pq = idx.prepare_query(&q_shifted);
            for id in 0..420u64 {
                assert!(idx.estimate_inner_product(id, &pq).is_none());
            }
            let hits = idx.search_with_nprobe(&q_shifted, 10, 60, usize::MAX);
            assert_eq!(hits.len(), 10);
            assert!(hits.iter().all(|h| live.contains_key(&h.id)));
            // Also verify MIPS recall after updates/deletes and that a distinct updated vector is top-1.
            let distinct: Vec<f32> = center
                .iter()
                .zip(rng.unit_vec(dim))
                .map(|(c, x)| c + 3.0 * x)
                .collect();
            idx.upsert(430, &distinct);
            live.insert(430, distinct.clone());
            let top = idx.search(&distinct, 1, 32);
            assert_eq!(top[0].id, 430, "distinct updated vector must be top-1");
            let mut exact: Vec<(u64, f32)> = live
                .iter()
                .map(|(&id, v)| (id, dot_f32(v, &q_shifted)))
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let truth: std::collections::HashSet<u64> = exact[..5].iter().map(|&(id, _)| id).collect();
            let got: Vec<u64> = idx.candidates(&q_shifted, 10, 64, None).map(|h| h.id).collect();
            let found = truth.iter().filter(|id| got.contains(id)).count();
            assert!(found >= 4, "bits={bits} qjl={enable_qjl} post-delete recall={found}/5");
        }
    }
}
