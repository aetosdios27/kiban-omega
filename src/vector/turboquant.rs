//! TurboQuant + QJL (ICLR '26) + Extended RaBitQ (SIGMOD '25) Online Vector Index.
//!
//! Zero-codebook-training, online, provably unbiased low-bit vector quantization:
//! 1. **FWHT Random Orthogonal Rotation** (`P = (1/sqrt(d_pad)) H D`) spreads energy
//!    uniformly across `d_pad = d.max(8).next_power_of_two()` coordinates (`~ N(0, 1/d_pad)`).
//! 2. **Stage 1 (MSE-optimal `B`-bit scalar quantizer, `B ∈ {1, 2, 3, 4}`):**
//!    Quantizes rotated unit-vector coordinates using analytical Lloyd-Max Gaussian
//!    centroids scaled by `1 / sqrt(d_pad)` — zero offline training, 100% online.
//!    Stored in 32-vector transposed blocks for `AVX2 VPSHUFB` FastScan (`B ∈ {1, 2, 4}`)
//!    and bit-packed 3-bit blocks (`B = 3`).
//! 3. **Stage 2 (1-bit QJL / RaBitQ Unbiased Residual Sketch):**
//!    Rotates the quantization residual `r = x_rot - dequant(q)` by an independent
//!    FWHT `P_qjl`, storing `sign(P_qjl · r)` (1 bit/dim) plus exact RaBitQ scale
//!    `qjl_scale = ||r||_2^2 / ||P_qjl · r||_1` so
//!    `E[<y_rot, dequant(q)> + qjl_scale · <sign(P_qjl · r), P_qjl · y>] == <x, y>`
//!    with **zero bias**.
//! 4. **Native `O(1)` Deletes & Updates:** Flat tombstoned slot table — zero graph
//!    degradation (unlike HNSW).

use std::collections::HashMap;

use crate::simd::vector::{
    batch_dot_f16_f32_contiguous, dot_f32, f32_to_f16_slice, fastscan_4bit_lut_32,
    qjl_asymmetric_dot,
};
use crate::vector::fwht::RandomHadamardRotation;

/// Minimum live vector count before automatically activating the IVF coarse-cluster layer.
const IVF_BUILD_THRESHOLD: usize = 4_096;
/// Rebalance IVF centroids once live count grows by this factor since the last build.
const IVF_REBALANCE_RATIO: usize = 4;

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
fn centroids_for_bits(bits: u8) -> &'static [f32] {
    match bits {
        1 => &CENTROIDS_1BIT,
        2 => &CENTROIDS_2BIT,
        3 => &CENTROIDS_3BIT,
        4 => &CENTROIDS_4BIT,
        _ => panic!("TurboQuant stage1_bits must be 1, 2, 3, or 4 (got {bits})"),
    }
}

#[inline]
fn quantize_coord(scaled_val: f32, centroids: &[f32]) -> u8 {
    // Midpoint decision boundaries between adjacent sorted centroids.
    let mut lo = 0usize;
    let mut hi = centroids.len() - 1;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        let thresh = 0.5 * (centroids[mid] + centroids[mid + 1]);
        if scaled_val > thresh {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo as u8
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

/// Per-block (32 vectors) Stage-1 FastScan storage.
#[derive(Clone, Debug)]
struct FastScanBlock {
    /// For `B = 1`: `(d_pad / 8) * 32` bytes (4 coords per nibble, 8 coords per byte).
    /// For `B = 2`: `(d_pad / 4) * 32` bytes (2 coords per nibble, 4 coords per byte).
    /// For `B = 4`: `(d_pad / 2) * 32` bytes (1 coord per nibble, 2 coords per byte).
    /// For `B = 3`: `(d_pad * 3 / 8) * 32` bytes (row-major packed 3-bit per vector).
    codes: Vec<u8>,
}

/// Search hit returned by [`TurboQuantIndex::search`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VectorHit {
    pub id: u64,
    pub score: f32,
}

/// Prepared rotated query buffers (reusable across searches).
pub struct PreparedQuery {
    pub y_rot: Vec<f32>,
    pub y_qjl: Vec<f32>,
    pub luts: Vec<[u8; 16]>,
    pub lut_offset: f32,
    pub lut_scale: f32,
}

/// Per-cluster inverted list of contiguous 32-vector Stage-1 FastScan blocks.
#[derive(Clone, Debug, Default)]
struct IvfCluster {
    /// Global dense slots belonging to this cluster, in local order `0..slots.len()`.
    slots: Vec<u32>,
    /// Transposed 32-vector Stage-1 FastScan blocks for this cluster's members.
    blocks: Vec<FastScanBlock>,
}

/// Coarse-cluster IVF index over rotated unit vectors (`P x / ||x||`), enabling sub-millisecond
/// search at 50k–100k+ scale while preserving O(1) online upserts/deletes and zero-bias QJL.
#[derive(Clone, Debug)]
struct IvfIndex {
    nlist: usize,
    /// Flat row-major `nlist * d_pad` unit centroids in rotated space, stored in `f16` for
    /// compact RAM and `AVX2 + F16C + FMA` centroid scoring.
    centroids_f16: Vec<u16>,
    clusters: Vec<IvfCluster>,
    /// Global `slot -> (cluster_id, local_idx)` (`cluster_id == u16::MAX` when tombstoned).
    slot_loc: Vec<(u16, u32)>,
    built_at_count: usize,
    /// Mean cosine similarity between indexed vectors and their assigned centroid, used to
    /// self-calibrate `nprobe` for strong vs moderate cluster structure.
    mean_cluster_sim: f32,
}

/// Minimum mean centroid cosine similarity required to enable IVF pruning. Below this
/// threshold, the corpus is nearly isotropic high-dimensional noise where coarse Voronoi
/// pruning cannot preserve high recall, so flat FastScan is retained automatically.
const IVF_MIN_CLUSTER_SIM: f32 = 0.25;

#[inline]
fn target_ivf_nlist(live_count: usize) -> usize {
    if live_count < 16_384 {
        128
    } else if live_count < 65_536 {
        256
    } else if live_count < 262_144 {
        384
    } else {
        512
    }
}

/// Online, zero-training TurboQuant + QJL + Extended RaBitQ vector index.
#[derive(Clone, Debug)]
pub struct TurboQuantIndex {
    cfg: TurboQuantConfig,
    rot_s1: RandomHadamardRotation,
    rot_qjl: RandomHadamardRotation,
    d_pad: usize,
    qjl_words: usize,
    /// External `id` per internal slot.
    slot_ids: Vec<u64>,
    /// Tombstone flag (`true` = live, `false` = deleted).
    live: Vec<bool>,
    /// `||x||_2` per slot (Stage-1 quantizes the unit vector `x / ||x||_2`).
    norms: Vec<f32>,
    /// Stage-2 exact RaBitQ scale `||r||_2^2 / ||P_qjl · r||_1` per slot (0 if `!enable_qjl`).
    qjl_scales: Vec<f32>,
    /// Flat Stage-2 packed 1-bit sign sketches (`slot * qjl_words .. (slot + 1) * qjl_words`).
    qjl_bits: Vec<u64>,
    /// Stage-1 FastScan 32-vector blocks (used in flat mode; cleared once `ivf` takes over).
    blocks: Vec<FastScanBlock>,
    /// Optional IVF coarse-cluster layer (automatically activated at `live_count >= 4_096`
    /// when the corpus exhibits cluster structure).
    ivf: Option<IvfIndex>,
    /// Last `live_count` at which IVF construction/evaluation was attempted.
    ivf_checked_at: usize,
    /// External `id -> slot` map for `O(1)` updates and deletes.
    id_to_slot: HashMap<u64, usize>,
    live_count: usize,
}

impl TurboQuantIndex {
    pub fn new(cfg: TurboQuantConfig) -> Self {
        // A complete packed group needs up to eight coordinates. Preserve the
        // input dimension while padding both rotations to the same group size.
        let rot_s1 = RandomHadamardRotation::with_min_padding(cfg.dim, cfg.seed, 8);
        let rot_qjl = RandomHadamardRotation::with_min_padding(cfg.dim, cfg.seed ^ 0xA5A5_5A5A_F0F0_0F0F, 8);
        let d_pad = rot_s1.padded_dim();
        let qjl_words = d_pad.div_ceil(64);
        Self {
            cfg,
            rot_s1,
            rot_qjl,
            d_pad,
            qjl_words,
            slot_ids: Vec::new(),
            live: Vec::new(),
            norms: Vec::new(),
            qjl_scales: Vec::new(),
            qjl_bits: Vec::new(),
            blocks: Vec::new(),
            ivf: None,
            ivf_checked_at: 0,
            id_to_slot: HashMap::new(),
            live_count: 0,
        }
    }

    /// Number of active IVF coarse clusters (`0` when operating in flat mode).
    #[inline]
    pub fn ivf_cluster_count(&self) -> usize {
        self.ivf.as_ref().map_or(0, |ivf| ivf.nlist)
    }

    #[inline]
    pub fn config(&self) -> TurboQuantConfig {
        self.cfg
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

    /// Bytes per vector for quantized payload + metadata (excluding `HashMap` lookup overhead).
    pub fn quantized_bytes_per_vector(&self) -> f64 {
        let s1_bytes = match self.cfg.stage1_bits {
            1 => self.d_pad / 8,
            2 => self.d_pad / 4,
            3 => (self.d_pad * 3) / 8,
            4 => self.d_pad / 2,
            _ => unreachable!(),
        };
        let qjl_bytes = if self.cfg.enable_qjl {
            self.qjl_words * 8 + 4
        } else {
            0
        };
        (s1_bytes + qjl_bytes + 4) as f64 // +4 for f32 norm
    }

    /// Total heap bytes consumed by quantized vectors + metadata (including IVF tables if active).
    pub fn memory_bytes(&self) -> usize {
        let flat_block_bytes: usize = self.blocks.iter().map(|b| b.codes.len()).sum();
        let ivf_bytes: usize = self.ivf.as_ref().map_or(0, |ivf| {
            let c_blocks: usize = ivf
                .clusters
                .iter()
                .map(|c| {
                    c.blocks.iter().map(|b| b.codes.len()).sum::<usize>() + c.slots.len() * 4
                })
                .sum();
            c_blocks + ivf.centroids_f16.len() * 2 + ivf.slot_loc.len() * 8
        });
        flat_block_bytes
            + ivf_bytes
            + self.qjl_bits.len() * 8
            + self.norms.len() * 4
            + self.qjl_scales.len() * 4
            + self.slot_ids.len() * 8
            + self.live.len()
    }

    fn bytes_per_block(&self) -> usize {
        match self.cfg.stage1_bits {
            1 => (self.d_pad / 8) * 32,
            2 => (self.d_pad / 4) * 32,
            3 => ((self.d_pad * 3) / 8) * 32,
            4 => (self.d_pad / 2) * 32,
            _ => unreachable!(),
        }
    }

    /// Online `O(d log d)` insert or `O(1)` in-place update for `id`.
    pub fn upsert(&mut self, id: u64, vec: &[f32]) {
        self.upsert_inner(id, vec, false);
    }

    /// Bulk-insert helper that defers IVF construction until [`Self::finalize_ivf`] is called.
    pub(crate) fn upsert_deferred_ivf(&mut self, id: u64, vec: &[f32]) {
        self.upsert_inner(id, vec, true);
    }

    /// Builds or rebalances the IVF coarse-cluster layer if `live_count >= IVF_BUILD_THRESHOLD`.
    pub(crate) fn finalize_ivf(&mut self) {
        if self.should_check_ivf() {
            self.rebuild_ivf();
        }
    }

    #[inline]
    fn should_check_ivf(&self) -> bool {
        if self.live_count < IVF_BUILD_THRESHOLD {
            return false;
        }
        let last = match &self.ivf {
            Some(ivf) => ivf.built_at_count,
            None => self.ivf_checked_at,
        };
        last == 0 || self.live_count >= last.saturating_mul(IVF_REBALANCE_RATIO)
    }

    fn upsert_inner(&mut self, id: u64, vec: &[f32], defer_ivf: bool) {
        assert_eq!(vec.len(), self.cfg.dim, "embedding dimension mismatch");

        let slot = if let Some(&existing) = self.id_to_slot.get(&id) {
            if !self.live[existing] {
                self.live[existing] = true;
                self.live_count += 1;
            }
            existing
        } else {
            let s = self.slot_ids.len();
            self.slot_ids.push(id);
            self.live.push(true);
            self.norms.push(0.0);
            self.qjl_scales.push(0.0);
            if self.cfg.enable_qjl {
                self.qjl_bits.resize((s + 1) * self.qjl_words, 0);
            }
            if let Some(ivf) = &mut self.ivf {
                ivf.slot_loc.push((u16::MAX, u32::MAX));
            } else if s.is_multiple_of(32) {
                self.blocks.push(FastScanBlock {
                    codes: vec![0u8; self.bytes_per_block()],
                });
            }
            self.id_to_slot.insert(id, s);
            self.live_count += 1;
            s
        };

        self.encode_into_slot(slot, vec);

        if !defer_ivf && self.should_check_ivf() {
            self.rebuild_ivf();
        }
    }

    /// Native `O(1)` tombstone delete (zero graph degradation; swap-removes from IVF cluster).
    pub fn delete(&mut self, id: u64) -> bool {
        if let Some(&slot) = self.id_to_slot.get(&id)
            && self.live[slot]
        {
            self.live[slot] = false;
            self.live_count -= 1;
            self.ivf_remove_slot(slot);
            return true;
        }
        false
    }

    #[inline]
    fn write_codes_to_block(
        stage1_bits: u8,
        d_pad: usize,
        blk: &mut FastScanBlock,
        lane: usize,
        codes: &[u8],
    ) {
        match stage1_bits {
            1 => {
                let num_groups = d_pad / 8;
                for g in 0..num_groups {
                    let base = g * 8;
                    let lo = (codes[base] & 1)
                        | ((codes[base + 1] & 1) << 1)
                        | ((codes[base + 2] & 1) << 2)
                        | ((codes[base + 3] & 1) << 3);
                    let hi = (codes[base + 4] & 1)
                        | ((codes[base + 5] & 1) << 1)
                        | ((codes[base + 6] & 1) << 2)
                        | ((codes[base + 7] & 1) << 3);
                    blk.codes[g * 32 + lane] = lo | (hi << 4);
                }
            }
            2 => {
                let num_groups = d_pad / 4;
                for g in 0..num_groups {
                    let base = g * 4;
                    let lo = (codes[base] & 3) | ((codes[base + 1] & 3) << 2);
                    let hi = (codes[base + 2] & 3) | ((codes[base + 3] & 3) << 2);
                    blk.codes[g * 32 + lane] = lo | (hi << 4);
                }
            }
            3 => {
                let bytes_per_vec = (d_pad * 3) / 8;
                let dst = &mut blk.codes[lane * bytes_per_vec..(lane + 1) * bytes_per_vec];
                let mut bi = 0usize;
                for g in 0..(d_pad / 8) {
                    let b = g * 8;
                    let v: u32 = (codes[b] as u32)
                        | ((codes[b + 1] as u32) << 3)
                        | ((codes[b + 2] as u32) << 6)
                        | ((codes[b + 3] as u32) << 9)
                        | ((codes[b + 4] as u32) << 12)
                        | ((codes[b + 5] as u32) << 15)
                        | ((codes[b + 6] as u32) << 18)
                        | ((codes[b + 7] as u32) << 21);
                    dst[bi] = (v & 0xFF) as u8;
                    dst[bi + 1] = ((v >> 8) & 0xFF) as u8;
                    dst[bi + 2] = ((v >> 16) & 0xFF) as u8;
                    bi += 3;
                }
            }
            4 => {
                let num_groups = d_pad / 2;
                for g in 0..num_groups {
                    let base = g * 2;
                    blk.codes[g * 32 + lane] =
                        (codes[base] & 0x0F) | ((codes[base + 1] & 0x0F) << 4);
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    fn copy_lane_between_blocks(
        stage1_bits: u8,
        d_pad: usize,
        src_blk: &FastScanBlock,
        src_lane: usize,
        dst_blk: &mut FastScanBlock,
        dst_lane: usize,
    ) {
        match stage1_bits {
            1 => {
                let num_groups = d_pad / 8;
                for g in 0..num_groups {
                    dst_blk.codes[g * 32 + dst_lane] = src_blk.codes[g * 32 + src_lane];
                }
            }
            2 => {
                let num_groups = d_pad / 4;
                for g in 0..num_groups {
                    dst_blk.codes[g * 32 + dst_lane] = src_blk.codes[g * 32 + src_lane];
                }
            }
            3 => {
                let bytes_per_vec = (d_pad * 3) / 8;
                let s_off = src_lane * bytes_per_vec;
                let d_off = dst_lane * bytes_per_vec;
                dst_blk.codes[d_off..d_off + bytes_per_vec]
                    .copy_from_slice(&src_blk.codes[s_off..s_off + bytes_per_vec]);
            }
            4 => {
                let num_groups = d_pad / 2;
                for g in 0..num_groups {
                    dst_blk.codes[g * 32 + dst_lane] = src_blk.codes[g * 32 + src_lane];
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    fn copy_lane_within_block(
        stage1_bits: u8,
        d_pad: usize,
        blk: &mut FastScanBlock,
        src_lane: usize,
        dst_lane: usize,
    ) {
        if src_lane == dst_lane {
            return;
        }
        match stage1_bits {
            1 => {
                let num_groups = d_pad / 8;
                for g in 0..num_groups {
                    blk.codes[g * 32 + dst_lane] = blk.codes[g * 32 + src_lane];
                }
            }
            2 => {
                let num_groups = d_pad / 4;
                for g in 0..num_groups {
                    blk.codes[g * 32 + dst_lane] = blk.codes[g * 32 + src_lane];
                }
            }
            3 => {
                let bytes_per_vec = (d_pad * 3) / 8;
                let s_off = src_lane * bytes_per_vec;
                let d_off = dst_lane * bytes_per_vec;
                blk.codes.copy_within(s_off..s_off + bytes_per_vec, d_off);
            }
            4 => {
                let num_groups = d_pad / 2;
                for g in 0..num_groups {
                    blk.codes[g * 32 + dst_lane] = blk.codes[g * 32 + src_lane];
                }
            }
            _ => unreachable!(),
        }
    }

    /// Reconstructs the approximate rotated unit vector `dequant(code)` for `(blk, lane)` into `out`.
    fn dequant_lane_unit(&self, blk: &FastScanBlock, lane: usize, out: &mut [f32]) {
        let inv_sqrt_d = 1.0f32 / (self.d_pad as f32).sqrt();
        let centroids = centroids_for_bits(self.cfg.stage1_bits);
        match self.cfg.stage1_bits {
            1 => {
                let num_groups = self.d_pad / 8;
                for g in 0..num_groups {
                    let byte = blk.codes[g * 32 + lane];
                    let b = g * 8;
                    for k in 0..8 {
                        out[b + k] = centroids[((byte >> k) & 1) as usize] * inv_sqrt_d;
                    }
                }
            }
            2 => {
                let num_groups = self.d_pad / 4;
                for g in 0..num_groups {
                    let byte = blk.codes[g * 32 + lane];
                    let b = g * 4;
                    out[b] = centroids[(byte & 3) as usize] * inv_sqrt_d;
                    out[b + 1] = centroids[((byte >> 2) & 3) as usize] * inv_sqrt_d;
                    out[b + 2] = centroids[((byte >> 4) & 3) as usize] * inv_sqrt_d;
                    out[b + 3] = centroids[((byte >> 6) & 3) as usize] * inv_sqrt_d;
                }
            }
            3 => {
                let bytes_per_vec = (self.d_pad * 3) / 8;
                let src = &blk.codes[lane * bytes_per_vec..(lane + 1) * bytes_per_vec];
                let mut bi = 0usize;
                for g in 0..(self.d_pad / 8) {
                    let v = (src[bi] as u32)
                        | ((src[bi + 1] as u32) << 8)
                        | ((src[bi + 2] as u32) << 16);
                    bi += 3;
                    let b = g * 8;
                    for k in 0..8 {
                        out[b + k] = centroids[((v >> (k * 3)) & 7) as usize] * inv_sqrt_d;
                    }
                }
            }
            4 => {
                let num_groups = self.d_pad / 2;
                for g in 0..num_groups {
                    let byte = blk.codes[g * 32 + lane];
                    let b = g * 2;
                    out[b] = centroids[(byte & 0x0F) as usize] * inv_sqrt_d;
                    out[b + 1] = centroids[(byte >> 4) as usize] * inv_sqrt_d;
                }
            }
            _ => unreachable!(),
        }
        let n = dot_f32(out, out).sqrt();
        if n > 1e-12 {
            let inv = 1.0f32 / n;
            for x in out.iter_mut() {
                *x *= inv;
            }
        }
    }

    #[inline]
    fn slot_block_and_lane(&self, slot: usize) -> (&FastScanBlock, usize) {
        if let Some(ivf) = &self.ivf {
            let (c, local) = ivf.slot_loc[slot];
            let local = local as usize;
            (&ivf.clusters[c as usize].blocks[local / 32], local % 32)
        } else {
            (&self.blocks[slot / 32], slot % 32)
        }
    }

    fn ivf_remove_slot(&mut self, slot: usize) {
        let Some(ivf) = &mut self.ivf else {
            return;
        };
        let (c_u16, local_u32) = ivf.slot_loc[slot];
        if c_u16 == u16::MAX {
            return;
        }
        let c = c_u16 as usize;
        let local = local_u32 as usize;
        let cluster = &mut ivf.clusters[c];
        let last_local = cluster.slots.len() - 1;
        if local != last_local {
            let moved_slot = cluster.slots[last_local] as usize;
            let src_blk_idx = last_local / 32;
            let src_lane = last_local % 32;
            let dst_blk_idx = local / 32;
            let dst_lane = local % 32;
            if src_blk_idx == dst_blk_idx {
                Self::copy_lane_within_block(
                    self.cfg.stage1_bits,
                    self.d_pad,
                    &mut cluster.blocks[dst_blk_idx],
                    src_lane,
                    dst_lane,
                );
            } else {
                let (head, tail) = cluster.blocks.split_at_mut(src_blk_idx);
                Self::copy_lane_between_blocks(
                    self.cfg.stage1_bits,
                    self.d_pad,
                    &tail[0],
                    src_lane,
                    &mut head[dst_blk_idx],
                    dst_lane,
                );
            }
            cluster.slots[local] = moved_slot as u32;
            ivf.slot_loc[moved_slot] = (c_u16, local as u32);
        }
        cluster.slots.pop();
        let needed_blocks = cluster.slots.len().div_ceil(32);
        cluster.blocks.truncate(needed_blocks);
        ivf.slot_loc[slot] = (u16::MAX, u32::MAX);
    }

    #[inline]
    fn nearest_centroid_with_sim(
        centroids_f16: &[u16],
        nlist: usize,
        d_pad: usize,
        x_rot: &[f32],
    ) -> (usize, f32) {
        let mut scores = [0.0f32; 512];
        let s = &mut scores[..nlist];
        batch_dot_f16_f32_contiguous(centroids_f16, d_pad, x_rot, s);
        let mut best_c = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (c, &sc) in s.iter().enumerate() {
            if sc > best_s {
                best_s = sc;
                best_c = c;
            }
        }
        (best_c, best_s)
    }

    #[inline]
    fn nearest_centroid(centroids_f16: &[u16], nlist: usize, d_pad: usize, x_rot: &[f32]) -> usize {
        Self::nearest_centroid_with_sim(centroids_f16, nlist, d_pad, x_rot).0
    }

    /// Builds or rebalances the IVF coarse-cluster index directly from existing Stage-1 codes
    /// (zero raw f32 storage overhead) using deterministic k-means++ + spherical Lloyd's iterations.
    fn rebuild_ivf(&mut self) {
        let live_slots: Vec<usize> = (0..self.slot_ids.len())
            .filter(|&s| self.live[s])
            .collect();
        if live_slots.is_empty() {
            return;
        }
        let d_pad = self.d_pad;
        let nlist = target_ivf_nlist(live_slots.len()).min(live_slots.len()).max(1);

        // 1. Deterministic stride sample of reconstructed unit rotated vectors.
        let sample_target = (nlist * 12).min(live_slots.len()).min(2_560);
        let stride = (live_slots.len() / sample_target).max(1);
        let mut sample_vecs = Vec::with_capacity(sample_target * d_pad);
        let mut buf = vec![0.0f32; d_pad];
        let mut idx = 0usize;
        while idx < live_slots.len() && (sample_vecs.len() / d_pad) < sample_target {
            let slot = live_slots[idx];
            let (blk, lane) = self.slot_block_and_lane(slot);
            self.dequant_lane_unit(blk, lane, &mut buf);
            sample_vecs.extend_from_slice(&buf);
            idx += stride;
        }
        let sample_n = sample_vecs.len() / d_pad;

        // 2. Deterministic k-means++ initialization on spherical cosine distance (2 - 2*dot).
        let mut centroids_f32 = vec![0.0f32; nlist * d_pad];
        centroids_f32[0..d_pad].copy_from_slice(&sample_vecs[0..d_pad]);
        let mut min_dist = vec![f32::INFINITY; sample_n];
        let mut rng_state = self.cfg.seed ^ 0x17F0_5EED_CAFE_BABE;
        let mut next_u64 = || -> u64 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            rng_state
        };

        for c in 1..nlist {
            let prev = &centroids_f32[(c - 1) * d_pad..c * d_pad];
            let mut sum_d = 0.0f64;
            for s in 0..sample_n {
                let sv = &sample_vecs[s * d_pad..(s + 1) * d_pad];
                let d2 = (2.0 - 2.0 * dot_f32(prev, sv)).max(0.0);
                if d2 < min_dist[s] {
                    min_dist[s] = d2;
                }
                sum_d += min_dist[s] as f64;
            }
            let chosen = if sum_d > 1e-12 {
                let r = ((next_u64() >> 11) as f64 / (1u64 << 53) as f64) * sum_d;
                let mut acc = 0.0f64;
                let mut pick = sample_n - 1;
                for (s, &d) in min_dist.iter().enumerate() {
                    acc += d as f64;
                    if acc >= r {
                        pick = s;
                        break;
                    }
                }
                pick
            } else {
                c % sample_n
            };
            centroids_f32[c * d_pad..(c + 1) * d_pad]
                .copy_from_slice(&sample_vecs[chosen * d_pad..(chosen + 1) * d_pad]);
        }

        // 3. 5 iterations of spherical Lloyd's k-means using AVX2+F16C centroid scoring.
        let mut centroids_f16 = vec![0u16; nlist * d_pad];
        let mut sums = vec![0.0f32; nlist * d_pad];
        let mut counts = vec![0u32; nlist];
        for _ in 0..5 {
            f32_to_f16_slice(&centroids_f32, &mut centroids_f16);
            sums.fill(0.0);
            counts.fill(0);
            for s in 0..sample_n {
                let sv = &sample_vecs[s * d_pad..(s + 1) * d_pad];
                let best_c = Self::nearest_centroid(&centroids_f16, nlist, d_pad, sv);
                counts[best_c] += 1;
                let dst = &mut sums[best_c * d_pad..(best_c + 1) * d_pad];
                for (d, &x) in dst.iter_mut().zip(sv.iter()) {
                    *d += x;
                }
            }
            for c in 0..nlist {
                if counts[c] == 0 {
                    continue;
                }
                let src = &sums[c * d_pad..(c + 1) * d_pad];
                let n = dot_f32(src, src).sqrt();
                if n > 1e-12 {
                    let inv = 1.0f32 / n;
                    let dst = &mut centroids_f32[c * d_pad..(c + 1) * d_pad];
                    for (d, &x) in dst.iter_mut().zip(src.iter()) {
                        *d = x * inv;
                    }
                }
            }
        }
        f32_to_f16_slice(&centroids_f32, &mut centroids_f16);
        self.ivf_checked_at = live_slots.len();

        // Check out-of-sample cluster concentration on a quick probe before committing IVF.
        // If the data is essentially unclustered isotropic noise (mean centroid cosine < 0.25),
        // coarse Voronoi pruning cannot maintain high recall, so retain flat FastScan.
        let probe_n = 512.min(live_slots.len());
        let probe_stride = (live_slots.len() / probe_n).max(1);
        let mut sim_sum = 0.0f64;
        let mut probed = 0usize;
        let mut pidx = 0usize;
        while pidx < live_slots.len() && probed < probe_n {
            let slot = live_slots[pidx];
            let (blk, lane) = self.slot_block_and_lane(slot);
            self.dequant_lane_unit(blk, lane, &mut buf);
            let (_, sim) = Self::nearest_centroid_with_sim(&centroids_f16, nlist, d_pad, &buf);
            sim_sum += sim as f64;
            probed += 1;
            pidx += probe_stride;
        }
        let mean_cluster_sim = (sim_sum / probed.max(1) as f64) as f32;
        if mean_cluster_sim < IVF_MIN_CLUSTER_SIM && self.ivf.is_none() {
            return;
        }

        // 4. Partition all live slots into cluster blocks, copying raw Stage-1 codes bit-identically.
        let bpb = self.bytes_per_block();
        let mut clusters: Vec<IvfCluster> = (0..nlist).map(|_| IvfCluster::default()).collect();
        let mut slot_loc = vec![(u16::MAX, u32::MAX); self.slot_ids.len()];
        let stage1_bits = self.cfg.stage1_bits;

        for &slot in &live_slots {
            let (src_blk, src_lane) = self.slot_block_and_lane(slot);
            self.dequant_lane_unit(src_blk, src_lane, &mut buf);
            let best_c = Self::nearest_centroid(&centroids_f16, nlist, d_pad, &buf);
            let cluster = &mut clusters[best_c];
            let local = cluster.slots.len();
            if local.is_multiple_of(32) {
                cluster.blocks.push(FastScanBlock {
                    codes: vec![0u8; bpb],
                });
            }
            let dst_blk = &mut cluster.blocks[local / 32];
            Self::copy_lane_between_blocks(
                stage1_bits,
                d_pad,
                src_blk,
                src_lane,
                dst_blk,
                local % 32,
            );
            cluster.slots.push(slot as u32);
            slot_loc[slot] = (best_c as u16, local as u32);
        }

        // Free flat block storage; Stage-1 codes now live exclusively inside `ivf.clusters`.
        self.blocks.clear();
        self.blocks.shrink_to_fit();
        self.ivf = Some(IvfIndex {
            nlist,
            centroids_f16,
            clusters,
            slot_loc,
            built_at_count: live_slots.len(),
            mean_cluster_sim,
        });
    }

    fn encode_into_slot(&mut self, slot: usize, vec: &[f32]) {
        let norm_sq = dot_f32(vec, vec);
        let norm = norm_sq.sqrt();
        self.norms[slot] = norm;

        let mut x_rot = vec![0.0f32; self.d_pad];
        if norm > 1e-12 {
            self.rot_s1.rotate_into(vec, &mut x_rot);
            let inv_norm = 1.0f32 / norm;
            for v in &mut x_rot {
                *v *= inv_norm;
            }
        }

        // Stage 1: quantize rotated unit coordinates using analytical N(0, 1) centroids * 1/sqrt(d_pad)
        let sqrt_d = (self.d_pad as f32).sqrt();
        let inv_sqrt_d = 1.0f32 / sqrt_d;
        let centroids = centroids_for_bits(self.cfg.stage1_bits);

        let mut codes = vec![0u8; self.d_pad];
        let mut residual_rot = vec![0.0f32; self.d_pad];
        for i in 0..self.d_pad {
            let c = quantize_coord(x_rot[i] * sqrt_d, centroids);
            codes[i] = c;
            let deq = centroids[c as usize] * inv_sqrt_d;
            residual_rot[i] = (x_rot[i] - deq) * norm;
        }

        // Write Stage-1 codes into either the IVF cluster block or the flat FastScan block.
        if self.ivf.is_some() {
            let best_c = {
                let ivf = self.ivf.as_ref().unwrap();
                if norm > 1e-12 {
                    Self::nearest_centroid(&ivf.centroids_f16, ivf.nlist, self.d_pad, &x_rot)
                } else {
                    0
                }
            };
            let existing = self.ivf.as_ref().unwrap().slot_loc[slot];
            if existing.0 != u16::MAX && existing.0 as usize != best_c {
                self.ivf_remove_slot(slot);
            }
            let bpb = self.bytes_per_block();
            let stage1_bits = self.cfg.stage1_bits;
            let d_pad = self.d_pad;
            let ivf = self.ivf.as_mut().unwrap();
            let loc = ivf.slot_loc[slot];
            let local = if loc.0 as usize == best_c {
                loc.1 as usize
            } else {
                let cluster = &mut ivf.clusters[best_c];
                let idx = cluster.slots.len();
                if idx.is_multiple_of(32) {
                    cluster.blocks.push(FastScanBlock {
                        codes: vec![0u8; bpb],
                    });
                }
                cluster.slots.push(slot as u32);
                ivf.slot_loc[slot] = (best_c as u16, idx as u32);
                idx
            };
            let blk = &mut ivf.clusters[best_c].blocks[local / 32];
            Self::write_codes_to_block(stage1_bits, d_pad, blk, local % 32, &codes);
        } else {
            let blk = &mut self.blocks[slot / 32];
            Self::write_codes_to_block(self.cfg.stage1_bits, self.d_pad, blk, slot % 32, &codes);
        }

        // Stage 2: 1-bit QJL / RaBitQ residual sketch in original space rotated by P_qjl
        if self.cfg.enable_qjl {
            let mut r_orig_pad = vec![0.0f32; self.d_pad];
            self.rot_s1.inverse_rotate_into(&residual_rot, &mut r_orig_pad);
            // Rotate full padded residual by P_qjl (orthogonally preserves <r_orig_pad, y_orig_pad> == <r, y>)
            let mut r_qjl = vec![0.0f32; self.d_pad];
            for i in 0..self.d_pad {
                // Independent sign flip + FWHT on full d_pad
                r_qjl[i] = if crate::vector::fwht::sign_bit(self.rot_qjl.seed(), i) {
                    -r_orig_pad[i]
                } else {
                    r_orig_pad[i]
                };
            }
            crate::vector::fwht::fwht_in_place(&mut r_qjl);
            let inv_s = 1.0f32 / (self.d_pad as f32).sqrt();
            let mut r_norm_sq = 0.0f32;
            let mut r_l1 = 0.0f32;
            for v in &mut r_qjl {
                *v *= inv_s;
                r_norm_sq += *v * *v;
                r_l1 += v.abs();
            }

            // Exact RaBitQ/QJL unbiased scale: ||r||_2^2 / ||r_qjl||_1
            self.qjl_scales[slot] = if r_l1 > 1e-12 { r_norm_sq / r_l1 } else { 0.0 };

            let dst_words = &mut self.qjl_bits[slot * self.qjl_words..(slot + 1) * self.qjl_words];
            dst_words.fill(0);
            for (i, &v) in r_qjl.iter().enumerate() {
                if v >= 0.0 {
                    dst_words[i >> 6] |= 1u64 << (i & 63);
                }
            }
        }
    }

    /// Prepares query rotations and `VPSHUFB` 4-bit FastScan lookup tables once per query.
    pub fn prepare_query(&self, query: &[f32]) -> PreparedQuery {
        let mut pq = PreparedQuery {
            y_rot: Vec::new(),
            y_qjl: Vec::new(),
            luts: Vec::new(),
            lut_offset: 0.0,
            lut_scale: 1.0,
        };
        self.prepare_query_into(query, &mut pq);
        pq
    }

    /// Prepares Stage-1 query rotation and FastScan LUTs without running the Stage-2 QJL FWHT.
    fn prepare_query_stage1_only(&self, query: &[f32]) -> PreparedQuery {
        let mut pq = PreparedQuery {
            y_rot: Vec::new(),
            y_qjl: Vec::new(),
            luts: Vec::new(),
            lut_offset: 0.0,
            lut_scale: 1.0,
        };
        self.prepare_query_into_inner(query, &mut pq, false);
        pq
    }

    /// Prepares query rotations and `VPSHUFB` 4-bit FastScan lookup tables into an existing
    /// [`PreparedQuery`] buffer, avoiding per-query intermediate allocations.
    pub fn prepare_query_into(&self, query: &[f32], pq: &mut PreparedQuery) {
        self.prepare_query_into_inner(query, pq, self.cfg.enable_qjl);
    }

    fn prepare_query_into_inner(&self, query: &[f32], pq: &mut PreparedQuery, compute_qjl: bool) {
        assert_eq!(query.len(), self.cfg.dim, "query dimension mismatch");
        pq.y_rot.resize(self.d_pad, 0.0);
        self.rot_s1.rotate_into(query, &mut pq.y_rot);
        if compute_qjl {
            pq.y_qjl.resize(self.d_pad, 0.0);
            self.rot_qjl.rotate_into(query, &mut pq.y_qjl);
        } else {
            pq.y_qjl.clear();
        }

        let inv_sqrt_d = 1.0f32 / (self.d_pad as f32).sqrt();
        let centroids = centroids_for_bits(self.cfg.stage1_bits);
        let y_rot = &pq.y_rot;

        // Analytical Lloyd-Max Gaussian centroids are symmetric around 0 ([-c_max, ..., +c_max]),
        // so each nibble's exact [min, max] span equals [-half_span, +half_span] with zero
        // intermediate heap buffer needed.
        match self.cfg.stage1_bits {
            1 => {
                let num_nibbles = self.d_pad / 4;
                let c_max = CENTROIDS_1BIT[1];
                let mut max_span = 1e-12f32;
                let mut total_min = 0.0f32;
                for nb in 0..num_nibbles {
                    let b = nb * 4;
                    let half = (y_rot[b].abs()
                        + y_rot[b + 1].abs()
                        + y_rot[b + 2].abs()
                        + y_rot[b + 3].abs())
                        * c_max
                        * inv_sqrt_d;
                    total_min -= half;
                    max_span = max_span.max(2.0 * half);
                }
                let q_max = (60_000.0f32 / num_nibbles as f32).clamp(16.0, 250.0);
                let scale = max_span / q_max;
                let inv_scale = 1.0f32 / scale;
                let k_scale = c_max * inv_sqrt_d * inv_scale;
                pq.luts.clear();
                pq.luts.reserve(num_nibbles);
                for nb in 0..num_nibbles {
                    let b = nb * 4;
                    let a0 = y_rot[b] * k_scale;
                    let a1 = y_rot[b + 1] * k_scale;
                    let a2 = y_rot[b + 2] * k_scale;
                    let a3 = y_rot[b + 3] * k_scale;
                    let base = a0.abs() + a1.abs() + a2.abs() + a3.abs();
                    let p0 = [-a0, a0];
                    let p1 = [-a1, a1];
                    let p2 = [-a2, a2];
                    let p3 = [-a3, a3];
                    let mut lut = [0u8; 16];
                    for (mask, dst) in lut.iter_mut().enumerate() {
                        let v = p0[mask & 1]
                            + p1[(mask >> 1) & 1]
                            + p2[(mask >> 2) & 1]
                            + p3[(mask >> 3) & 1]
                            + base;
                        *dst = v.round().clamp(0.0, q_max) as u8;
                    }
                    pq.luts.push(lut);
                }
                pq.lut_offset = total_min;
                pq.lut_scale = scale;
            }
            2 => {
                let num_nibbles = self.d_pad / 2;
                let c_max = CENTROIDS_2BIT[3];
                let mut max_span = 1e-12f32;
                let mut total_min = 0.0f32;
                for nb in 0..num_nibbles {
                    let b = nb * 2;
                    let half = (y_rot[b].abs() + y_rot[b + 1].abs()) * c_max * inv_sqrt_d;
                    total_min -= half;
                    max_span = max_span.max(2.0 * half);
                }
                let q_max = (60_000.0f32 / num_nibbles as f32).clamp(16.0, 250.0);
                let scale = max_span / q_max;
                let inv_scale = 1.0f32 / scale;
                let c_s: [f32; 4] =
                    std::array::from_fn(|k| CENTROIDS_2BIT[k] * inv_sqrt_d * inv_scale);
                let c_max_s = c_max * inv_sqrt_d * inv_scale;
                pq.luts.clear();
                pq.luts.reserve(num_nibbles);
                for nb in 0..num_nibbles {
                    let b = nb * 2;
                    let y0 = y_rot[b];
                    let y1 = y_rot[b + 1];
                    let base = (y0.abs() + y1.abs()) * c_max_s;
                    let p0 = [y0 * c_s[0], y0 * c_s[1], y0 * c_s[2], y0 * c_s[3]];
                    let p1 = [
                        y1 * c_s[0] + base,
                        y1 * c_s[1] + base,
                        y1 * c_s[2] + base,
                        y1 * c_s[3] + base,
                    ];
                    let mut lut = [0u8; 16];
                    for (hi, &p1h) in p1.iter().enumerate() {
                        let off = hi * 4;
                        lut[off] = (p0[0] + p1h).round().clamp(0.0, q_max) as u8;
                        lut[off + 1] = (p0[1] + p1h).round().clamp(0.0, q_max) as u8;
                        lut[off + 2] = (p0[2] + p1h).round().clamp(0.0, q_max) as u8;
                        lut[off + 3] = (p0[3] + p1h).round().clamp(0.0, q_max) as u8;
                    }
                    pq.luts.push(lut);
                }
                pq.lut_offset = total_min;
                pq.lut_scale = scale;
            }
            4 => {
                let num_nibbles = self.d_pad;
                let c_max = centroids[15];
                let mut max_span = 1e-12f32;
                let mut total_min = 0.0f32;
                for &yr in y_rot.iter().take(num_nibbles) {
                    let half = yr.abs() * c_max * inv_sqrt_d;
                    total_min -= half;
                    max_span = max_span.max(2.0 * half);
                }
                let q_max = (60_000.0f32 / num_nibbles as f32).clamp(16.0, 250.0);
                let scale = max_span / q_max;
                let inv_scale = 1.0f32 / scale;
                let c_s: [f32; 16] =
                    std::array::from_fn(|k| CENTROIDS_4BIT[k] * inv_sqrt_d * inv_scale);
                let c_max_s = c_max * inv_sqrt_d * inv_scale;
                pq.luts.clear();
                pq.luts.reserve(num_nibbles);
                for &yr in y_rot.iter().take(num_nibbles) {
                    let base = yr.abs() * c_max_s;
                    let mut lut = [0u8; 16];
                    for k in 0..16usize {
                        lut[k] = (yr * c_s[k] + base).round().clamp(0.0, q_max) as u8;
                    }
                    pq.luts.push(lut);
                }
                pq.lut_offset = total_min;
                pq.lut_scale = scale;
            }
            3 => {
                pq.luts.clear();
                pq.lut_offset = 0.0;
                pq.lut_scale = 1.0;
            }
            _ => unreachable!(),
        }
    }

    /// Exact float Stage-1 inner product for a single slot (used for QJL reranking & bias evaluation).
    fn stage1_exact_slot(&self, slot: usize, y_rot: &[f32]) -> f32 {
        let (blk, lane) = self.slot_block_and_lane(slot);
        let inv_sqrt_d = 1.0f32 / (self.d_pad as f32).sqrt();
        let centroids = centroids_for_bits(self.cfg.stage1_bits);
        let mut acc = 0.0f32;
        match self.cfg.stage1_bits {
            1 => {
                let num_groups = self.d_pad / 8;
                for g in 0..num_groups {
                    let byte = blk.codes[g * 32 + lane];
                    let b = g * 8;
                    for k in 0..8 {
                        acc += y_rot[b + k] * centroids[((byte >> k) & 1) as usize];
                    }
                }
            }
            2 => {
                let num_groups = self.d_pad / 4;
                for g in 0..num_groups {
                    let byte = blk.codes[g * 32 + lane];
                    let b = g * 4;
                    acc += y_rot[b] * centroids[(byte & 3) as usize];
                    acc += y_rot[b + 1] * centroids[((byte >> 2) & 3) as usize];
                    acc += y_rot[b + 2] * centroids[((byte >> 4) & 3) as usize];
                    acc += y_rot[b + 3] * centroids[((byte >> 6) & 3) as usize];
                }
            }
            3 => {
                let bytes_per_vec = (self.d_pad * 3) / 8;
                let src = &blk.codes[lane * bytes_per_vec..(lane + 1) * bytes_per_vec];
                let mut bi = 0usize;
                for g in 0..(self.d_pad / 8) {
                    let v = (src[bi] as u32)
                        | ((src[bi + 1] as u32) << 8)
                        | ((src[bi + 2] as u32) << 16);
                    bi += 3;
                    let b = g * 8;
                    for k in 0..8 {
                        acc += y_rot[b + k] * centroids[((v >> (k * 3)) & 7) as usize];
                    }
                }
            }
            4 => {
                let num_groups = self.d_pad / 2;
                for g in 0..num_groups {
                    let byte = blk.codes[g * 32 + lane];
                    let b = g * 2;
                    acc += y_rot[b] * centroids[(byte & 0x0F) as usize];
                    acc += y_rot[b + 1] * centroids[(byte >> 4) as usize];
                }
            }
            _ => unreachable!(),
        }
        acc * inv_sqrt_d * self.norms[slot]
    }

    /// Computes only the Stage-2 QJL residual correction `qjl_scale * <sign(P_qjl r), P_qjl y>`
    /// for a dense `slot` (returns `0.0` if QJL is disabled or the slot is tombstoned).
    #[inline]
    pub fn qjl_correction_slot(&self, slot: usize, pq: &PreparedQuery) -> f32 {
        if !self.cfg.enable_qjl || !self.live[slot] {
            return 0.0;
        }
        let bits = &self.qjl_bits[slot * self.qjl_words..(slot + 1) * self.qjl_words];
        self.qjl_scales[slot] * qjl_asymmetric_dot(bits, &pq.y_qjl)
    }

    /// Computes the full unbiased TurboQuant + QJL inner-product estimate for a dense `slot`
    /// without a `HashMap` lookup. Returns `0.0` for tombstoned slots.
    #[inline]
    pub fn estimate_inner_product_slot(&self, slot: usize, pq: &PreparedQuery) -> f32 {
        if !self.live[slot] {
            return 0.0;
        }
        let s1 = self.stage1_exact_slot(slot, &pq.y_rot);
        if !self.cfg.enable_qjl {
            return s1;
        }
        s1 + self.qjl_correction_slot(slot, pq)
    }

    /// Computes the full unbiased TurboQuant + QJL inner-product estimate for a given `id`.
    pub fn estimate_inner_product(&self, id: u64, pq: &PreparedQuery) -> Option<f32> {
        let &slot = self.id_to_slot.get(&id)?;
        if !self.live[slot] {
            return None;
        }
        Some(self.estimate_inner_product_slot(slot, pq))
    }

    /// Batch Stage-1 inner-product estimation for every dense slot in `0..self.slot_len()`
    /// using the contiguous AVX2 `VPSHUFB` 32-vector FastScan path (`B ∈ {1, 2, 4}`) or
    /// 3-bit packed scan (`B = 3`). Tombstoned slots are written as `0.0`.
    pub fn score_all_stage1_prepared(&self, pq: &PreparedQuery) -> Vec<f32> {
        let n_slots = self.slot_ids.len();
        let mut out = vec![0.0f32; n_slots];
        if n_slots == 0 || self.live_count == 0 {
            return out;
        }

        if self.cfg.stage1_bits == 3 {
            for (slot, dst) in out.iter_mut().enumerate() {
                if self.live[slot] {
                    *dst = self.stage1_exact_slot(slot, &pq.y_rot);
                }
            }
            return out;
        }

        let mut acc = [0u16; 32];
        if let Some(ivf) = &self.ivf {
            for cluster in &ivf.clusters {
                let n_cluster = cluster.slots.len();
                for (blk_idx, blk) in cluster.blocks.iter().enumerate() {
                    fastscan_4bit_lut_32(&blk.codes, &pq.luts, &mut acc);
                    let base = blk_idx * 32;
                    let end_lane = (n_cluster - base).min(32);
                    for (lane, &raw_u16) in acc.iter().enumerate().take(end_lane) {
                        let slot = cluster.slots[base + lane] as usize;
                        if self.live[slot] {
                            let unit_dot = pq.lut_offset + (raw_u16 as f32) * pq.lut_scale;
                            out[slot] = unit_dot * self.norms[slot];
                        }
                    }
                }
            }
        } else {
            for (blk_idx, blk) in self.blocks.iter().enumerate() {
                fastscan_4bit_lut_32(&blk.codes, &pq.luts, &mut acc);
                let base_slot = blk_idx * 32;
                let end_lane = (n_slots - base_slot).min(32);
                for (lane, &raw_u16) in acc.iter().enumerate().take(end_lane) {
                    let slot = base_slot + lane;
                    if self.live[slot] {
                        let unit_dot = pq.lut_offset + (raw_u16 as f32) * pq.lut_scale;
                        out[slot] = unit_dot * self.norms[slot];
                    }
                }
            }
        }
        out
    }

    /// Contiguous batch inner-product estimation for every dense slot in `0..self.slot_len()`,
    /// combining AVX2 `VPSHUFB` 32-vector FastScan (Stage 1) with AVX2 1-bit QJL residual
    /// correction (Stage 2, when enabled) with zero `HashMap` lookups.
    pub fn score_all_prepared(&self, pq: &PreparedQuery) -> Vec<f32> {
        let mut out = self.score_all_stage1_prepared(pq);
        if !self.cfg.enable_qjl || self.live_count == 0 {
            return out;
        }
        let words = self.qjl_words;
        for (slot, dst) in out.iter_mut().enumerate() {
            if self.live[slot] {
                let bits = &self.qjl_bits[slot * words..(slot + 1) * words];
                let qjl_dot = qjl_asymmetric_dot(bits, &pq.y_qjl);
                *dst += self.qjl_scales[slot] * qjl_dot;
            }
        }
        out
    }

    /// Top-`k` inner-product search using IVF coarse-cluster pruning (above `4,096` vectors) +
    /// AVX2 `VPSHUFB` FastScan Stage-1 + Stage-2 unbiased QJL reranking over the top `rerank_k`
    /// candidates.
    pub fn search(&self, query: &[f32], k: usize, rerank_k: usize) -> Vec<VectorHit> {
        self.search_inner(query, k, rerank_k, 0, self.cfg.enable_qjl)
    }

    /// Top-`k` Stage-1 candidate search (IVF coarse-cluster pruning + AVX2 `VPSHUFB` FastScan),
    /// skipping Stage-2 QJL reranking when the caller immediately rescores candidates in exact
    /// `f16`/`f32` precision.
    pub fn search_stage1(&self, query: &[f32], k: usize) -> Vec<VectorHit> {
        self.search_inner(query, k, k, 0, false)
    }

    /// Top-`k` inner-product search with explicit IVF cluster probe count (`nprobe = 0` picks an
    /// adaptive default based on `nlist`, cluster concentration, and `rerank_k`).
    pub fn search_with_nprobe(
        &self,
        query: &[f32],
        k: usize,
        rerank_k: usize,
        nprobe_override: usize,
    ) -> Vec<VectorHit> {
        self.search_inner(query, k, rerank_k, nprobe_override, self.cfg.enable_qjl)
    }

    fn search_inner(
        &self,
        query: &[f32],
        k: usize,
        rerank_k: usize,
        nprobe_override: usize,
        run_qjl: bool,
    ) -> Vec<VectorHit> {
        if k == 0 || self.live_count == 0 {
            return Vec::new();
        }
        let pq = if run_qjl {
            self.prepare_query(query)
        } else {
            self.prepare_query_stage1_only(query)
        };
        let cand_k = if run_qjl { rerank_k.max(k) } else { k };

        let mut cands: Vec<(usize, f32)> = Vec::with_capacity(cand_k + 64);
        let mut min_cand_score = f32::NEG_INFINITY;

        if let Some(ivf) = &self.ivf {
            let nlist = ivf.nlist;
            let mut c_scores = [0.0f32; 512];
            batch_dot_f16_f32_contiguous(
                &ivf.centroids_f16,
                self.d_pad,
                &pq.y_rot,
                &mut c_scores[..nlist],
            );

            let nprobe = if nprobe_override > 0 {
                nprobe_override.min(nlist)
            } else {
                let avg_cluster = (self.live_count / nlist.max(1)).max(1);
                let min_for_cands = (cand_k * 6).div_ceil(avg_cluster);
                let base = if ivf.mean_cluster_sim >= 0.50 {
                    (nlist / 14).clamp(12, 24)
                } else if ivf.mean_cluster_sim >= 0.35 {
                    (nlist / 8).clamp(20, 40)
                } else {
                    (nlist / 4).clamp(32, 80)
                };
                base.max(min_for_cands).min(nlist)
            };

            let mut order: [(u16, f32); 512] = [(0, 0.0); 512];
            for (c, dst) in order.iter_mut().take(nlist).enumerate() {
                *dst = (c as u16, c_scores[c]);
            }
            let ord_slice = &mut order[..nlist];
            if nprobe < nlist {
                ord_slice.select_nth_unstable_by(nprobe - 1, |a, b| b.1.total_cmp(&a.1));
            }

            if self.cfg.stage1_bits == 3 {
                for &(c_id, _) in &ord_slice[..nprobe] {
                    let cluster = &ivf.clusters[c_id as usize];
                    for &slot_u32 in &cluster.slots {
                        let slot = slot_u32 as usize;
                        if !self.live[slot] {
                            continue;
                        }
                        let s = self.stage1_exact_slot(slot, &pq.y_rot);
                        if cands.len() < cand_k || s > min_cand_score {
                            cands.push((slot, s));
                            if cands.len() >= cand_k * 2 {
                                cands.select_nth_unstable_by(cand_k - 1, |a, b| {
                                    b.1.total_cmp(&a.1)
                                });
                                cands.truncate(cand_k);
                                min_cand_score =
                                    cands.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
                            }
                        }
                    }
                }
            } else {
                let mut acc = [0u16; 32];
                for &(c_id, _) in &ord_slice[..nprobe] {
                    let cluster = &ivf.clusters[c_id as usize];
                    let n_cluster = cluster.slots.len();
                    if n_cluster == 0 {
                        continue;
                    }
                    for (blk_idx, blk) in cluster.blocks.iter().enumerate() {
                        fastscan_4bit_lut_32(&blk.codes, &pq.luts, &mut acc);
                        let base = blk_idx * 32;
                        let end_lane = (n_cluster - base).min(32);
                        for (lane, &raw_u16) in acc.iter().enumerate().take(end_lane) {
                            let slot = cluster.slots[base + lane] as usize;
                            if !self.live[slot] {
                                continue;
                            }
                            let unit_dot = pq.lut_offset + (raw_u16 as f32) * pq.lut_scale;
                            let s = unit_dot * self.norms[slot];
                            if cands.len() < cand_k || s > min_cand_score {
                                cands.push((slot, s));
                            }
                        }
                        if cands.len() >= cand_k * 2 + 32 {
                            cands.select_nth_unstable_by(cand_k - 1, |a, b| b.1.total_cmp(&a.1));
                            cands.truncate(cand_k);
                            min_cand_score =
                                cands.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
                        }
                    }
                }
            }
        } else if self.cfg.stage1_bits == 3 {
            // Flat 3-bit packed scan
            for slot in 0..self.slot_ids.len() {
                if !self.live[slot] {
                    continue;
                }
                let s = self.stage1_exact_slot(slot, &pq.y_rot);
                if cands.len() < cand_k || s > min_cand_score {
                    cands.push((slot, s));
                    if cands.len() >= cand_k * 2 {
                        cands.select_nth_unstable_by(cand_k - 1, |a, b| b.1.total_cmp(&a.1));
                        cands.truncate(cand_k);
                        min_cand_score = cands
                            .iter()
                            .map(|x| x.1)
                            .fold(f32::INFINITY, f32::min);
                    }
                }
            }
        } else {
            // Flat AVX2 VPSHUFB 32-vector FastScan
            let mut acc = [0u16; 32];
            for (blk_idx, blk) in self.blocks.iter().enumerate() {
                fastscan_4bit_lut_32(&blk.codes, &pq.luts, &mut acc);
                let base_slot = blk_idx * 32;
                let end_lane = (self.slot_ids.len() - base_slot).min(32);
                for (lane, &raw_u16) in acc.iter().enumerate().take(end_lane) {
                    let slot = base_slot + lane;
                    if !self.live[slot] {
                        continue;
                    }
                    let unit_dot = pq.lut_offset + (raw_u16 as f32) * pq.lut_scale;
                    let s = unit_dot * self.norms[slot];
                    if cands.len() < cand_k || s > min_cand_score {
                        cands.push((slot, s));
                    }
                }
                if cands.len() >= cand_k * 2 + 32 {
                    cands.select_nth_unstable_by(cand_k - 1, |a, b| b.1.total_cmp(&a.1));
                    cands.truncate(cand_k);
                    min_cand_score = cands
                        .iter()
                        .map(|x| x.1)
                        .fold(f32::INFINITY, f32::min);
                }
            }
        }

        if cands.len() > cand_k {
            cands.select_nth_unstable_by(cand_k - 1, |a, b| b.1.total_cmp(&a.1));
            cands.truncate(cand_k);
        }

        // Stage-2 unbiased QJL residual correction on top candidates
        let mut results: Vec<VectorHit> = if run_qjl {
            cands
                .into_iter()
                .map(|(slot, _)| {
                    let s1 = self.stage1_exact_slot(slot, &pq.y_rot);
                    let bits = &self.qjl_bits[slot * self.qjl_words..(slot + 1) * self.qjl_words];
                    let qjl_dot = qjl_asymmetric_dot(bits, &pq.y_qjl);
                    VectorHit {
                        id: self.slot_ids[slot],
                        score: s1 + self.qjl_scales[slot] * qjl_dot,
                    }
                })
                .collect()
        } else {
            cands
                .into_iter()
                .map(|(slot, score)| VectorHit {
                    id: self.slot_ids[slot],
                    score,
                })
                .collect()
        };

        results.sort_by(|a, b| b.score.total_cmp(&a.score));
        results.truncate(k);
        results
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
        let pq = idx.prepare_query(&q);
        let all_s1 = idx.score_all_stage1_prepared(&pq);
        assert_eq!(all_s1.len(), n);
        let mut bias_sum = 0.0f64;
        for (i, v) in vecs.iter().enumerate() {
            let exact = dot_f32(v, &q);
            let est = idx.estimate_inner_product(i as u64, &pq).unwrap();
            bias_sum += (est - exact) as f64;
            let s1_exact = idx.stage1_exact_slot(i, &pq.y_rot);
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
}
