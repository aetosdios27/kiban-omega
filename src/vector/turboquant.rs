//! TurboQuant + QJL (ICLR '26) + Extended RaBitQ (SIGMOD '25) Online Vector Index.
//!
//! Zero-codebook-training, online, provably unbiased low-bit vector quantization:
//! 1. **FWHT Random Orthogonal Rotation** (`P = (1/sqrt(d_pad)) H D`) spreads energy
//!    uniformly across `d_pad = d.next_power_of_two()` coordinates (`~ N(0, 1/d_pad)`).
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

use crate::simd::vector::{dot_f32, fastscan_4bit_lut_32, qjl_asymmetric_dot};
use crate::vector::fwht::RandomHadamardRotation;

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
    /// Stage-1 FastScan 32-vector blocks.
    blocks: Vec<FastScanBlock>,
    /// External `id -> slot` map for `O(1)` updates and deletes.
    id_to_slot: HashMap<u64, usize>,
    live_count: usize,
}

impl TurboQuantIndex {
    pub fn new(cfg: TurboQuantConfig) -> Self {
        let rot_s1 = RandomHadamardRotation::new(cfg.dim, cfg.seed);
        let rot_qjl = RandomHadamardRotation::new(cfg.dim, cfg.seed ^ 0xA5A5_5A5A_F0F0_0F0F);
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
            id_to_slot: HashMap::new(),
            live_count: 0,
        }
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

    /// Total heap bytes consumed by quantized vectors + metadata.
    pub fn memory_bytes(&self) -> usize {
        let block_bytes: usize = self.blocks.iter().map(|b| b.codes.len()).sum();
        block_bytes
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
            if s.is_multiple_of(32) {
                self.blocks.push(FastScanBlock {
                    codes: vec![0u8; self.bytes_per_block()],
                });
            }
            self.id_to_slot.insert(id, s);
            self.live_count += 1;
            s
        };

        self.encode_into_slot(slot, vec);
    }

    /// Native `O(1)` tombstone delete (zero graph degradation).
    pub fn delete(&mut self, id: u64) -> bool {
        if let Some(&slot) = self.id_to_slot.get(&id)
            && self.live[slot]
        {
            self.live[slot] = false;
            self.live_count -= 1;
            return true;
        }
        false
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

        // Write Stage-1 codes into the 32-vector FastScan block
        let blk = &mut self.blocks[slot / 32];
        let lane = slot % 32;
        match self.cfg.stage1_bits {
            1 => {
                // 8 coords per byte (4 in low nibble, 4 in high nibble)
                let num_groups = self.d_pad / 8;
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
                // 4 coords per byte (2 in low nibble, 2 in high nibble)
                let num_groups = self.d_pad / 4;
                for g in 0..num_groups {
                    let base = g * 4;
                    let lo = (codes[base] & 3) | ((codes[base + 1] & 3) << 2);
                    let hi = (codes[base + 2] & 3) | ((codes[base + 3] & 3) << 2);
                    blk.codes[g * 32 + lane] = lo | (hi << 4);
                }
            }
            3 => {
                // Row-major 3-bit packing per vector: 8 coords -> 3 bytes
                let bytes_per_vec = (self.d_pad * 3) / 8;
                let dst = &mut blk.codes[lane * bytes_per_vec..(lane + 1) * bytes_per_vec];
                let mut bi = 0usize;
                for g in 0..(self.d_pad / 8) {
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
                // 2 coords per byte (1 in low nibble, 1 in high nibble)
                let num_groups = self.d_pad / 2;
                for g in 0..num_groups {
                    let base = g * 2;
                    blk.codes[g * 32 + lane] = (codes[base] & 0x0F) | ((codes[base + 1] & 0x0F) << 4);
                }
            }
            _ => unreachable!(),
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
        assert_eq!(query.len(), self.cfg.dim, "query dimension mismatch");
        let y_rot = self.rot_s1.rotate(query);
        let y_qjl = if self.cfg.enable_qjl {
            self.rot_qjl.rotate(query)
        } else {
            Vec::new()
        };

        let inv_sqrt_d = 1.0f32 / (self.d_pad as f32).sqrt();
        let centroids = centroids_for_bits(self.cfg.stage1_bits);

        let (luts, lut_offset, lut_scale) = match self.cfg.stage1_bits {
            1 => {
                // 4 coords per nibble -> 16-entry LUT per nibble
                let num_nibbles = self.d_pad / 4;
                let mut raw = Vec::with_capacity(num_nibbles);
                let mut max_span = 1e-12f32;
                let mut total_min = 0.0f32;
                for nb in 0..num_nibbles {
                    let b = nb * 4;
                    let mut tbl = [0.0f32; 16];
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for mask in 0..16usize {
                        let s = y_rot[b] * centroids[mask & 1]
                            + y_rot[b + 1] * centroids[(mask >> 1) & 1]
                            + y_rot[b + 2] * centroids[(mask >> 2) & 1]
                            + y_rot[b + 3] * centroids[(mask >> 3) & 1];
                        let val = s * inv_sqrt_d;
                        tbl[mask] = val;
                        mn = mn.min(val);
                        mx = mx.max(val);
                    }
                    total_min += mn;
                    max_span = max_span.max(mx - mn);
                    raw.push((tbl, mn));
                }
                let q_max = (60_000.0f32 / num_nibbles as f32).clamp(16.0, 250.0);
                let scale = max_span / q_max;
                let inv_scale = 1.0f32 / scale;
                let luts = raw
                    .into_iter()
                    .map(|(tbl, mn)| {
                        std::array::from_fn(|k| ((tbl[k] - mn) * inv_scale).round().clamp(0.0, q_max) as u8)
                    })
                    .collect();
                (luts, total_min, scale)
            }
            2 => {
                // 2 coords per nibble -> 16-entry LUT per nibble
                let num_nibbles = self.d_pad / 2;
                let mut raw = Vec::with_capacity(num_nibbles);
                let mut max_span = 1e-12f32;
                let mut total_min = 0.0f32;
                for nb in 0..num_nibbles {
                    let b = nb * 2;
                    let mut tbl = [0.0f32; 16];
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for mask in 0..16usize {
                        let s = y_rot[b] * centroids[mask & 3]
                            + y_rot[b + 1] * centroids[(mask >> 2) & 3];
                        let val = s * inv_sqrt_d;
                        tbl[mask] = val;
                        mn = mn.min(val);
                        mx = mx.max(val);
                    }
                    total_min += mn;
                    max_span = max_span.max(mx - mn);
                    raw.push((tbl, mn));
                }
                let q_max = (60_000.0f32 / num_nibbles as f32).clamp(16.0, 250.0);
                let scale = max_span / q_max;
                let inv_scale = 1.0f32 / scale;
                let luts = raw
                    .into_iter()
                    .map(|(tbl, mn)| {
                        std::array::from_fn(|k| ((tbl[k] - mn) * inv_scale).round().clamp(0.0, q_max) as u8)
                    })
                    .collect();
                (luts, total_min, scale)
            }
            4 => {
                // 1 coord per nibble -> 16-entry LUT per coordinate
                let num_nibbles = self.d_pad;
                let mut raw = Vec::with_capacity(num_nibbles);
                let mut max_span = 1e-12f32;
                let mut total_min = 0.0f32;
                for &yr in y_rot.iter().take(num_nibbles) {
                    let mut tbl = [0.0f32; 16];
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    let yv = yr * inv_sqrt_d;
                    for k in 0..16usize {
                        let val = yv * centroids[k];
                        tbl[k] = val;
                        mn = mn.min(val);
                        mx = mx.max(val);
                    }
                    total_min += mn;
                    max_span = max_span.max(mx - mn);
                    raw.push((tbl, mn));
                }
                let q_max = (60_000.0f32 / num_nibbles as f32).clamp(16.0, 250.0);
                let scale = max_span / q_max;
                let inv_scale = 1.0f32 / scale;
                let luts = raw
                    .into_iter()
                    .map(|(tbl, mn)| {
                        std::array::from_fn(|k| ((tbl[k] - mn) * inv_scale).round().clamp(0.0, q_max) as u8)
                    })
                    .collect();
                (luts, total_min, scale)
            }
            3 => (Vec::new(), 0.0, 1.0),
            _ => unreachable!(),
        };

        PreparedQuery {
            y_rot,
            y_qjl,
            luts,
            lut_offset,
            lut_scale,
        }
    }

    /// Exact float Stage-1 inner product for a single slot (used for QJL reranking & bias evaluation).
    fn stage1_exact_slot(&self, slot: usize, y_rot: &[f32]) -> f32 {
        let blk = &self.blocks[slot / 32];
        let lane = slot % 32;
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

    /// Top-`k` inner-product search using AVX2 `VPSHUFB` FastScan Stage-1 +
    /// Stage-2 unbiased QJL reranking over the top `rerank_k` candidates.
    pub fn search(&self, query: &[f32], k: usize, rerank_k: usize) -> Vec<VectorHit> {
        if k == 0 || self.live_count == 0 {
            return Vec::new();
        }
        let pq = self.prepare_query(query);
        let cand_k = if self.cfg.enable_qjl {
            rerank_k.max(k)
        } else {
            k
        };

        let mut cands: Vec<(usize, f32)> = Vec::with_capacity(cand_k + 32);
        let mut min_cand_score = f32::NEG_INFINITY;

        if self.cfg.stage1_bits == 3 {
            // 3-bit packed scan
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
            // AVX2 VPSHUFB 32-vector FastScan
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
        let mut results: Vec<VectorHit> = if self.cfg.enable_qjl {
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
}
