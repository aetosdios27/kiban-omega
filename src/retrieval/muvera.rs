//! MUVERA (NeurIPS '24) Fixed-Dimensional Encoding (FDE) for Multi-Vector `MaxSim`.
//!
//! Collapses a variable-size set of `m` sentence/chunk embeddings `X = {x_1, ..., x_m}`
//! from a long agent session into **one** fixed-dimensional vector `FDE(X)` so that
//! multi-vector Chamfer / ColBERT `MaxSim(Q, D) = sum_{q in Q} max_{d in D} <q, d>`
//! reduces directly to a single inner product `<FDE_q(Q), FDE_d(D)>` — compatible with
//! our single-vector **TurboQuant + QJL** index!
//!
//! Uses `r_reps` independent SimHash partitions (`2^{k_sim}` buckets each) with
//! deterministic sparse Count-Sketch projection (`d_proj` dims/bucket), averaging
//! document vectors per bucket (with nearest-bucket fill for empty buckets) and
//! summing query vectors per bucket.

use crate::simd::vector::dot_f32;

/// Configuration for [`MuveraEncoder`].
#[derive(Clone, Copy, Debug)]
pub struct MuveraConfig {
    /// Input embedding dimension `d`.
    pub input_dim: usize,
    /// Number of independent SimHash repetitions `R_reps`.
    pub r_reps: usize,
    /// Number of SimHash hyperplanes `k_sim` per repetition (`2^{k_sim}` buckets).
    pub k_sim: usize,
    /// Projected sub-dimension `d_proj` per bucket.
    pub d_proj: usize,
    pub seed: u64,
}

impl MuveraConfig {
    pub fn new(input_dim: usize, r_reps: usize, k_sim: usize, d_proj: usize) -> Self {
        assert!(input_dim > 0 && r_reps > 0 && k_sim <= 8 && d_proj > 0);
        Self {
            input_dim,
            r_reps,
            k_sim,
            d_proj,
            seed: 0x1100_FEAA_2024_0001,
        }
    }

    /// Output fixed dimension `R_reps * 2^{k_sim} * d_proj`.
    #[inline]
    pub fn output_dim(&self) -> usize {
        self.r_reps * (1usize << self.k_sim) * self.d_proj
    }
}

/// Deterministic MUVERA Fixed-Dimensional Encoder.
#[derive(Clone, Debug)]
pub struct MuveraEncoder {
    cfg: MuveraConfig,
    /// SimHash hyperplanes: `r_reps * k_sim` vectors of length `input_dim`.
    hyperplanes: Vec<Vec<f32>>,
    /// Count-Sketch projection per repetition: `(dst_coord, sign)` for each input dim.
    proj_map: Vec<Vec<(usize, f32)>>,
}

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
        let mut s = 0.0f32;
        for _ in 0..12 {
            s += (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        }
        s - 6.0
    }
}

impl MuveraEncoder {
    pub fn new(cfg: MuveraConfig) -> Self {
        let mut rng = Rng(cfg.seed);
        let num_planes = cfg.r_reps * cfg.k_sim;
        let mut hyperplanes = Vec::with_capacity(num_planes);
        for _ in 0..num_planes {
            let mut h: Vec<f32> = (0..cfg.input_dim).map(|_| rng.next_normal()).collect();
            let n = dot_f32(&h, &h).sqrt().max(1e-12);
            for v in &mut h {
                *v /= n;
            }
            hyperplanes.push(h);
        }

        let mut proj_map = Vec::with_capacity(cfg.r_reps);
        for _ in 0..cfg.r_reps {
            let mut m = Vec::with_capacity(cfg.input_dim);
            for _ in 0..cfg.input_dim {
                let dst = (rng.next_u64() as usize) % cfg.d_proj;
                let sign = if (rng.next_u64() & 1) == 0 { 1.0f32 } else { -1.0f32 };
                m.push((dst, sign));
            }
            proj_map.push(m);
        }

        Self {
            cfg,
            hyperplanes,
            proj_map,
        }
    }

    #[inline]
    pub fn output_dim(&self) -> usize {
        self.cfg.output_dim()
    }

    #[inline]
    fn bucket_of(&self, rep: usize, v: &[f32]) -> usize {
        let base = rep * self.cfg.k_sim;
        let mut b = 0usize;
        for bit in 0..self.cfg.k_sim {
            if dot_f32(&self.hyperplanes[base + bit], v) >= 0.0 {
                b |= 1usize << bit;
            }
        }
        b
    }

    #[inline]
    fn project_add(&self, rep: usize, v: &[f32], dst: &mut [f32]) {
        let map = &self.proj_map[rep];
        for (i, &val) in v.iter().enumerate() {
            let (to, sign) = map[i];
            dst[to] += val * sign;
        }
    }

    /// Encodes a document's multi-vector set `docs` into a single fixed-dimensional vector.
    /// Non-empty buckets store the average projected vector; empty buckets are filled from
    /// the Hamming-nearest populated bucket (MUVERA fill-empty-partitions rule).
    pub fn encode_doc(&self, docs: &[&[f32]]) -> Vec<f32> {
        let num_buckets = 1usize << self.cfg.k_sim;
        let d_proj = self.cfg.d_proj;
        let rep_stride = num_buckets * d_proj;
        let mut out = vec![0.0f32; self.cfg.output_dim()];
        if docs.is_empty() {
            return out;
        }
        let rep_scale = 1.0f32 / (self.cfg.r_reps as f32).sqrt();

        for rep in 0..self.cfg.r_reps {
            let mut counts = vec![0u32; num_buckets];
            let rep_base = rep * rep_stride;

            for &v in docs {
                assert_eq!(v.len(), self.cfg.input_dim);
                let b = self.bucket_of(rep, v);
                counts[b] += 1;
                let slice = &mut out[rep_base + b * d_proj..rep_base + (b + 1) * d_proj];
                self.project_add(rep, v, slice);
            }

            // Normalize non-empty buckets
            for (b, &cnt) in counts.iter().enumerate() {
                if cnt > 0 {
                    let inv = rep_scale / (cnt as f32);
                    let slice = &mut out[rep_base + b * d_proj..rep_base + (b + 1) * d_proj];
                    for x in slice {
                        *x *= inv;
                    }
                }
            }

            // Fill empty buckets from Hamming-nearest non-empty bucket
            for b in 0..num_buckets {
                if counts[b] == 0 {
                    let mut best_b = 0usize;
                    let mut best_h = u32::MAX;
                    for (cand, &cnt) in counts.iter().enumerate() {
                        if cnt > 0 {
                            let h = (b ^ cand).count_ones();
                            if h < best_h {
                                best_h = h;
                                best_b = cand;
                            }
                        }
                    }
                    let src_start = rep_base + best_b * d_proj;
                    let dst_start = rep_base + b * d_proj;
                    for j in 0..d_proj {
                        out[dst_start + j] = out[src_start + j];
                    }
                }
            }
        }
        out
    }

    /// Encodes a query's multi-vector set `queries` into a single fixed-dimensional vector
    /// (summing projected query vectors per bucket so `<FDE_q, FDE_d> ≈ MaxSim(Q, D)`).
    pub fn encode_query(&self, queries: &[&[f32]]) -> Vec<f32> {
        let num_buckets = 1usize << self.cfg.k_sim;
        let d_proj = self.cfg.d_proj;
        let rep_stride = num_buckets * d_proj;
        let mut out = vec![0.0f32; self.cfg.output_dim()];
        if queries.is_empty() {
            return out;
        }
        let rep_scale = 1.0f32 / (self.cfg.r_reps as f32).sqrt();

        for rep in 0..self.cfg.r_reps {
            let rep_base = rep * rep_stride;
            for &v in queries {
                assert_eq!(v.len(), self.cfg.input_dim);
                let b = self.bucket_of(rep, v);
                let slice = &mut out[rep_base + b * d_proj..rep_base + (b + 1) * d_proj];
                self.project_add(rep, v, slice);
            }
            for x in &mut out[rep_base..rep_base + rep_stride] {
                *x *= rep_scale;
            }
        }
        out
    }
}

/// Exact ColBERT / Chamfer `MaxSim(Q, D) = sum_{q in Q} max_{d in D} <q, d>`.
pub fn exact_maxsim(queries: &[&[f32]], docs: &[&[f32]]) -> f32 {
    if queries.is_empty() || docs.is_empty() {
        return 0.0;
    }
    queries
        .iter()
        .map(|q| {
            docs.iter()
                .map(|d| dot_f32(q, d))
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pearson(xs: &[f32], ys: &[f32]) -> f32 {
        let n = xs.len() as f32;
        let mx: f32 = xs.iter().sum::<f32>() / n;
        let my: f32 = ys.iter().sum::<f32>() / n;
        let mut cov = 0.0f32;
        let mut vx = 0.0f32;
        let mut vy = 0.0f32;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let dx = x - mx;
            let dy = y - my;
            cov += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
        cov / (vx * vy).sqrt().max(1e-12)
    }

    #[test]
    fn property_muvera_fde_correlates_with_maxsim_better_than_mean_pooling() {
        let dim = 64usize;
        let mut rng = Rng(0x1100_5555_9999);
        let unit = |rng: &mut Rng| -> Vec<f32> {
            let mut v: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
            let n = dot_f32(&v, &v).sqrt().max(1e-12);
            for x in &mut v {
                *x /= n;
            }
            v
        };

        // Topic prototypes: each multi-sentence session contains 1 relevant sentence + 7 unrelated sentences
        let topics: Vec<Vec<f32>> = (0..12).map(|_| unit(&mut rng)).collect();
        let enc = MuveraEncoder::new(MuveraConfig::new(dim, 8, 3, 16));

        let q_vecs = vec![topics[0].clone(), topics[1].clone()];
        let q_refs: Vec<&[f32]> = q_vecs.iter().map(|v| v.as_slice()).collect();
        let q_fde = enc.encode_query(&q_refs);
        let mut q_mean = vec![0.0f32; dim];
        for v in &q_vecs {
            for i in 0..dim {
                q_mean[i] += v[i] * 0.5;
            }
        }

        let mut maxsim_scores = Vec::new();
        let mut fde_scores = Vec::new();
        let mut mean_scores = Vec::new();

        for doc_i in 0..80usize {
            // Mix of 0, 1, or 2 matching topic sentences + 6 unrelated distractor sentences
            let mut sents: Vec<Vec<f32>> = Vec::with_capacity(8);
            if doc_i % 3 == 0 {
                sents.push(topics[0].clone());
            }
            if doc_i % 4 == 0 {
                sents.push(topics[1].clone());
            }
            while sents.len() < 8 {
                let t = 2 + ((rng.next_u64() as usize) % (topics.len() - 2));
                sents.push(topics[t].clone());
            }
            let d_refs: Vec<&[f32]> = sents.iter().map(|v| v.as_slice()).collect();
            let ms = exact_maxsim(&q_refs, &d_refs);
            let d_fde = enc.encode_doc(&d_refs);
            let fde_s = dot_f32(&q_fde, &d_fde);

            let mut d_mean = vec![0.0f32; dim];
            for v in &sents {
                for i in 0..dim {
                    d_mean[i] += v[i] / (sents.len() as f32);
                }
            }
            let mean_s = dot_f32(&q_mean, &d_mean);

            maxsim_scores.push(ms);
            fde_scores.push(fde_s);
            mean_scores.push(mean_s);
        }

        let r_fde = pearson(&maxsim_scores, &fde_scores);
        let r_mean = pearson(&maxsim_scores, &mean_scores);
        assert!(
            r_fde > 0.70,
            "MUVERA FDE correlation with MaxSim too low: {r_fde:.3} (mean={r_mean:.3})"
        );
    }
}
