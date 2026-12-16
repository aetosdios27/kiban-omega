//! Modern Hopfield Energy Retrieval (1-Step Attractor Denoising + OOD Abstention).
//!
//! Implements continuous Modern Hopfield Networks (Ramsauer et al., ICLR 2021) for
//! associative memory retrieval in Kiban-Omega:
//!
//! - **Energy & Lyapunov-guaranteed attractor convergence** via the Concave-Convex
//!   Procedure (CCCP): each unit-normalized update strictly decreases (or preserves)
//!   the Hopfield energy `E(q)`.
//! - **Size-invariant normalized energy** (`normalized_hopfield_energy`) adding
//!   `(1 / beta) * ln(M)` so out-of-distribution (OOD) abstention thresholds remain
//!   invariant across varying candidate pool sizes `M`.
//! - **Two-stage attractor reranking** (`hopfield_rerank`): pulls noisy queries into
//!   their nearest semantic attractor basin (`q -> q*`) before final scoring.
//! - **Metastable prototype synthesis** (`synthesize_attractor_prototype`): low-`beta`
//!   Hopfield updates over a memory cluster to synthesize a denoised centroid without
//!   an LLM call.

/// Configuration for Modern Hopfield attractor convergence and OOD abstention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HopfieldConfig {
    /// Inverse temperature controlling attractor sharpness (higher = sharper basins).
    pub beta: f32,
    /// Number of Hopfield attractor update steps (typically 1..=3).
    pub steps: usize,
    /// Upper bound on size-invariant normalized Hopfield energy; queries whose
    /// converged normalized energy exceeds this threshold trigger abstention.
    pub abstain_energy_threshold: f32,
    /// Minimum similarity margin (`max_sim - mean_sim`) required when the pool is
    /// not a single tight high-similarity cluster; guards against flat/diffuse pools.
    pub min_margin_threshold: f32,
}

impl Default for HopfieldConfig {
    fn default() -> Self {
        Self {
            beta: 12.0,
            steps: 1,
            abstain_energy_threshold: 0.35,
            min_margin_threshold: 0.05,
        }
    }
}

/// Result of running Modern Hopfield attractor convergence on a query.
#[derive(Debug, Clone, PartialEq)]
pub struct AttractorResult {
    /// Unit-normalized attractor-pulled query `q*`.
    pub refined_query: Vec<f32>,
    /// Raw Hopfield energy `E(q_0)` at the initial unit-normalized query.
    pub initial_energy: f32,
    /// Raw Hopfield energy `E(q*)` after convergence.
    pub final_energy: f32,
    /// Energy drop `initial_energy - final_energy` (guaranteed `>= -1e-5` by CCCP).
    pub energy_drop: f32,
    /// Size-invariant normalized Hopfield energy `E(q_0) + (1/beta) * ln(M)` at the
    /// initial query (used for OOD abstention before attractor capture).
    pub normalized_initial_energy: f32,
    /// Size-invariant normalized Hopfield energy `E(q*) + (1/beta) * ln(M)` after convergence.
    pub normalized_final_energy: f32,
    /// Shannon entropy `-sum_i w_i ln(w_i)` of the final attention distribution,
    /// measuring basin sharpness (low = sharp attractor, high = metastable/diffuse).
    pub attention_entropy: f32,
    /// True when no confident attractor basin was found (OOD / "I don't know").
    pub abstain: bool,
    /// Smooth confidence score in `[0.0, 1.0]` derived from attractor basin depth.
    pub confidence: f32,
}

/// A single reranked candidate hit from [`hopfield_rerank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HopfieldHit {
    /// Candidate identifier.
    pub id: u64,
    /// Cosine similarity between the attractor-refined query `q*` and the candidate.
    pub score: f32,
    /// Original cosine similarity between the raw query `q` and the candidate.
    pub raw_score: f32,
    /// Final Hopfield attention weight assigned to this candidate at `q*`.
    pub attention_weight: f32,
}

/// Outcome of two-stage Hopfield retrieval/reranking.
#[derive(Debug, Clone, PartialEq)]
pub struct HopfieldSearchOutcome {
    /// Candidates sorted by descending attractor-refined `score`.
    pub hits: Vec<HopfieldHit>,
    /// Diagnostics and abstention decision from attractor convergence.
    pub attractor: AttractorResult,
}

#[inline]
fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

#[inline]
fn norm_sq_f64(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum()
}

#[inline]
fn unit_normalize(v: &[f32]) -> (Vec<f32>, bool) {
    let n2 = norm_sq_f64(v);
    if n2 <= 1e-24 || !n2.is_finite() {
        return (vec![0.0; v.len()], false);
    }
    let inv = 1.0 / n2.sqrt();
    let out = v.iter().map(|&x| (x as f64 * inv) as f32).collect();
    (out, true)
}

#[inline]
fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let na = norm_sq_f64(a);
    let nb = norm_sq_f64(b);
    if na <= 1e-24 || nb <= 1e-24 || !na.is_finite() || !nb.is_finite() {
        return 0.0;
    }
    (dot_f64(a, b) / (na * nb).sqrt()) as f32
}

/// Numerically stable `logsumexp` over `beta * <query, x_i>` in `f64`.
fn scaled_logsumexp(query: &[f32], patterns: &[&[f32]], beta: f64) -> f64 {
    let mut max_s = f64::NEG_INFINITY;
    let mut scaled = Vec::with_capacity(patterns.len());
    for &p in patterns {
        let s = beta * dot_f64(query, p);
        if s > max_s {
            max_s = s;
        }
        scaled.push(s);
    }
    let sum_exp: f64 = scaled.iter().map(|&s| (s - max_s).exp()).sum();
    max_s + sum_exp.ln()
}

/// Numerically stable `softmax(beta * X^T q)` returning weights that sum to 1.
fn attention_weights(query: &[f32], patterns: &[&[f32]], beta: f32) -> Vec<f32> {
    let m = patterns.len();
    if m == 0 {
        return Vec::new();
    }
    if beta <= 0.0 || !beta.is_finite() {
        let w = 1.0 / (m as f32);
        return vec![w; m];
    }
    let beta64 = beta as f64;
    let mut max_s = f64::NEG_INFINITY;
    let mut scaled = Vec::with_capacity(m);
    for &p in patterns {
        let s = beta64 * dot_f64(query, p);
        if s > max_s {
            max_s = s;
        }
        scaled.push(s);
    }
    let mut exps = Vec::with_capacity(m);
    let mut sum = 0.0_f64;
    for s in scaled {
        let e = (s - max_s).exp();
        sum += e;
        exps.push(e);
    }
    if sum <= 0.0 || !sum.is_finite() {
        let w = 1.0 / (m as f32);
        return vec![w; m];
    }
    let inv_sum = 1.0 / sum;
    exps.into_iter().map(|e| (e * inv_sum) as f32).collect()
}

/// Shannon entropy `-sum_i w_i ln(w_i)` of an attention weight vector.
fn shannon_entropy(weights: &[f32]) -> f32 {
    let mut h = 0.0_f64;
    for &w in weights {
        if w > 0.0 && w.is_finite() {
            let wf = w as f64;
            h -= wf * wf.ln();
        }
    }
    (h.max(0.0)) as f32
}

/// Computes the Modern Continuous Hopfield energy (Ramsauer et al., ICLR 2021):
///
/// `E(q) = -(1 / beta) * logsumexp_i(beta * <q, x_i>) + 0.5 * ||q||^2`
///
/// Returns `0.5 * ||q||^2` if `patterns` is empty or `beta <= 0` / non-finite.
pub fn hopfield_energy(query: &[f32], patterns: &[&[f32]], beta: f32) -> f32 {
    let quad = 0.5 * norm_sq_f64(query);
    if patterns.is_empty() || beta <= 0.0 || !beta.is_finite() {
        return quad as f32;
    }
    let beta64 = beta as f64;
    let lse = scaled_logsumexp(query, patterns, beta64);
    (-(lse / beta64) + quad) as f32
}

/// Computes the corpus/pool-size-invariant normalized Modern Hopfield energy:
///
/// `E_norm(q) = E(q) + (1 / beta) * ln(M) = -(1 / beta) * logmeanexp_i(beta * <q, x_i>) + 0.5 * ||q||^2`
///
/// Adding `(1 / beta) * ln(M)` cancels the logarithmic drift of `logsumexp` as the
/// number of candidate patterns `M` varies, so an OOD abstention threshold calibrated
/// at one candidate pool size remains valid across different `M`.
pub fn normalized_hopfield_energy(query: &[f32], patterns: &[&[f32]], beta: f32) -> f32 {
    let quad = 0.5 * norm_sq_f64(query);
    if patterns.is_empty() || beta <= 0.0 || !beta.is_finite() {
        return quad as f32;
    }
    let beta64 = beta as f64;
    let lse = scaled_logsumexp(query, patterns, beta64);
    let ln_m = (patterns.len() as f64).ln();
    (-((lse - ln_m) / beta64) + quad) as f32
}

/// Performs one Modern Hopfield update step:
///
/// `w = softmax(beta * X^T q)`
/// `q_new = X w`
/// `q* = q_new / ||q_new||_2`
///
/// Returns `(q_star_unit_normalized, attention_weights)`.
///
/// If `patterns` is empty, returns `(unit_normalized_query, vec![])`.
/// If `q_new` cancels to zero (e.g. exact antipodal patterns), preserves the
/// unit-normalized input query rather than producing NaNs.
pub fn hopfield_update(query: &[f32], patterns: &[&[f32]], beta: f32) -> (Vec<f32>, Vec<f32>) {
    let dim = query.len();
    let (q_unit, q_nonzero) = unit_normalize(query);
    if patterns.is_empty() {
        return (q_unit, Vec::new());
    }
    let weights = attention_weights(query, patterns, beta);
    if dim == 0 {
        return (Vec::new(), weights);
    }

    let mut acc = vec![0.0_f64; dim];
    for (&w, &p) in weights.iter().zip(patterns.iter()) {
        let wf = w as f64;
        for (a, &px) in acc.iter_mut().zip(p.iter()) {
            *a += wf * (px as f64);
        }
    }

    let n2: f64 = acc.iter().map(|&x| x * x).sum();
    if n2 <= 1e-24 || !n2.is_finite() {
        let fallback = if q_nonzero { q_unit } else { vec![0.0; dim] };
        return (fallback, weights);
    }
    let inv = 1.0 / n2.sqrt();
    let q_star = acc.into_iter().map(|x| (x * inv) as f32).collect();
    (q_star, weights)
}

/// Runs `config.steps` Modern Hopfield attractor updates on `query` over `patterns`,
/// tracking Lyapunov energy decrease, basin entropy, and OOD abstention.
///
/// By the convexity of `phi(u) = (1/beta) * lse(beta * X^T u)`, every unit-normalized
/// update satisfies `phi(q_{t+1}) >= phi(q_t)` and thus `E(q_{t+1}) <= E(q_t)`.
pub fn hopfield_converge(
    query: &[f32],
    patterns: &[&[f32]],
    config: &HopfieldConfig,
) -> AttractorResult {
    let (mut q, q_nonzero) = unit_normalize(query);

    // Degenerate / empty / invalid-beta / zero-query fast path: never panic or emit NaN.
    if patterns.is_empty()
        || !q_nonzero
        || config.beta <= 0.0
        || !config.beta.is_finite()
    {
        let e = hopfield_energy(&q, patterns, config.beta);
        let e_norm = normalized_hopfield_energy(&q, patterns, config.beta);
        let entropy = if patterns.is_empty() {
            0.0
        } else {
            (patterns.len() as f32).ln()
        };
        return AttractorResult {
            refined_query: q,
            initial_energy: e,
            final_energy: e,
            energy_drop: 0.0,
            normalized_initial_energy: e_norm,
            normalized_final_energy: e_norm,
            attention_entropy: entropy,
            abstain: true,
            confidence: 0.0,
        };
    }

    let initial_energy = hopfield_energy(&q, patterns, config.beta);
    let normalized_initial_energy = normalized_hopfield_energy(&q, patterns, config.beta);

    // Compute similarity margin (max_sim - mean_sim) at the initial query before
    // attractor capture, to detect flat/diffuse pools where no pattern stands out.
    let mut max_sim = f32::NEG_INFINITY;
    let mut sum_sim = 0.0_f64;
    for &p in patterns {
        let s = cosine_sim(&q, p);
        if s > max_sim {
            max_sim = s;
        }
        sum_sim += s as f64;
    }
    let mean_sim = (sum_sim / (patterns.len() as f64)) as f32;
    let sim_margin = max_sim - mean_sim;

    for _ in 0..config.steps {
        let (next_q, _) = hopfield_update(&q, patterns, config.beta);
        q = next_q;
    }

    let final_energy = hopfield_energy(&q, patterns, config.beta);
    let normalized_final_energy = normalized_hopfield_energy(&q, patterns, config.beta);
    let energy_drop = initial_energy - final_energy;

    let final_weights = attention_weights(&q, patterns, config.beta);
    let entropy = shannon_entropy(&final_weights);

    // OOD abstention is evaluated on the initial query's normalized energy (before
    // attractor update can pull an OOD query into a random stored cluster).
    let energy_abstain = normalized_initial_energy > config.abstain_energy_threshold;
    let margin_abstain = patterns.len() > 1
        && config.min_margin_threshold > 0.0
        && sim_margin < config.min_margin_threshold
        && max_sim < 0.8;
    let abstain = energy_abstain || margin_abstain;

    // Smooth logistic confidence centered at `abstain_energy_threshold`.
    let steepness = (config.beta.clamp(4.0, 16.0) * 0.75) as f64;
    let logit =
        steepness * ((config.abstain_energy_threshold - normalized_initial_energy) as f64);
    let mut confidence = (1.0 / (1.0 + (-logit).exp())) as f32;
    if margin_abstain && !energy_abstain {
        let ratio = (sim_margin / config.min_margin_threshold).clamp(0.0, 1.0);
        confidence = (confidence * ratio).min(0.49);
    }
    confidence = confidence.clamp(0.0, 1.0);

    AttractorResult {
        refined_query: q,
        initial_energy,
        final_energy,
        energy_drop,
        normalized_initial_energy,
        normalized_final_energy,
        attention_entropy: entropy,
        abstain,
        confidence,
    }
}

/// Two-stage attractor retrieval helper:
///
/// 1. Runs [`hopfield_converge`] to pull a potentially noisy `query` into its nearest
///    attractor basin `q*` over the candidate pool.
/// 2. Re-scores every candidate against `q*` (cosine similarity) and returns the
///    reranked hits along with attractor convergence & abstention diagnostics.
pub fn hopfield_rerank(
    query: &[f32],
    candidates: &[(u64, &[f32])],
    config: &HopfieldConfig,
) -> HopfieldSearchOutcome {
    let patterns: Vec<&[f32]> = candidates.iter().map(|&(_, v)| v).collect();
    let attractor = hopfield_converge(query, &patterns, config);
    let weights = attention_weights(&attractor.refined_query, &patterns, config.beta);

    let mut hits: Vec<HopfieldHit> = candidates
        .iter()
        .zip(weights.iter())
        .map(|(&(id, vec), &w)| HopfieldHit {
            id,
            score: cosine_sim(&attractor.refined_query, vec),
            raw_score: cosine_sim(query, vec),
            attention_weight: w,
        })
        .collect();

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.id.cmp(&b.id))
    });

    HopfieldSearchOutcome { hits, attractor }
}

/// Synthesizes a denoised semantic prototype (metastable attractor) from a cluster of
/// memory embeddings without an LLM call.
///
/// Initializes at the unit-normalized cluster mean and performs `steps` low-`beta`
/// (typically `beta` in `2.0..=4.0`) Modern Hopfield updates. Outliers in the cluster
/// receive exponentially lower attention weight than the coherent core, yielding a
/// cleaner semantic centroid than a naive arithmetic average.
pub fn synthesize_attractor_prototype(
    cluster: &[&[f32]],
    beta: f32,
    steps: usize,
) -> Vec<f32> {
    if cluster.is_empty() {
        return Vec::new();
    }
    let dim = cluster[0].len();
    if dim == 0 {
        return Vec::new();
    }

    // Start from the unit-normalized mean (beta -> 0 metastable state).
    let mut mean = vec![0.0_f64; dim];
    for &v in cluster {
        for (m, &x) in mean.iter_mut().zip(v.iter()) {
            *m += x as f64;
        }
    }
    let inv_n = 1.0 / (cluster.len() as f64);
    let seed: Vec<f32> = mean.into_iter().map(|x| (x * inv_n) as f32).collect();
    let (mut proto, nonzero) = unit_normalize(&seed);

    if !nonzero || steps == 0 || beta <= 0.0 || !beta.is_finite() {
        return proto;
    }

    for _ in 0..steps {
        let (next_proto, _) = hopfield_update(&proto, cluster, beta);
        proto = next_proto;
    }
    proto
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64* PRNG for reproducible tests (zero external deps).
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
        }

        /// Standard normal via Box-Muller transform.
        fn next_normal(&mut self) -> f32 {
            let u1 = self.next_f32().max(1e-7);
            let u2 = self.next_f32();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }

        fn unit_vec(&mut self, dim: usize) -> Vec<f32> {
            let v: Vec<f32> = (0..dim).map(|_| self.next_normal()).collect();
            unit_normalize(&v).0
        }
    }

    fn add_noise_unit(base: &[f32], sigma: f32, rng: &mut Rng) -> Vec<f32> {
        let noisy: Vec<f32> = base
            .iter()
            .map(|&x| x + sigma * rng.next_normal())
            .collect();
        unit_normalize(&noisy).0
    }

    /// Computes AUROC given positive (higher = more positive) and negative scores.
    fn compute_auroc(pos: &[f32], neg: &[f32]) -> f64 {
        let mut wins = 0.0_f64;
        for &p in pos {
            for &n in neg {
                if p > n {
                    wins += 1.0;
                } else if (p - n).abs() <= f32::EPSILON {
                    wins += 0.5;
                }
            }
        }
        wins / ((pos.len() * neg.len()) as f64)
    }

    #[test]
    fn lyapunov_monotonicity_across_random_queries_and_patterns() {
        let mut rng = Rng::new(0x57E1_459A_7E01);
        let dim = 64;
        let patterns_owned: Vec<Vec<f32>> = (0..128).map(|_| rng.unit_vec(dim)).collect();
        let patterns: Vec<&[f32]> = patterns_owned.iter().map(Vec::as_slice).collect();

        for &beta in &[2.0_f32, 6.0, 12.0, 24.0] {
            for &steps in &[1_usize, 2, 3] {
                let cfg = HopfieldConfig {
                    beta,
                    steps,
                    ..HopfieldConfig::default()
                };
                for _ in 0..40 {
                    let q = rng.unit_vec(dim);
                    let res = hopfield_converge(&q, &patterns, &cfg);
                    assert!(
                        res.final_energy <= res.initial_energy + 1e-5,
                        "Lyapunov violation for beta={beta}, steps={steps}: initial={}, final={}",
                        res.initial_energy,
                        res.final_energy
                    );
                    assert!(
                        res.energy_drop >= -1e-5,
                        "negative energy_drop={}",
                        res.energy_drop
                    );
                    assert!(res.attention_entropy >= 0.0 && res.attention_entropy.is_finite());
                    assert!((0.0..=1.0).contains(&res.confidence));
                }
            }
        }
    }

    #[test]
    fn normalized_energy_is_size_invariant_across_m16_vs_m256() {
        let mut rng = Rng::new(0xC0DE_BEEF_1234);
        let dim = 128;
        let beta = 12.0_f32;
        let trials = 60;

        let mut raw_16_sum = 0.0_f64;
        let mut raw_256_sum = 0.0_f64;
        let mut norm_16_sum = 0.0_f64;
        let mut norm_256_sum = 0.0_f64;

        for _ in 0..trials {
            let p256_owned: Vec<Vec<f32>> = (0..256).map(|_| rng.unit_vec(dim)).collect();
            let p256: Vec<&[f32]> = p256_owned.iter().map(Vec::as_slice).collect();
            let p16 = &p256[..16];
            let q = rng.unit_vec(dim);

            raw_16_sum += hopfield_energy(&q, p16, beta) as f64;
            raw_256_sum += hopfield_energy(&q, &p256, beta) as f64;
            norm_16_sum += normalized_hopfield_energy(&q, p16, beta) as f64;
            norm_256_sum += normalized_hopfield_energy(&q, &p256, beta) as f64;
        }

        let raw_16 = raw_16_sum / (trials as f64);
        let raw_256 = raw_256_sum / (trials as f64);
        let norm_16 = norm_16_sum / (trials as f64);
        let norm_256 = norm_256_sum / (trials as f64);

        // Raw energy drifts by roughly (1/beta) * ln(256/16) = ln(16)/12 ≈ 0.231.
        assert!(
            (raw_16 - raw_256).abs() > 0.15,
            "expected raw energy drift across M=16 vs M=256: raw_16={raw_16:.4}, raw_256={raw_256:.4}"
        );
        // Normalized energy cancels the ln(M)/beta drift and stays closely aligned.
        assert!(
            (norm_16 - norm_256).abs() < 0.05,
            "normalized energy drifted too far: norm_16={norm_16:.4}, norm_256={norm_256:.4}"
        );
    }

    #[test]
    fn noisy_query_denoising_beats_raw_cosine_p_at_5() {
        let mut rng = Rng::new(0xA11A_C702_5020);
        let dim = 64;
        let num_topics = 50;
        let mems_per_topic = 20;

        // Build 50 topics x 20 memories = 1,000 memories.
        let centroids: Vec<Vec<f32>> = (0..num_topics).map(|_| rng.unit_vec(dim)).collect();
        let mut corpus_vecs: Vec<Vec<f32>> = Vec::with_capacity(num_topics * mems_per_topic);
        let mut corpus_topic: Vec<usize> = Vec::with_capacity(num_topics * mems_per_topic);

        for (t, centroid) in centroids.iter().enumerate() {
            for _ in 0..mems_per_topic {
                corpus_vecs.push(add_noise_unit(centroid, 0.14, &mut rng));
                corpus_topic.push(t);
            }
        }

        let candidates: Vec<(u64, &[f32])> = corpus_vecs
            .iter()
            .enumerate()
            .map(|(idx, v)| (idx as u64, v.as_slice()))
            .collect();

        let cfg = HopfieldConfig {
            beta: 12.0,
            steps: 1,
            ..HopfieldConfig::default()
        };

        let queries_per_topic = 4;
        let total_queries = num_topics * queries_per_topic;
        let mut raw_p5_sum = 0.0_f64;
        let mut hop_p5_sum = 0.0_f64;

        for (t, centroid) in centroids.iter().enumerate() {
            for _ in 0..queries_per_topic {
                // Heavily noisy query so raw cosine misses some true-topic memories.
                let q = add_noise_unit(centroid, 0.25, &mut rng);

                // Raw cosine top-5
                let mut raw_scored: Vec<(usize, f32)> = corpus_vecs
                    .iter()
                    .enumerate()
                    .map(|(idx, v)| (idx, cosine_sim(&q, v)))
                    .collect();
                raw_scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let raw_hits_5 = raw_scored[..5]
                    .iter()
                    .filter(|&&(idx, _)| corpus_topic[idx] == t)
                    .count();
                raw_p5_sum += (raw_hits_5 as f64) / 5.0;

                // 1-step Hopfield rerank top-5
                let outcome = hopfield_rerank(&q, &candidates, &cfg);
                let hop_hits_5 = outcome.hits[..5]
                    .iter()
                    .filter(|h| corpus_topic[h.id as usize] == t)
                    .count();
                hop_p5_sum += (hop_hits_5 as f64) / 5.0;
            }
        }

        let raw_p5 = raw_p5_sum / (total_queries as f64);
        let hop_p5 = hop_p5_sum / (total_queries as f64);
        let gain_pp = (hop_p5 - raw_p5) * 100.0;

        assert!(
            gain_pp >= 5.0,
            "expected >= +5.0pp P@5 gain from 1-step Hopfield pull, got raw={:.2}%, hopfield={:.2}% ({:+.2}pp)",
            raw_p5 * 100.0,
            hop_p5 * 100.0,
            gain_pp
        );
    }

    #[test]
    fn ood_abstention_separates_id_from_ood_with_high_auroc() {
        let mut rng = Rng::new(0x00D0_AB57_A140);
        let dim = 128;
        let num_topics = 30;
        let mems_per_topic = 15;

        let centroids: Vec<Vec<f32>> = (0..num_topics).map(|_| rng.unit_vec(dim)).collect();
        let mut corpus_vecs: Vec<Vec<f32>> = Vec::with_capacity(num_topics * mems_per_topic);
        for centroid in &centroids {
            for _ in 0..mems_per_topic {
                corpus_vecs.push(add_noise_unit(centroid, 0.08, &mut rng));
            }
        }
        let patterns: Vec<&[f32]> = corpus_vecs.iter().map(Vec::as_slice).collect();
        let cfg = HopfieldConfig::default();

        let mut id_scores = Vec::with_capacity(60);
        let mut ood_scores = Vec::with_capacity(60);
        let mut id_abstain_count = 0usize;
        let mut ood_abstain_count = 0usize;

        for i in 0..60 {
            let centroid = &centroids[i % num_topics];
            let q_id = add_noise_unit(centroid, 0.10, &mut rng);
            let res_id = hopfield_converge(&q_id, &patterns, &cfg);
            // Negative normalized initial energy: higher = more in-distribution.
            id_scores.push(-res_id.normalized_initial_energy);
            if res_id.abstain {
                id_abstain_count += 1;
            }

            let q_ood = rng.unit_vec(dim);
            let res_ood = hopfield_converge(&q_ood, &patterns, &cfg);
            ood_scores.push(-res_ood.normalized_initial_energy);
            if res_ood.abstain {
                ood_abstain_count += 1;
            }
        }

        let auroc = compute_auroc(&id_scores, &ood_scores);
        assert!(
            auroc >= 0.85,
            "expected OOD AUROC >= 0.85, got {auroc:.4}"
        );
        assert!(
            ood_abstain_count > id_abstain_count,
            "expected more abstentions on OOD ({ood_abstain_count}) than ID ({id_abstain_count})"
        );
    }

    #[test]
    fn metastable_prototype_synthesis_rejects_outliers() {
        let mut rng = Rng::new(0x9207_077E_BEEF);
        let dim = 64;
        let true_centroid = rng.unit_vec(dim);
        let outlier_dir = rng.unit_vec(dim);

        let mut cluster_owned: Vec<Vec<f32>> = (0..12)
            .map(|_| add_noise_unit(&true_centroid, 0.08, &mut rng))
            .collect();
        // Inject 3 adversarial outliers pulling away from the cluster.
        for _ in 0..3 {
            cluster_owned.push(add_noise_unit(&outlier_dir, 0.05, &mut rng));
        }
        let cluster: Vec<&[f32]> = cluster_owned.iter().map(Vec::as_slice).collect();

        // Naive arithmetic mean
        let mut mean = vec![0.0_f32; dim];
        for &v in &cluster {
            for (m, &x) in mean.iter_mut().zip(v.iter()) {
                *m += x;
            }
        }
        let naive_proto = unit_normalize(&mean).0;

        let hop_proto = synthesize_attractor_prototype(&cluster, 3.5, 3);
        let naive_sim = cosine_sim(&naive_proto, &true_centroid);
        let hop_sim = cosine_sim(&hop_proto, &true_centroid);

        assert!(
            hop_sim > naive_sim,
            "expected Hopfield prototype ({hop_sim:.4}) to beat naive mean ({naive_sim:.4})"
        );
    }

    #[test]
    fn edge_cases_no_nan_or_panic() {
        let q = vec![1.0_f32, 0.0, 0.0, 0.0];
        let zero_q = vec![0.0_f32; 4];
        let p1 = vec![1.0_f32, 0.0, 0.0, 0.0];
        let p2 = vec![-1.0_f32, 0.0, 0.0, 0.0];
        let patterns = vec![p1.as_slice(), p2.as_slice()];
        let cfg = HopfieldConfig::default();

        // 1. Empty patterns
        let empty: Vec<&[f32]> = Vec::new();
        assert!(hopfield_energy(&q, &empty, 12.0).is_finite());
        assert!(normalized_hopfield_energy(&q, &empty, 12.0).is_finite());
        let (u_empty, w_empty) = hopfield_update(&q, &empty, 12.0);
        assert_eq!(u_empty.len(), 4);
        assert!(w_empty.is_empty());
        let r_empty = hopfield_converge(&q, &empty, &cfg);
        assert!(r_empty.abstain);
        assert_eq!(r_empty.confidence, 0.0);
        assert!(r_empty.final_energy.is_finite());

        // 2. beta <= 0, NaN, INFINITY
        for &bad_beta in &[0.0_f32, -5.0, f32::NAN, f32::INFINITY] {
            let e = hopfield_energy(&q, &patterns, bad_beta);
            let en = normalized_hopfield_energy(&q, &patterns, bad_beta);
            assert!(e.is_finite(), "non-finite energy for beta={bad_beta}");
            assert!(en.is_finite(), "non-finite norm energy for beta={bad_beta}");
            let (u, w) = hopfield_update(&q, &patterns, bad_beta);
            assert!(u.iter().all(|x| x.is_finite()));
            assert!(w.iter().all(|x| x.is_finite()));
            let bad_cfg = HopfieldConfig {
                beta: bad_beta,
                ..cfg
            };
            let res = hopfield_converge(&q, &patterns, &bad_cfg);
            assert!(res.abstain);
            assert!(res.final_energy.is_finite());
            assert!(res.energy_drop.is_finite());
        }

        // 3. Zero query vector
        let r_zero = hopfield_converge(&zero_q, &patterns, &cfg);
        assert!(r_zero.abstain);
        assert_eq!(r_zero.confidence, 0.0);
        assert!(r_zero.refined_query.iter().all(|x| x.is_finite()));
        assert!(r_zero.final_energy.is_finite());

        // 4. Exact antipodal cancellation with orthogonal query
        let ortho_q = vec![0.0_f32, 1.0, 0.0, 0.0];
        let (u_anti, w_anti) = hopfield_update(&ortho_q, &patterns, 12.0);
        assert!(u_anti.iter().all(|x| x.is_finite()));
        assert!((w_anti[0] - 0.5).abs() < 1e-5);
        assert!((w_anti[1] - 0.5).abs() < 1e-5);

        // 5. Empty cluster prototype synthesis
        assert!(synthesize_attractor_prototype(&[], 3.0, 2).is_empty());

        // 6. Empty candidates rerank
        let outcome = hopfield_rerank(&q, &[], &cfg);
        assert!(outcome.hits.is_empty());
        assert!(outcome.attractor.abstain);
    }
}
