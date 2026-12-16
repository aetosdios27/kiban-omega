//! Gated Kernel Online Feedback Memory (Commutative Set-Union ShadowClone Adaptation).
//!
//! Layer 4 online query adaptation without echo chambers or index rebuilds:
//! - Writes are pure idempotent set-union inserts into a `BTreeMap<u64, FeedbackReceipt>` keyed
//!   by `receipt_id` — no eviction or clamping happens during writes, so `ShadowClone` branches
//!   merge with exact CRDT semilattice laws (commutative, associative, idempotent).
//! - Reads deterministically select up to `max_receipts` most recent receipts ordered by
//!   `(lsn DESC, receipt_id DESC)` and evaluate a Gaussian-like cosine-gated, LSN-decayed
//!   kernel warp:
//!   `b_on(q) = clip(eta * sum_t gamma^(now_lsn - lsn_t) * exp(beta * (dot(q_hat, q_t_hat) - 1)) * delta_t, norm_cap)`
//!   `warp_query(q) = normalize(q_hat + b_0 + b_on(q))`
//! - Pure Rust `std`, zero external dependencies, deterministic little-endian WAL codec.

use std::collections::BTreeMap;
use std::fmt;

/// Minimum L2 norm threshold below which a vector is treated as zero.
const NORM_EPS: f64 = 1e-12;

/// Binary WAL codec magic header for [`FeedbackReceipt`].
const RECEIPT_MAGIC: [u8; 4] = *b"KFRB";

/// Current binary WAL codec version for [`FeedbackReceipt`].
const RECEIPT_VERSION: u8 = 1;

/// Fixed header size in bytes:
/// `4 (magic) + 1 (version) + 8 (receipt_id) + 8 (lsn) + 4 (query_len) + 4 (delta_len)`.
const RECEIPT_HEADER_LEN: usize = 29;

/// Configuration for [`KernelFeedbackMemory`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KernelFeedbackConfig {
    /// Learning-rate scaling factor applied to the accumulated kernel bias (`eta`).
    pub eta: f32,
    /// Inverse-temperature sharpness of the cosine similarity gate (`beta`).
    /// Higher values localize feedback more tightly around each receipt's query direction.
    pub beta: f32,
    /// Hard L2 norm ceiling on the online bias vector `b_on(q)` (`norm_cap`).
    pub norm_cap: f32,
    /// Per-LSN exponential decay factor (`gamma in [0, 1]`).
    pub lsn_decay: f32,
    /// Maximum number of most-recent receipts evaluated at read time.
    pub max_receipts: usize,
}

impl Default for KernelFeedbackConfig {
    fn default() -> Self {
        Self {
            eta: 0.3,
            beta: 10.0,
            norm_cap: 0.5,
            lsn_decay: 0.995,
            max_receipts: 128,
        }
    }
}

/// Errors returned when decoding a [`FeedbackReceipt`] from WAL bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReceiptCodecError {
    /// Input buffer is shorter than required by the header or vector lengths.
    Truncated,
    /// Leading magic bytes did not match [`RECEIPT_MAGIC`].
    InvalidMagic,
    /// Format version byte is not supported by this decoder.
    UnsupportedVersion(u8),
    /// Extra unread bytes remained after decoding the receipt payload.
    TrailingBytes(usize),
}

impl fmt::Display for ReceiptCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "feedback receipt buffer truncated"),
            Self::InvalidMagic => write!(f, "invalid feedback receipt magic bytes"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported feedback receipt version: {v}"),
            Self::TrailingBytes(n) => write!(f, "feedback receipt has {n} trailing bytes"),
        }
    }
}

impl std::error::Error for ReceiptCodecError {}

/// Immutable feedback receipt recording a single retrieval slate outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct FeedbackReceipt {
    /// Globally unique receipt identifier used for idempotent deduplication and set-union merges.
    pub receipt_id: u64,
    /// Logical sequence number at which the feedback was observed.
    pub lsn: u64,
    /// Query embedding associated with the retrieval slate.
    pub query: Vec<f32>,
    /// Contrastive update direction `mean(cited) - mean(ignored)`.
    pub delta: Vec<f32>,
}

impl FeedbackReceipt {
    /// Constructs a [`FeedbackReceipt`] from a query and its cited vs. ignored result embeddings.
    ///
    /// Computes `delta = mean(cited) - mean(ignored)` using `f64` accumulation for numerical
    /// accuracy. Returns `None` if `query`, `cited`, or `ignored` is empty, or if any vector's
    /// dimension does not match `query.len()`.
    pub fn from_slate(
        receipt_id: u64,
        lsn: u64,
        query: &[f32],
        cited: &[&[f32]],
        ignored: &[&[f32]],
    ) -> Option<Self> {
        let dim = query.len();
        if dim == 0 || cited.is_empty() || ignored.is_empty() {
            return None;
        }
        if cited.iter().any(|v| v.len() != dim) || ignored.iter().any(|v| v.len() != dim) {
            return None;
        }

        let inv_cited = 1.0_f64 / (cited.len() as f64);
        let inv_ignored = 1.0_f64 / (ignored.len() as f64);
        let mut delta = vec![0.0_f32; dim];

        for i in 0..dim {
            let mut sum_cited = 0.0_f64;
            for v in cited {
                sum_cited += v[i] as f64;
            }
            let mut sum_ignored = 0.0_f64;
            for v in ignored {
                sum_ignored += v[i] as f64;
            }
            let diff = sum_cited * inv_cited - sum_ignored * inv_ignored;
            delta[i] = if diff.is_finite() { diff as f32 } else { 0.0 };
        }

        Some(Self {
            receipt_id,
            lsn,
            query: query.to_vec(),
            delta,
        })
    }

    /// Serializes this receipt into a compact, deterministic little-endian byte vector
    /// suitable for WAL persistence.
    pub fn to_bytes(&self) -> Vec<u8> {
        let q_len = self.query.len();
        let d_len = self.delta.len();
        let total_len = RECEIPT_HEADER_LEN + (q_len + d_len) * 4;
        let mut buf = Vec::with_capacity(total_len);

        buf.extend_from_slice(&RECEIPT_MAGIC);
        buf.push(RECEIPT_VERSION);
        buf.extend_from_slice(&self.receipt_id.to_le_bytes());
        buf.extend_from_slice(&self.lsn.to_le_bytes());
        buf.extend_from_slice(&(q_len as u32).to_le_bytes());
        buf.extend_from_slice(&(d_len as u32).to_le_bytes());

        for &x in &self.query {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for &x in &self.delta {
            buf.extend_from_slice(&x.to_le_bytes());
        }

        buf
    }

    /// Deserializes a [`FeedbackReceipt`] from bytes produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ReceiptCodecError> {
        if bytes.len() < RECEIPT_HEADER_LEN {
            return Err(ReceiptCodecError::Truncated);
        }
        if bytes[0..4] != RECEIPT_MAGIC {
            return Err(ReceiptCodecError::InvalidMagic);
        }
        let version = bytes[4];
        if version != RECEIPT_VERSION {
            return Err(ReceiptCodecError::UnsupportedVersion(version));
        }

        let receipt_id = u64::from_le_bytes(bytes[5..13].try_into().unwrap());
        let lsn = u64::from_le_bytes(bytes[13..21].try_into().unwrap());
        let q_len = u32::from_le_bytes(bytes[21..25].try_into().unwrap()) as usize;
        let d_len = u32::from_le_bytes(bytes[25..29].try_into().unwrap()) as usize;

        let payload_bytes = q_len
            .checked_add(d_len)
            .and_then(|n| n.checked_mul(4))
            .ok_or(ReceiptCodecError::Truncated)?;
        let expected_len = RECEIPT_HEADER_LEN
            .checked_add(payload_bytes)
            .ok_or(ReceiptCodecError::Truncated)?;

        if bytes.len() < expected_len {
            return Err(ReceiptCodecError::Truncated);
        }
        if bytes.len() > expected_len {
            return Err(ReceiptCodecError::TrailingBytes(bytes.len() - expected_len));
        }

        let mut offset = RECEIPT_HEADER_LEN;
        let mut query = Vec::with_capacity(q_len);
        for _ in 0..q_len {
            let val = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            query.push(val);
            offset += 4;
        }

        let mut delta = Vec::with_capacity(d_len);
        for _ in 0..d_len {
            let val = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            delta.push(val);
            offset += 4;
        }

        Ok(Self {
            receipt_id,
            lsn,
            query,
            delta,
        })
    }
}

/// Commutative, associative, idempotent set-union online feedback memory.
///
/// Stores receipts in a `BTreeMap<u64, FeedbackReceipt>` without write-time eviction or
/// mutation, enabling lock-free parallel `ShadowClone` branches to merge cleanly via set union.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelFeedbackMemory {
    config: KernelFeedbackConfig,
    receipts: BTreeMap<u64, FeedbackReceipt>,
    static_offset: Option<Vec<f32>>,
}

impl Default for KernelFeedbackMemory {
    fn default() -> Self {
        Self::new(KernelFeedbackConfig::default())
    }
}

impl KernelFeedbackMemory {
    /// Creates an empty [`KernelFeedbackMemory`] with the given configuration.
    pub fn new(config: KernelFeedbackConfig) -> Self {
        Self {
            config,
            receipts: BTreeMap::new(),
            static_offset: None,
        }
    }

    /// Creates an empty [`KernelFeedbackMemory`] with an optional static offset `b_0`
    /// keyed to the active embedding model.
    pub fn with_static_offset(
        config: KernelFeedbackConfig,
        static_offset: Option<Vec<f32>>,
    ) -> Self {
        Self {
            config,
            receipts: BTreeMap::new(),
            static_offset,
        }
    }

    /// Returns the active configuration.
    #[inline]
    pub fn config(&self) -> &KernelFeedbackConfig {
        &self.config
    }

    /// Returns the number of unique receipts stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.receipts.len()
    }

    /// Returns `true` if no receipts have been recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.receipts.is_empty()
    }

    /// Returns a read-only view of the stored receipts keyed by `receipt_id`.
    #[inline]
    pub fn receipts(&self) -> &BTreeMap<u64, FeedbackReceipt> {
        &self.receipts
    }

    /// Returns the optional static offset `b_0`.
    #[inline]
    pub fn static_offset(&self) -> Option<&[f32]> {
        self.static_offset.as_deref()
    }

    /// Sets or clears the optional static offset `b_0`.
    #[inline]
    pub fn set_static_offset(&mut self, static_offset: Option<Vec<f32>>) {
        self.static_offset = static_offset;
    }

    /// Records a feedback receipt idempotently by `receipt_id`.
    ///
    /// Performs no clamping or eviction during writes so that arrival order never affects state.
    pub fn record(&mut self, receipt: FeedbackReceipt) {
        self.receipts.entry(receipt.receipt_id).or_insert(receipt);
    }

    /// Merges `other` into `self` via pure set union over `receipt_id`.
    ///
    /// This operation is commutative, associative, and idempotent across any number of
    /// parallel `ShadowClone` branches (assuming a shared model-keyed `static_offset`).
    pub fn merge(&mut self, other: &Self) {
        for (&id, receipt) in &other.receipts {
            self.receipts.entry(id).or_insert_with(|| receipt.clone());
        }
        if self.static_offset.is_none() && other.static_offset.is_some() {
            self.static_offset = other.static_offset.clone();
        }
    }

    /// Merges a slice of memories into a new [`KernelFeedbackMemory`] with `config`.
    pub fn merge_many(memories: &[&Self], config: KernelFeedbackConfig) -> Self {
        let mut merged = Self::new(config);
        for mem in memories {
            merged.merge(mem);
        }
        merged
    }

    /// Evaluates the gated, LSN-decayed online bias vector `b_on(q)` at `now_lsn`.
    ///
    /// Deterministically selects up to `config.max_receipts` most recent receipts sorted by
    /// `(lsn DESC, receipt_id DESC)`, computes:
    /// `b_on(q) = eta * sum_t gamma^(now_lsn.saturating_sub(lsn_t)) * exp(beta * (dot(q_hat, q_t_hat) - 1.0)) * delta_t`
    /// and clips its L2 norm to `config.norm_cap`.
    pub fn compute_online_bias(&self, query: &[f32], now_lsn: u64) -> Vec<f32> {
        let dim = query.len();
        if dim == 0 {
            return Vec::new();
        }

        let eta = self.config.eta as f64;
        let norm_cap = self.config.norm_cap as f64;
        if self.receipts.is_empty()
            || self.config.max_receipts == 0
            || !eta.is_finite()
            || eta == 0.0
            || !norm_cap.is_finite()
            || norm_cap <= 0.0
        {
            return vec![0.0_f32; dim];
        }

        let Some(q_hat) = normalize_f64(query) else {
            return vec![0.0_f32; dim];
        };

        let mut selected: Vec<&FeedbackReceipt> = self
            .receipts
            .values()
            .filter(|r| r.query.len() == dim && r.delta.len() == dim)
            .collect();
        if selected.is_empty() {
            return vec![0.0_f32; dim];
        }

        // Strict total order: (lsn DESC, receipt_id DESC) guarantees bit-identical summation
        // regardless of write or merge order.
        selected.sort_unstable_by(|a, b| {
            b.lsn
                .cmp(&a.lsn)
                .then_with(|| b.receipt_id.cmp(&a.receipt_id))
        });
        if selected.len() > self.config.max_receipts {
            selected.truncate(self.config.max_receipts);
        }

        let beta = if self.config.beta.is_finite() && self.config.beta >= 0.0 {
            self.config.beta as f64
        } else {
            0.0
        };
        let gamma = if self.config.lsn_decay.is_finite() {
            self.config.lsn_decay.clamp(0.0, 1.0) as f64
        } else {
            0.0
        };

        let mut acc = vec![0.0_f64; dim];

        for receipt in selected {
            let Some(qt_hat) = normalize_f64(&receipt.query) else {
                continue;
            };
            if !receipt.delta.iter().all(|x| x.is_finite()) {
                continue;
            }

            let cos_sim = dot_f64(&q_hat, &qt_hat).clamp(-1.0, 1.0);
            let gate = (beta * (cos_sim - 1.0)).exp();
            let age = now_lsn.saturating_sub(receipt.lsn);
            let decay = if age == 0 {
                1.0
            } else if gamma == 0.0 {
                0.0
            } else {
                gamma.powf(age as f64)
            };
            let weight = decay * gate;
            if weight == 0.0 || !weight.is_finite() {
                continue;
            }

            for (a, &d) in acc.iter_mut().zip(receipt.delta.iter()) {
                *a += weight * (d as f64);
            }
        }

        for x in &mut acc {
            *x *= eta;
        }

        let norm = l2_norm_f64(&acc);
        if !norm.is_finite() || norm <= NORM_EPS {
            return vec![0.0_f32; dim];
        }
        if norm > norm_cap {
            let scale = norm_cap / norm;
            for x in &mut acc {
                *x *= scale;
            }
        }

        acc.into_iter()
            .map(|x| if x.is_finite() { x as f32 } else { 0.0 })
            .collect()
    }

    /// Computes the warped unit query `normalize(q_hat + b_0 + b_on(q))`.
    ///
    /// Plugs directly into `TurboQuantIndex` FastScan with zero re-indexing.
    /// Returns a clean zero vector (never `NaN`) if the query is zero/non-finite and no
    /// finite static offset produces a non-zero vector.
    pub fn warp_query(&self, query: &[f32], now_lsn: u64) -> Vec<f32> {
        let dim = query.len();
        if dim == 0 {
            return Vec::new();
        }

        let q_hat = normalize_f64(query).unwrap_or_else(|| vec![0.0_f64; dim]);
        let b_on = self.compute_online_bias(query, now_lsn);

        let mut combined = q_hat;
        if let Some(b0) = self.static_offset.as_deref()
            && b0.len() == dim
        {
            for (c, &v) in combined.iter_mut().zip(b0.iter()) {
                if v.is_finite() {
                    *c += v as f64;
                }
            }
        }
        for (c, &v) in combined.iter_mut().zip(b_on.iter()) {
            if v.is_finite() {
                *c += v as f64;
            }
        }

        let norm = l2_norm_f64(&combined);
        if !norm.is_finite() || norm <= NORM_EPS {
            return vec![0.0_f32; dim];
        }
        let inv = 1.0_f64 / norm;
        combined
            .into_iter()
            .map(|x| {
                let y = x * inv;
                if y.is_finite() { y as f32 } else { 0.0 }
            })
            .collect()
    }
}

/// Normalizes `v` in `f64`. Returns `None` if any element is non-finite or `||v||_2 <= NORM_EPS`.
#[inline]
fn normalize_f64(v: &[f32]) -> Option<Vec<f64>> {
    let mut norm_sq = 0.0_f64;
    for &x in v {
        if !x.is_finite() {
            return None;
        }
        let xf = x as f64;
        norm_sq += xf * xf;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= NORM_EPS {
        return None;
    }
    let inv = 1.0_f64 / norm;
    Some(v.iter().map(|&x| (x as f64) * inv).collect())
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[inline]
fn l2_norm_f64(v: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for &x in v {
        acc += x * x;
    }
    acc.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum::<f64>() as f32
    }

    fn l2_norm_f32(v: &[f32]) -> f32 {
        v.iter()
            .map(|&x| {
                let xf = x as f64;
                xf * xf
            })
            .sum::<f64>()
            .sqrt() as f32
    }

    fn to_bits_vec(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Generates all `n!` permutations of `0..n` using Heap's algorithm.
    fn permutations(n: usize) -> Vec<Vec<usize>> {
        let mut a: Vec<usize> = (0..n).collect();
        let mut c = vec![0usize; n];
        let mut out = vec![a.clone()];
        let mut i = 0;
        while i < n {
            if c[i] < i {
                if i % 2 == 0 {
                    a.swap(0, i);
                } else {
                    a.swap(c[i], i);
                }
                out.push(a.clone());
                c[i] += 1;
                i = 0;
            } else {
                c[i] = 0;
                i += 1;
            }
        }
        out
    }

    #[test]
    fn test_semilattice_all_24_permutations_bit_identical() {
        let config = KernelFeedbackConfig {
            eta: 0.3,
            beta: 8.0,
            norm_cap: 0.5,
            lsn_decay: 0.99,
            max_receipts: 128,
        };
        let b0 = vec![0.02, -0.01, 0.015, 0.0, -0.005, 0.01, -0.02, 0.005];

        let mut m0 = KernelFeedbackMemory::with_static_offset(config, Some(b0.clone()));
        m0.record(FeedbackReceipt {
            receipt_id: 101,
            lsn: 10,
            query: vec![1.0, 0.2, -0.1, 0.3, 0.0, 0.1, -0.2, 0.4],
            delta: vec![0.1, 0.5, -0.2, 0.3, 0.1, -0.1, 0.2, 0.0],
        });
        m0.record(FeedbackReceipt {
            receipt_id: 102,
            lsn: 20,
            query: vec![0.3, 0.9, 0.1, -0.2, 0.4, 0.0, 0.1, -0.3],
            delta: vec![-0.2, 0.4, 0.3, 0.1, -0.3, 0.2, 0.0, 0.1],
        });

        let mut m1 = KernelFeedbackMemory::new(config);
        // Intentional overlap on receipt_id 102 plus a tie on lsn=20 with different receipt_id.
        m1.record(FeedbackReceipt {
            receipt_id: 102,
            lsn: 20,
            query: vec![0.3, 0.9, 0.1, -0.2, 0.4, 0.0, 0.1, -0.3],
            delta: vec![-0.2, 0.4, 0.3, 0.1, -0.3, 0.2, 0.0, 0.1],
        });
        m1.record(FeedbackReceipt {
            receipt_id: 205,
            lsn: 20,
            query: vec![0.8, 0.3, 0.2, 0.1, -0.1, 0.2, 0.0, 0.3],
            delta: vec![0.3, -0.1, 0.4, -0.2, 0.2, 0.1, -0.3, 0.2],
        });

        let mut m2 = KernelFeedbackMemory::with_static_offset(config, Some(b0));
        m2.record(FeedbackReceipt {
            receipt_id: 309,
            lsn: 35,
            query: vec![0.9, 0.1, -0.2, 0.2, 0.1, -0.1, 0.3, 0.2],
            delta: vec![0.05, 0.25, 0.15, -0.35, 0.2, 0.1, 0.05, -0.15],
        });

        let mut m3 = KernelFeedbackMemory::new(config);
        m3.record(FeedbackReceipt {
            receipt_id: 412,
            lsn: 15,
            query: vec![0.7, -0.2, 0.3, 0.4, -0.2, 0.1, 0.2, 0.1],
            delta: vec![0.2, 0.1, -0.3, 0.4, 0.05, -0.2, 0.15, 0.3],
        });

        let memories = [&m0, &m1, &m2, &m3];
        let perms = permutations(4);
        assert_eq!(perms.len(), 24);

        let query = vec![0.85, 0.25, -0.05, 0.2, 0.05, 0.05, 0.1, 0.25];
        let now_lsn = 40;

        let baseline = KernelFeedbackMemory::merge_many(&memories, config);
        let expected_bias_bits = to_bits_vec(&baseline.compute_online_bias(&query, now_lsn));
        let expected_warp_bits = to_bits_vec(&baseline.warp_query(&query, now_lsn));

        for perm in perms {
            let ordered = [
                memories[perm[0]],
                memories[perm[1]],
                memories[perm[2]],
                memories[perm[3]],
            ];
            let merged = KernelFeedbackMemory::merge_many(&ordered, config);
            assert_eq!(merged.len(), 5);
            assert_eq!(
                to_bits_vec(&merged.compute_online_bias(&query, now_lsn)),
                expected_bias_bits,
                "online bias drifted for permutation {perm:?}"
            );
            assert_eq!(
                to_bits_vec(&merged.warp_query(&query, now_lsn)),
                expected_warp_bits,
                "warp_query drifted for permutation {perm:?}"
            );
        }

        // Pairwise associativity check: ((m0 ∪ m1) ∪ m2) == (m0 ∪ (m1 ∪ m2))
        let mut left = m0.clone();
        left.merge(&m1);
        left.merge(&m2);

        let mut right_inner = m1.clone();
        right_inner.merge(&m2);
        let mut right = m0.clone();
        right.merge(&right_inner);

        assert_eq!(
            to_bits_vec(&left.warp_query(&query, now_lsn)),
            to_bits_vec(&right.warp_query(&query, now_lsn))
        );
    }

    #[test]
    fn test_idempotence_and_retry_dedup() {
        let config = KernelFeedbackConfig::default();
        let query = vec![0.6, 0.8, 0.0, 0.0];
        let cited = vec![0.2, 0.9, 0.4, 0.0];
        let ignored = vec![0.9, 0.1, -0.3, 0.0];

        let receipt = FeedbackReceipt::from_slate(
            777,
            50,
            &query,
            &[cited.as_slice()],
            &[ignored.as_slice()],
        )
        .expect("valid slate");

        let mut once = KernelFeedbackMemory::new(config);
        once.record(receipt.clone());

        let mut retried = KernelFeedbackMemory::new(config);
        for _ in 0..5 {
            retried.record(receipt.clone());
        }
        // Self-merge idempotence as well.
        let snapshot = retried.clone();
        retried.merge(&snapshot);

        assert_eq!(once.len(), 1);
        assert_eq!(retried.len(), 1);
        assert_eq!(
            to_bits_vec(&once.warp_query(&query, 55)),
            to_bits_vec(&retried.warp_query(&query, 55))
        );
    }

    #[test]
    fn test_locality_and_zero_cross_topic_harm() {
        let config = KernelFeedbackConfig {
            eta: 0.3,
            beta: 10.0,
            norm_cap: 0.5,
            lsn_decay: 0.995,
            max_receipts: 128,
        };
        let mut mem = KernelFeedbackMemory::new(config);

        // Orthogonal topics A and B in 8D.
        let q_a = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let q_b = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

        let x_cited_a = vec![0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let x_ignored_a = vec![0.6, -0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        let receipt = FeedbackReceipt::from_slate(
            1,
            100,
            &q_a,
            &[x_cited_a.as_slice()],
            &[x_ignored_a.as_slice()],
        )
        .expect("valid slate");
        mem.record(receipt);

        // Topic A improves toward cited and moves away from ignored.
        let warped_a = mem.warp_query(&q_a, 100);
        assert!(
            dot_f32(&warped_a, &x_cited_a) > dot_f32(&q_a, &x_cited_a) + 0.15,
            "expected significant improvement on topic A"
        );
        assert!(
            dot_f32(&warped_a, &x_ignored_a) < dot_f32(&q_a, &x_ignored_a) - 0.15,
            "expected repulsion from ignored doc on topic A"
        );

        // Orthogonal topic B is virtually untouched: exp(-10) ≈ 4.54e-5.
        let bias_b = mem.compute_online_bias(&q_b, 100);
        let bias_b_norm = l2_norm_f32(&bias_b);
        assert!(
            bias_b_norm < 1e-4,
            "expected orthogonal topic bias < 1e-4, got {bias_b_norm}"
        );
        let warped_b = mem.warp_query(&q_b, 100);
        assert!(
            dot_f32(&warped_b, &q_b) > 0.999999,
            "expected orthogonal topic B to remain virtually untouched"
        );
    }

    #[test]
    fn test_norm_cap_and_nan_safety() {
        let config = KernelFeedbackConfig {
            eta: 0.3,
            beta: 10.0,
            norm_cap: 0.5,
            lsn_decay: 0.995,
            max_receipts: 128,
        };
        let mut mem = KernelFeedbackMemory::new(config);
        let q = vec![1.0, 0.0, 0.0, 0.0];

        for i in 0..100u64 {
            mem.record(FeedbackReceipt {
                receipt_id: i,
                lsn: 1000 + i,
                query: q.clone(),
                delta: vec![0.0, 1000.0, -500.0, 250.0],
            });
        }

        let bias = mem.compute_online_bias(&q, 1100);
        let norm = l2_norm_f32(&bias);
        assert!(
            norm <= config.norm_cap + 1e-5,
            "expected ||b_on(q)||_2 <= {}, got {norm}",
            config.norm_cap
        );
        assert!(bias.iter().all(|x| x.is_finite()));

        let warped = mem.warp_query(&q, 1100);
        assert!(warped.iter().all(|x| x.is_finite()));
        assert!((l2_norm_f32(&warped) - 1.0).abs() < 1e-5);

        // Empty receipts: clean unit vector for non-zero query, zero vector for zero query.
        let empty = KernelFeedbackMemory::new(config);
        let unit = empty.warp_query(&[3.0, 4.0, 0.0], 10);
        assert!((unit[0] - 0.6).abs() < 1e-6);
        assert!((unit[1] - 0.8).abs() < 1e-6);
        assert_eq!(unit[2], 0.0);

        let zero_q = vec![0.0, 0.0, 0.0, 0.0];
        let zero_bias = mem.compute_online_bias(&zero_q, 1100);
        assert_eq!(zero_bias, vec![0.0; 4]);
        let zero_warp = mem.warp_query(&zero_q, 1100);
        assert_eq!(zero_warp, vec![0.0; 4]);

        // NaN/Inf query safety.
        let bad_q = vec![f32::NAN, 1.0, f32::INFINITY, 0.0];
        let bad_bias = mem.compute_online_bias(&bad_q, 1100);
        assert!(bad_bias.iter().all(|x| x.is_finite()));
        let bad_warp = mem.warp_query(&bad_q, 1100);
        assert!(bad_warp.iter().all(|x| x.is_finite()));

        // from_slate edge cases.
        assert!(FeedbackReceipt::from_slate(1, 1, &[], &[&[1.0]], &[&[0.0]]).is_none());
        assert!(FeedbackReceipt::from_slate(1, 1, &[1.0], &[], &[&[0.0]]).is_none());
        assert!(FeedbackReceipt::from_slate(1, 1, &[1.0], &[&[1.0]], &[]).is_none());
        assert!(
            FeedbackReceipt::from_slate(1, 1, &[1.0, 2.0], &[&[1.0]], &[&[1.0, 2.0]]).is_none()
        );
    }

    #[test]
    fn test_wal_serialization_round_trip() {
        let receipt = FeedbackReceipt {
            receipt_id: 0xDEAD_BEEF_CAFE_BABE,
            lsn: 987_654_321_012,
            query: vec![0.125, -0.5, 0.0, 1.0, -3.25e-7],
            delta: vec![-0.75, 0.333_333_34, 2.5, -1.0e-12, 0.0],
        };

        let bytes = receipt.to_bytes();
        let decoded = FeedbackReceipt::from_bytes(&bytes).expect("round-trip decode");
        assert_eq!(decoded, receipt);

        // Error handling: truncated, bad magic, bad version, trailing bytes.
        assert_eq!(
            FeedbackReceipt::from_bytes(&bytes[..10]),
            Err(ReceiptCodecError::Truncated)
        );
        assert_eq!(
            FeedbackReceipt::from_bytes(&bytes[..bytes.len() - 1]),
            Err(ReceiptCodecError::Truncated)
        );

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            FeedbackReceipt::from_bytes(&bad_magic),
            Err(ReceiptCodecError::InvalidMagic)
        );

        let mut bad_ver = bytes.clone();
        bad_ver[4] = 99;
        assert_eq!(
            FeedbackReceipt::from_bytes(&bad_ver),
            Err(ReceiptCodecError::UnsupportedVersion(99))
        );

        let mut trailing = bytes.clone();
        trailing.extend_from_slice(&[0xAA, 0xBB]);
        assert_eq!(
            FeedbackReceipt::from_bytes(&trailing),
            Err(ReceiptCodecError::TrailingBytes(2))
        );
    }

    #[test]
    fn test_lsn_decay_and_max_receipts_window() {
        let config = KernelFeedbackConfig {
            eta: 1.0,
            beta: 10.0,
            norm_cap: 10.0,
            lsn_decay: 0.5,
            max_receipts: 2,
        };
        let mut mem = KernelFeedbackMemory::new(config);
        let q = vec![1.0, 0.0];

        // Older receipt (lsn=1) should be excluded once 2 newer receipts exist.
        mem.record(FeedbackReceipt {
            receipt_id: 1,
            lsn: 1,
            query: q.clone(),
            delta: vec![0.0, 100.0],
        });
        mem.record(FeedbackReceipt {
            receipt_id: 2,
            lsn: 10,
            query: q.clone(),
            delta: vec![0.0, 1.0],
        });
        mem.record(FeedbackReceipt {
            receipt_id: 3,
            lsn: 12,
            query: q.clone(),
            delta: vec![0.0, 1.0],
        });

        // At now_lsn = 12:
        // receipt 3 (lsn=12): age 0 -> 0.5^0 * 1.0 = 1.0
        // receipt 2 (lsn=10): age 2 -> 0.5^2 * 1.0 = 0.25
        // receipt 1 (lsn=1): outside max_receipts=2 window
        let bias = mem.compute_online_bias(&q, 12);
        assert!((bias[1] - 1.25).abs() < 1e-6, "got {:?}", bias);
        // All 3 receipts remain stored for CRDT merge fidelity.
        assert_eq!(mem.len(), 3);
    }
}
