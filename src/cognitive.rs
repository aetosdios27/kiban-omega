//! Phase V3 — Unified Per-Agent Cognitive Memory Index & Hybrid Retrieval Fusion.
//!
//! Combines all Kiban-Ω cognitive retrieval engines behind one crash-safe facade:
//! - **V1 TurboQuant + QJL** (online `3 b/dim` unbiased vector search)
//! - **V2.1 Seismic** (SIGIR '24 block-summary sparse BM25 over B5 Elias-Fano)
//! - **V2.2 HippoRAG-2** (ICML '25 sparse Personalized PageRank for multi-hop recall)
//! - **Tropical Multi-`λ` Decay** (heterogeneous per-memory exponential decay)
//! - **Knowledge-Update Superseding** (`fact_key` demotion of outdated facts)
//! - **Calibrated Abstention** (score-floor gating for unanswerable queries)
//! - **Bitemporal Memory** (valid time × transaction time; time-travel queries on both axes)
//! - **Exact Rerank** (f16 full-precision rescoring of quantized semantic candidates)

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::manifold::MemoryId;
use crate::simd::vector::{
    batch_dot_f16_f32_contiguous, batch_dot_f16_f32_indexed, dot_and_norm_sq_f16_f32, dot_f16_f32,
    dot_f32, f16_to_f32_slice, f32_to_f16_slice,
};
use crate::retrieval::{
    AbstentionDecision, AnchorSession, AnchorVerifier, ArtifactMeta, ConstraintSchema,
    FeedbackReceipt, HippoRagGraph, KernelFeedbackMemory, Reason, SeismicIndex, SessionSegmenter,
    SessionUnit, TypedCoverageConfig, VerificationOutcome, cascade_abstain, compose_hybrid_result,
    extract_entities, score_sessions_rrf,
    session_burst::{DEFAULT_BURST_KINDS, DEFAULT_EXTERNAL_THRESHOLD, DEFAULT_RRF_K, DEFAULT_SESSION_GAP_SECS},
};
use crate::vector::{HyperbolicConfig, HyperbolicIndex, TurboQuantConfig, TurboQuantIndex};

/// Reserved ordered-key prefix used to persist cognitive metadata through the Light-Cone WAL.
pub const COGNITIVE_WAL_PREFIX: &[u8] = b"\x00cog:";
const COG_MAGIC_V1: &[u8; 4] = b"KCG1";
const COG_MAGIC: &[u8; 4] = b"KCG2";

/// Bitemporal coordinates of one memory.
///
/// * **Valid time** `[valid_from, valid_to)`: when the fact was true in the world.
/// * **Transaction time** `tx_time`: when Kiban-Ω learned it.
///
/// Facts sharing a `fact_key` form a version chain. A version is never destroyed by a newer one:
/// it stays the answer for valid times before its successor starts, and for any query made "as
/// known" before the successor was recorded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bitemporal {
    pub valid_from: f64,
    pub valid_to: f64,
    pub tx_time: f64,
}

impl Bitemporal {
    /// Open-ended validity starting at `t`, recorded at `t` (the pre-bitemporal default).
    pub fn point(t: f64) -> Self {
        Self { valid_from: t, valid_to: f64::INFINITY, tx_time: t }
    }
}

/// Time-travel filter for cognitive search. All `None` = current knowledge, current validity.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TimeTravel {
    /// "What was true at valid time V?"
    pub as_of_valid: Option<f64>,
    /// "…as the system knew it at transaction time T?" (ignores anything recorded after T)
    pub as_of_tx: Option<f64>,
    /// "What was true at any point during [a, b]?" (interval overlap)
    pub valid_between: Option<(f64, f64)>,
}

impl TimeTravel {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.as_of_valid.is_some() || self.as_of_tx.is_some() || self.valid_between.is_some()
    }
}

/// Fusion weights and calibration knobs for [`KibanOmega::search_cognitive`](crate::db::KibanOmega::search_cognitive).
#[derive(Clone, Copy, Debug)]
pub struct HybridWeights {
    pub semantic: f32,
    pub lexical: f32,
    pub graph: f32,
    pub temporal: f32,
    /// Multiplier applied to memories superseded by a newer `fact_key` write (default `0.15`).
    pub supersede_penalty: f32,
    /// Minimum raw evidence score required to avoid abstention (default `0.0` = disabled;
    /// set e.g. `0.20` for calibrated abstention on unanswerable queries).
    pub abstention_threshold: f32,
}

impl Default for HybridWeights {
    fn default() -> Self {
        Self {
            semantic: 0.45,
            lexical: 0.30,
            graph: 0.20,
            temporal: 0.05,
            supersede_penalty: 0.15,
            abstention_threshold: 0.0,
        }
    }
}

/// Ranked result returned by [`KibanOmega::search_cognitive`](crate::db::KibanOmega::search_cognitive).
#[derive(Clone, Debug, PartialEq)]
pub struct CognitiveHit {
    pub memory_id: MemoryId,
    pub score: f32,
    pub semantic_score: f32,
    pub lexical_score: f32,
    pub graph_score: f32,
    pub temporal_score: f32,
    pub superseded: bool,
}

/// Ranked result returned by [`AgentCognitiveIndex::search_hyperbolic`] /
/// [`KibanOmega::search_cognitive_hyperbolic`](crate::db::KibanOmega::search_cognitive_hyperbolic).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CognitiveHyperbolicHit {
    pub memory_id: MemoryId,
    /// Hyperbolic geodesic distance `d_L(q, x)`.
    pub distance: f32,
    /// Negative Lorentz inner product `q_0 * x_0 - <q_s, x_s>` (smaller is closer).
    pub score: f32,
    /// Hyperbolic abstraction radius `R(x)` of this memory.
    pub radius: f32,
}

/// Outcome of [`AgentCognitiveIndex::search_with_abstention`] /
/// [`KibanOmega::search_cognitive_with_abstention`](crate::db::KibanOmega::search_cognitive_with_abstention),
/// pairing ranked hits with the two-stage (`OOD-A` cosine + `OOD-B` anchor-verify) abstention decision.
#[derive(Clone, Debug)]
pub struct CognitiveSearchOutcome {
    pub hits: Vec<CognitiveHit>,
    pub max_cosine: f32,
    pub decision: AbstentionDecision,
    pub verification: Option<VerificationOutcome>,
}

/// Persisted cognitive sidecar payload for a single memory.
#[derive(Clone, Debug)]
pub struct CognitiveRecord {
    pub agent_id: u32,
    pub memory_id: MemoryId,
    pub lambda: f64,
    pub s0: f64,
    pub t0: f64,
    pub fact_key: Option<String>,
    pub entities: Vec<String>,
    pub embedding: Vec<f32>,
    pub bitemporal: Bitemporal,
}

impl CognitiveRecord {
    /// Builds the deterministic ordered key `b"\x00cog:" || agent_id_be || mem_id_be`.
    pub fn wal_key(agent_id: u32, memory_id: MemoryId) -> [u8; 25] {
        let mut k = [0u8; 25];
        k[0..5].copy_from_slice(COGNITIVE_WAL_PREFIX);
        k[5..9].copy_from_slice(&agent_id.to_be_bytes());
        k[9..25].copy_from_slice(&memory_id.0.to_be_bytes());
        k
    }

    /// The key of a rewritten record. A rewrite goes under a new key and then erases the old
    /// one: at least one of them survives any crash, and nothing is left of the old one later.
    pub(crate) fn wal_key_of(agent_id: u32, memory_id: MemoryId, revision: u32) -> Vec<u8> {
        let mut k = Self::wal_key(agent_id, memory_id).to_vec();
        if revision > 0 {
            k.extend_from_slice(&revision.to_be_bytes());
        }
        k
    }

    /// The memory id and revision in a key made by [`Self::wal_key_of`].
    pub(crate) fn parse_wal_key(key: &[u8]) -> Option<(u128, u32)> {
        let rest = key.strip_prefix(COGNITIVE_WAL_PREFIX)?.get(4..)?;
        let (id, revision) = rest.split_first_chunk::<16>()?;
        let revision = match revision {
            [] => 0,
            r => u32::from_be_bytes(r.try_into().ok()?),
        };
        Some((u128::from_be_bytes(*id), revision))
    }

    /// Encodes this cognitive sidecar record into a compact binary buffer.
    pub fn encode(&self) -> Vec<u8> {
        let fk_bytes = self.fact_key.as_deref().unwrap_or("").as_bytes();
        let mut out = Vec::with_capacity(
            4 + 4 + 16 + 24 + 2 + fk_bytes.len() + 2 + self.embedding.len() * 4 + 32,
        );
        out.extend_from_slice(COG_MAGIC);
        out.extend_from_slice(&self.agent_id.to_le_bytes());
        out.extend_from_slice(&self.memory_id.0.to_le_bytes());
        out.extend_from_slice(&self.lambda.to_le_bytes());
        out.extend_from_slice(&self.s0.to_le_bytes());
        out.extend_from_slice(&self.t0.to_le_bytes());

        let has_fk = if self.fact_key.is_some() { 1u8 } else { 0u8 };
        out.push(has_fk);
        out.extend_from_slice(&(fk_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(fk_bytes);

        out.extend_from_slice(&(self.entities.len() as u16).to_le_bytes());
        for ent in &self.entities {
            let eb = ent.as_bytes();
            out.extend_from_slice(&(eb.len() as u16).to_le_bytes());
            out.extend_from_slice(eb);
        }

        out.extend_from_slice(&(self.embedding.len() as u16).to_le_bytes());
        for &v in &self.embedding {
            out.extend_from_slice(&v.to_le_bytes());
        }
        // KCG2 trailer: bitemporal coordinates.
        out.extend_from_slice(&self.bitemporal.valid_from.to_le_bytes());
        out.extend_from_slice(&self.bitemporal.valid_to.to_le_bytes());
        out.extend_from_slice(&self.bitemporal.tx_time.to_le_bytes());
        out
    }

    /// Decodes a cognitive sidecar record from bytes written by [`Self::encode`].
    pub fn decode(data: &[u8]) -> Option<Self> {
        if data.len() < 4 + 4 + 16 + 24 + 1 + 2 + 2 + 2 {
            return None;
        }
        let v2 = match &data[0..4] {
            m if m == COG_MAGIC => true,
            m if m == COG_MAGIC_V1 => false, // pre-bitemporal records still replay
            _ => return None,
        };
        let mut off = 4usize;
        let agent_id = u32::from_le_bytes(data[off..off + 4].try_into().ok()?);
        off += 4;
        let mem_raw = u128::from_le_bytes(data[off..off + 16].try_into().ok()?);
        off += 16;
        let lambda = f64::from_le_bytes(data[off..off + 8].try_into().ok()?);
        off += 8;
        let s0 = f64::from_le_bytes(data[off..off + 8].try_into().ok()?);
        off += 8;
        let t0 = f64::from_le_bytes(data[off..off + 8].try_into().ok()?);
        off += 8;

        let has_fk = data[off] != 0;
        off += 1;
        let fk_len = u16::from_le_bytes(data[off..off + 2].try_into().ok()?) as usize;
        off += 2;
        if off + fk_len + 2 > data.len() {
            return None;
        }
        let fact_key = if has_fk {
            Some(String::from_utf8(data[off..off + fk_len].to_vec()).ok()?)
        } else {
            None
        };
        off += fk_len;

        let num_ents = u16::from_le_bytes(data[off..off + 2].try_into().ok()?) as usize;
        off += 2;
        let mut entities = Vec::with_capacity(num_ents);
        for _ in 0..num_ents {
            if off + 2 > data.len() {
                return None;
            }
            let elen = u16::from_le_bytes(data[off..off + 2].try_into().ok()?) as usize;
            off += 2;
            if off + elen > data.len() {
                return None;
            }
            entities.push(String::from_utf8(data[off..off + elen].to_vec()).ok()?);
            off += elen;
        }

        if off + 2 > data.len() {
            return None;
        }
        let dim = u16::from_le_bytes(data[off..off + 2].try_into().ok()?) as usize;
        off += 2;
        if off + dim * 4 > data.len() {
            return None;
        }
        let mut embedding = Vec::with_capacity(dim);
        for _ in 0..dim {
            embedding.push(f32::from_le_bytes(data[off..off + 4].try_into().ok()?));
            off += 4;
        }
        let bitemporal = if v2 {
            if off + 24 > data.len() {
                return None;
            }
            let rd = |o: usize| f64::from_le_bytes(data[o..o + 8].try_into().unwrap());
            Bitemporal { valid_from: rd(off), valid_to: rd(off + 8), tx_time: rd(off + 16) }
        } else {
            Bitemporal::point(t0)
        };

        Some(Self {
            agent_id,
            memory_id: MemoryId(mem_raw),
            lambda,
            s0,
            t0,
            fact_key,
            entities,
            embedding,
            bitemporal,
        })
    }
}

#[derive(Clone, Debug)]
struct MemMeta {
    memory_id: MemoryId,
    lambda: f64,
    s0: f64,
    t0: f64,
    /// Superseded under the *default* view (latest knowledge, latest validity).
    superseded: bool,
    bt: Bitemporal,
    /// Normalized `fact_key`, if this memory is one version of a versioned fact.
    fact_key: Option<String>,
    /// Optional logical channel / thread identifier for session burst segmentation.
    channel: String,
    /// Optional artifact kind (e.g. `"slack"`, `"chat"`, `"code_review"`, `"meeting_transcript"`).
    kind: String,
    /// Whether this memory originated from an external/untrusted boundary.
    is_external: bool,
    /// Extracted entities grouped by entity type (e.g. `"person" -> ["alice"]`).
    typed_entities: HashMap<String, Vec<String>>,
    /// Ordered speakers / participants (opener first) for role-constraint verification.
    speakers: Vec<String>,
    /// Raw text retained for session-level BM25 and anchor-then-verify constraint checks.
    text_raw: String,
    /// Deleted. The slot stays, emptied, because slots are positions.
    deleted: bool,
    /// Which key the record of this memory is under.
    revision: u32,
}

/// Per-agent hybrid cognitive index (TurboQuant+QJL + Seismic + HippoRAG-2 PPR + Decay +
/// bitemporal fact versioning + f16 exact rerank + gated kernel online feedback +
/// session-burst retrieval + typed anchor-then-verify abstention).
pub struct AgentCognitiveIndex {
    vector: Option<TurboQuantIndex>,
    seismic: SeismicIndex,
    graph: HippoRagGraph,
    slots: Vec<MemMeta>,
    /// Fast `MemoryId -> slot` lookup for feedback receipt extraction and context attachment.
    id_to_slot: HashMap<MemoryId, usize>,
    /// Every version (slot) of every `fact_key`, in insertion order.
    fact_versions: HashMap<String, Vec<usize>>,
    /// f16 copies of the embeddings for exact rescoring of quantized candidates.
    exact: Vec<u16>,
    exact_dim: usize,
    exact_off: Vec<u32>,
    /// Number of live slots currently holding an f16 embedding (`exact_off[slot] != u32::MAX`).
    exact_live_count: usize,
    /// `true` iff every slot `0..slots.len()` is non-deleted and stored contiguously at
    /// `exact_off[slot] == slot as u32` (enables zero-gather contiguous SIMD exact scan).
    exact_contiguous: bool,
    /// Mean of the stored embeddings, subtracted before quantization. Embedding models put most of
    /// every vector's mass on one shared direction; quantizing `x - mean` spends the 2-bit budget on
    /// the part that tells documents apart. `q . (x - mean)` differs from `q . x` by the same constant
    /// for every document, so the scan order is unaffected by the shift itself.
    center: Vec<f32>,
    /// Commutative set-union online query-warp feedback memory (zero-rebuild adaptation).
    feedback_memory: KernelFeedbackMemory,
    /// Monotonic logical sequence number for recorded feedback receipts.
    feedback_lsn: u64,
    /// Optional workspace constraint schema for Stage-2 (`OOD-B`) anchor-then-verify abstention.
    constraint_schema: Option<ConstraintSchema>,
    /// Opt-in Lorentz-Hyperbolic (`H^d`) hierarchical memory index (lazily initialized on first use).
    hyperbolic: Option<HyperbolicIndex>,
}

/// Re-centre (and rebuild the quantized index) when the embedding count reaches these sizes:
/// doubling checkpoints keep the total rebuild work under 2x the insert work.
const RECENTER_FIRST: usize = 64;
const RECENTER_LAST: usize = 1 << 17;

/// Maximum `f16` element count (`live_vectors * dim`) eligible for the direct AVX2+F16C exact
/// scan fast path when `TurboQuantIndex`'s IVF coarse-cluster layer is active (`4,096 * 768` =
/// 6.0 MiB in `f16`, measured crossover point where IVF + Stage-1 FastScan + F16C rerank
/// becomes faster than scanning all `f16` rows).
const EXACT_SCAN_MAX_ELEMS_WITH_IVF: usize = 4_096 * 768;

/// Maximum `f16` element count eligible for the direct AVX2+F16C exact scan fast path when IVF
/// is inactive (small or unclustered isotropic corpora, `6,144 * 768` = 9.0 MiB in `f16`).
const EXACT_SCAN_MAX_ELEMS_NO_IVF: usize = 6_144 * 768;

/// Total order of fact versions: later valid_from wins, then later tx_time, then later insert.
#[inline]
fn version_key(m: &MemMeta, slot: usize) -> (f64, f64, usize) {
    (m.bt.valid_from, m.bt.tx_time, slot)
}

#[inline]
fn version_newer(a: (f64, f64, usize), b: (f64, f64, usize)) -> bool {
    match a.0.total_cmp(&b.0) {
        std::cmp::Ordering::Equal => match a.1.total_cmp(&b.1) {
            std::cmp::Ordering::Equal => a.2 > b.2,
            o => o == std::cmp::Ordering::Greater,
        },
        o => o == std::cmp::Ordering::Greater,
    }
}

impl Default for AgentCognitiveIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentCognitiveIndex {
    pub fn new() -> Self {
        Self {
            vector: None,
            seismic: SeismicIndex::default(),
            graph: HippoRagGraph::default(),
            slots: Vec::new(),
            id_to_slot: HashMap::new(),
            fact_versions: HashMap::new(),
            exact: Vec::new(),
            exact_dim: 0,
            exact_off: Vec::new(),
            exact_live_count: 0,
            exact_contiguous: true,
            center: Vec::new(),
            feedback_memory: KernelFeedbackMemory::default(),
            feedback_lsn: 0,
            constraint_schema: None,
            hyperbolic: None,
        }
    }

    /// Returns `(quantized_vector_bytes, fp16_rerank_bytes)` currently held in RAM.
    ///
    /// Note: `TurboQuantIndex` alone is `~392 B/vec` at `d = 768` (`7.8x` smaller than `f32`),
    /// while `AgentCognitiveIndex` also retains `f16` copies (`2 * dim` bytes/vec) in `self.exact`
    /// for full-precision candidate rescoring (`~1,928 B/vec` combined, `1.59x` smaller than `f32`).
    pub fn vector_ram_bytes(&self) -> (usize, usize) {
        let q_bytes = self
            .vector
            .as_ref()
            .map(|v| (v.len() as f64 * v.quantized_bytes_per_vector()).round() as usize)
            .unwrap_or(0);
        let fp16_bytes = self.exact.len() * std::mem::size_of::<u16>()
            + self.exact_off.len() * std::mem::size_of::<u32>()
            + self.center.len() * std::mem::size_of::<f32>();
        (q_bytes, fp16_bytes)
    }

    /// Total estimated vector + slot metadata RAM in bytes (explicitly including the `f16` rerank store).
    pub fn estimated_ram_bytes(&self) -> usize {
        let (q_bytes, fp16_bytes) = self.vector_ram_bytes();
        let meta_bytes = self.slots.len() * std::mem::size_of::<MemMeta>();
        q_bytes + fp16_bytes + meta_bytes
    }

    /// Pre-bitemporal insert: open-ended validity from `t0`, recorded at `t0`.
    #[allow(clippy::too_many_arguments)]
    pub fn insert(
        &mut self,
        memory_id: MemoryId,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
    ) {
        self.insert_bitemporal(
            memory_id, text, embedding, entities, lambda, s0, t0, fact_key, Bitemporal::point(t0),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_bitemporal(
        &mut self,
        memory_id: MemoryId,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
    ) {
        let slot = self.slots.len();
        let key = fact_key
            .map(|fk| fk.trim().to_lowercase())
            .filter(|k| !k.is_empty());
        self.slots.push(MemMeta {
            memory_id,
            lambda,
            s0,
            t0,
            superseded: false,
            bt,
            fact_key: key.clone(),
            channel: String::new(),
            kind: String::new(),
            is_external: false,
            typed_entities: HashMap::new(),
            speakers: Vec::new(),
            text_raw: text.to_string(),
            deleted: false,
            revision: 0,
        });
        self.id_to_slot.insert(memory_id, slot);

        // Default-view superseding: only the newest version of a fact chain is "current".
        if let Some(key) = key {
            let versions = self.fact_versions.entry(key).or_default();
            let me = version_key(&self.slots[slot], slot);
            let mut newest_other: Option<usize> = None;
            for &v in versions.iter() {
                if !self.slots[v].superseded {
                    newest_other = Some(v);
                }
            }
            match newest_other {
                Some(v) if version_newer(version_key(&self.slots[v], v), me) => {
                    self.slots[slot].superseded = true;
                }
                Some(v) => self.slots[v].superseded = true,
                None => {}
            }
            versions.push(slot);
        }

        self.exact_off.push(u32::MAX);
        if self.fits(embedding.len()) {
            self.store_embedding(slot, embedding);
        } else {
            self.exact_contiguous = false;
        }

        if !text.is_empty() {
            self.seismic.insert(slot as u64, text);
        }
        self.graph.upsert_memory(slot as u64, text, entities);
    }

    /// Whether an embedding of `dim` numbers can be searched together with the ones here.
    fn fits(&self, dim: usize) -> bool {
        dim > 0 && (dim == self.exact_dim || self.exact_off.iter().all(|&off| off == u32::MAX))
    }

    /// The embedding must fit, and the slot must have none.
    fn store_embedding(&mut self, slot: usize, embedding: &[f32]) {
        if embedding.len() != self.exact_dim {
            self.exact_dim = embedding.len();
            self.exact = Vec::new();
            self.center = Vec::new();
            self.vector = None;
            self.exact_live_count = 0;
            self.exact_contiguous = slot == 0 && self.slots.len() == 1;
        }
        let row_idx = self.exact.len() / self.exact_dim;
        self.exact_off[slot] = row_idx as u32;
        self.exact_live_count += 1;
        if self.exact_contiguous {
            self.exact_contiguous =
                row_idx == slot && self.exact_live_count == self.slots.len();
        }
        let start = self.exact.len();
        self.exact.resize(start + self.exact_dim, 0);
        f32_to_f16_slice(embedding, &mut self.exact[start..start + self.exact_dim]);
        let stored = self.exact.len() / self.exact_dim;
        if (RECENTER_FIRST..=RECENTER_LAST).contains(&stored) && stored.is_power_of_two() {
            self.recenter();
        } else {
            let centered = self.centered(embedding);
            self.vector
                .get_or_insert_with(|| TurboQuantIndex::new(TurboQuantConfig::new(embedding.len(), 2, true)))
                .upsert(slot as u64, &centered);
        }
    }

    fn drop_embedding(&mut self, slot: usize) {
        if let Some(v) = &mut self.vector {
            v.delete(slot as u64);
        }
        let off = std::mem::replace(&mut self.exact_off[slot], u32::MAX);
        if off != u32::MAX {
            self.exact_live_count = self.exact_live_count.saturating_sub(1);
            self.exact_contiguous = false;
            let start = off as usize * self.exact_dim;
            self.exact[start..start + self.exact_dim].fill(0);
        }
    }

    /// Replaces the embedding of a memory whose record is now under the key of `revision`.
    pub(crate) fn set_embedding(&mut self, memory_id: MemoryId, embedding: &[f32], revision: u32) {
        if let Some(&slot) = self.id_to_slot.get(&memory_id) {
            self.drop_embedding(slot);
            if self.fits(embedding.len()) {
                self.store_embedding(slot, embedding);
            }
            self.slots[slot].revision = revision;
        }
    }

    pub(crate) fn revision(&self, memory_id: MemoryId) -> Option<u32> {
        self.id_to_slot.get(&memory_id).map(|&slot| self.slots[slot].revision)
    }

    pub(crate) fn set_revision(&mut self, memory_id: MemoryId, revision: u32) {
        if let Some(&slot) = self.id_to_slot.get(&memory_id) {
            self.slots[slot].revision = revision;
        }
    }

    /// Whether a newer version of the same fact has replaced this memory.
    pub fn is_superseded(&self, memory_id: MemoryId) -> bool {
        self.id_to_slot.get(&memory_id).is_some_and(|&slot| self.slots[slot].superseded)
    }

    /// Every memory, oldest first, with the length of the embedding it is searched by (0 if
    /// it has none).
    pub fn embedding_dims(&self) -> impl Iterator<Item = (MemoryId, usize)> {
        self.slots.iter().zip(&self.exact_off).filter(|(m, _)| !m.deleted).map(|(m, &off)| {
            (m.memory_id, if off == u32::MAX { 0 } else { self.exact_dim })
        })
    }

    /// Inserts a cognitive memory with session-burst, external-boundary, typed-entity,
    /// and speaker context metadata for session-hybrid retrieval and anchor-then-verify abstention.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_with_context(
        &mut self,
        memory_id: MemoryId,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        channel: &str,
        kind: &str,
        is_external: bool,
        typed_entities: HashMap<String, Vec<String>>,
        speakers: Vec<String>,
    ) {
        self.insert_bitemporal(
            memory_id,
            text,
            embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            Bitemporal::point(t0),
        );
        self.attach_context(memory_id, channel, kind, is_external, typed_entities, speakers);
    }

    /// Attaches session, boundary, typed-entity, and speaker context to an already-inserted memory.
    pub fn attach_context(
        &mut self,
        memory_id: MemoryId,
        channel: &str,
        kind: &str,
        is_external: bool,
        typed_entities: HashMap<String, Vec<String>>,
        speakers: Vec<String>,
    ) {
        if let Some(&slot) = self.id_to_slot.get(&memory_id)
            && let Some(meta) = self.slots.get_mut(slot)
        {
            meta.channel = channel.to_string();
            meta.kind = kind.to_string();
            meta.is_external = is_external;
            meta.typed_entities = typed_entities;
            meta.speakers = speakers;
        }
    }

    /// Removes a memory from every index. If it was the current version of a fact, the newest
    /// remaining version becomes current again. Returns `false` if it is not here.
    pub fn delete(&mut self, memory_id: MemoryId) -> bool {
        let Some(slot) = self.id_to_slot.remove(&memory_id) else {
            return false;
        };
        let id = slot as u64;
        self.drop_embedding(slot);
        if let Some(h) = &mut self.hyperbolic {
            h.delete(id);
        }
        self.seismic.delete(id);
        self.graph.delete_memory(id);

        let m = &mut self.slots[slot];
        m.deleted = true;
        self.exact_contiguous = false;
        m.text_raw = String::new();
        m.channel = String::new();
        m.typed_entities = HashMap::new();
        m.speakers = Vec::new();
        if let Some(key) = m.fact_key.take()
            && let Some(versions) = self.fact_versions.get_mut(&key)
        {
            versions.retain(|&v| v != slot);
            let newest = versions.iter().copied().reduce(|a, b| {
                let key = |v: usize| version_key(&self.slots[v], v);
                if version_newer(key(b), key(a)) { b } else { a }
            });
            for &v in versions.iter() {
                self.slots[v].superseded = Some(v) != newest;
            }
            if newest.is_none() {
                self.fact_versions.remove(&key);
            }
        }
        true
    }

    /// Records a gated kernel online feedback receipt from cited vs. ignored memory IDs.
    ///
    /// Returns `true` if a valid receipt was constructed and recorded, or `false` if no valid
    /// embeddings were found for `cited_ids`/`ignored_ids` or dimensions mismatched.
    pub fn record_feedback(
        &mut self,
        receipt_id: u64,
        query_embedding: &[f32],
        cited_ids: &[MemoryId],
        ignored_ids: &[MemoryId],
    ) -> bool {
        let cited_vecs: Vec<Vec<f32>> = cited_ids
            .iter()
            .filter_map(|id| self.id_to_slot.get(id).copied())
            .filter_map(|slot| self.exact_vec_f32(slot))
            .collect();
        let ignored_vecs: Vec<Vec<f32>> = ignored_ids
            .iter()
            .filter_map(|id| self.id_to_slot.get(id).copied())
            .filter_map(|slot| self.exact_vec_f32(slot))
            .collect();
        let cited_refs: Vec<&[f32]> = cited_vecs.iter().map(Vec::as_slice).collect();
        let ignored_refs: Vec<&[f32]> = ignored_vecs.iter().map(Vec::as_slice).collect();
        let Some(receipt) = FeedbackReceipt::from_slate(
            receipt_id,
            self.feedback_lsn,
            query_embedding,
            &cited_refs,
            &ignored_refs,
        ) else {
            return false;
        };
        self.feedback_lsn = self.feedback_lsn.saturating_add(1);
        self.feedback_memory.record(receipt);
        true
    }

    /// Sets (or clears when empty) the static model-keyed query offset `b_0` in online feedback memory.
    pub fn set_static_query_offset(&mut self, offset: Vec<f32>) {
        self.feedback_memory.set_static_offset(if offset.is_empty() {
            None
        } else {
            Some(offset)
        });
    }

    /// Merges another [`KernelFeedbackMemory`] into this index via commutative CRDT set-union.
    pub fn merge_feedback(&mut self, other: &KernelFeedbackMemory) {
        self.feedback_memory.merge(other);
        if let Some(max_lsn) = self.feedback_memory.receipts().values().map(|r| r.lsn).max() {
            self.feedback_lsn = self.feedback_lsn.max(max_lsn.saturating_add(1));
        }
    }

    /// Configures the workspace [`ConstraintSchema`] used by [`Self::search_with_abstention`].
    pub fn set_constraint_schema(&mut self, schema: ConstraintSchema) {
        self.constraint_schema = Some(schema);
    }

    /// Inserts a cognitive memory (participating in Seismic, HippoRAG-2 PPR, bitemporal versioning,
    /// and TurboQuant) and additionally indexes it in the opt-in Lorentz-Hyperbolic hierarchy index.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_hyperbolic(
        &mut self,
        memory_id: MemoryId,
        text: &str,
        tangent_embedding: &[f32],
        abstraction_radius: Option<f32>,
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        bt: Bitemporal,
        fact_key: Option<String>,
    ) {
        self.insert_bitemporal(
            memory_id,
            text,
            tangent_embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key.as_deref(),
            bt,
        );
        self.attach_hyperbolic(memory_id, tangent_embedding, abstraction_radius);
    }

    /// Attaches Lorentz-Hyperbolic coordinates to an already-inserted cognitive memory,
    /// lazily initializing the opt-in [`HyperbolicIndex`] on first use.
    pub fn attach_hyperbolic(
        &mut self,
        memory_id: MemoryId,
        tangent_embedding: &[f32],
        abstraction_radius: Option<f32>,
    ) {
        if tangent_embedding.is_empty() {
            return;
        }
        let Some(&slot) = self.id_to_slot.get(&memory_id) else {
            return;
        };
        let hidx = self
            .hyperbolic
            .get_or_insert_with(|| HyperbolicIndex::new(HyperbolicConfig::new(tangent_embedding.len())));
        if hidx.dim() != tangent_embedding.len() {
            return;
        }
        hidx.insert_tangent(slot as u64, tangent_embedding, abstraction_radius);
    }

    /// Searches the opt-in Lorentz-Hyperbolic hierarchy index for `query_tangent`.
    ///
    /// - If `query_radius` is `Some(r)`, `query_tangent` is rescaled to hyperbolic radius `r`
    ///   before applying the origin exponential map (matching [`HyperbolicIndex::insert_tangent`]).
    /// - If `min_radius` or `max_radius` is provided, filters candidates to `[min_r, max_r]` via
    ///   [`HyperbolicIndex::search_by_abstraction`]; otherwise calls [`HyperbolicIndex::search_lorentz`].
    pub fn search_hyperbolic(
        &self,
        query_tangent: &[f32],
        query_radius: Option<f32>,
        min_radius: Option<f32>,
        max_radius: Option<f32>,
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<CognitiveHyperbolicHit> {
        let Some(hidx) = self.hyperbolic.as_ref() else {
            return Vec::new();
        };
        if k == 0 || query_tangent.len() != hidx.dim() {
            return Vec::new();
        }
        let cfg = hidx.config();
        let (q0, qs) = match query_radius {
            Some(r) => {
                let r_clamped = r.max(0.0);
                let norm = crate::simd::vector::dot_f32(query_tangent, query_tangent).sqrt();
                if norm < 1e-12 || r_clamped == 0.0 {
                    (1.0 / cfg.curvature.sqrt(), vec![0.0f32; cfg.dim])
                } else {
                    let scale = r_clamped / norm;
                    let scaled: Vec<f32> = query_tangent.iter().map(|&x| x * scale).collect();
                    crate::vector::hyperbolic::exp_map_origin_clamped(
                        &scaled,
                        cfg.curvature,
                        cfg.max_scaled_radius,
                    )
                }
            }
            None => crate::vector::hyperbolic::exp_map_origin_clamped(
                query_tangent,
                cfg.curvature,
                cfg.max_scaled_radius,
            ),
        };

        let raw_hits = if min_radius.is_some() || max_radius.is_some() {
            let min_r = min_radius.unwrap_or(0.0).max(0.0);
            let max_r = max_radius.unwrap_or(f32::INFINITY);
            hidx.search_by_abstraction(q0, &qs, min_r, max_r, k)
        } else {
            hidx.search_lorentz(q0, &qs, k, rerank_candidates)
        };

        raw_hits
            .into_iter()
            .filter_map(|h| {
                let slot = h.id as usize;
                let meta = self.slots.get(slot).filter(|m| !m.deleted)?;
                Some(CognitiveHyperbolicHit {
                    memory_id: meta.memory_id,
                    distance: h.distance,
                    score: h.score,
                    radius: h.radius,
                })
            })
            .collect()
    }

    pub fn seal(&mut self) {
        self.seismic.seal();
    }

    /// Is this memory part of the world as seen through `tt`?
    #[inline]
    fn visible(&self, slot: usize, tt: &TimeTravel) -> bool {
        if self.slots[slot].deleted {
            return false;
        }
        let bt = &self.slots[slot].bt;
        if let Some(t) = tt.as_of_tx
            && bt.tx_time > t
        {
            return false;
        }
        if let Some(v) = tt.as_of_valid
            && !(bt.valid_from <= v && v < bt.valid_to)
        {
            return false;
        }
        if let Some((a, b)) = tt.valid_between
            && !(a <= b && bt.valid_from < bt.valid_to && bt.valid_from <= b && bt.valid_to > a)
        {
            return false;
        }
        true
    }

    /// Is this version replaced by a newer version of the same fact, as seen through `tt`?
    fn superseded_under(&self, slot: usize, tt: &TimeTravel) -> bool {
        if !tt.is_active() {
            return self.slots[slot].superseded;
        }
        let Some(key) = self.slots[slot].fact_key.as_ref() else {
            return false;
        };
        let Some(versions) = self.fact_versions.get(key) else {
            return false;
        };
        let mut best: Option<(f64, f64, usize)> = None;
        for &v in versions {
            let m = &self.slots[v];
            if let Some(t) = tt.as_of_tx
                && m.bt.tx_time > t
            {
                continue; // not yet known at this transaction time
            }
            if let Some(at) = tt.as_of_valid
                && !(m.bt.valid_from <= at && at < m.bt.valid_to)
            {
                continue; // not valid at the instant being asked about
            }
            if let Some((_, b)) = tt.valid_between
                && m.bt.valid_from > b
            {
                continue;
            }
            let kv = version_key(m, v);
            if best.is_none_or(|b| version_newer(kv, b)) {
                best = Some(kv);
            }
        }
        // In an interval query every version that overlaps the interval was true at some point.
        if tt.valid_between.is_some() && tt.as_of_valid.is_none() {
            return false;
        }
        best.is_some_and(|b| b.2 != slot)
    }

    #[inline]
    fn centered(&self, v: &[f32]) -> Vec<f32> {
        if self.center.len() == v.len() {
            v.iter().zip(&self.center).map(|(x, m)| x - m).collect()
        } else {
            v.to_vec()
        }
    }

    /// Recomputes the mean from the f16 copies and rebuilds the quantized index on centred vectors.
    fn recenter(&mut self) {
        let d = self.exact_dim;
        let mut rows = 0;
        let mut mean = vec![0.0f64; d];
        let mut buf = vec![0.0f32; d];
        for &off in self.exact_off.iter().filter(|&&off| off != u32::MAX) {
            rows += 1;
            let row = &self.exact[off as usize * d..(off as usize + 1) * d];
            f16_to_f32_slice(row, &mut buf);
            for (m, &x) in mean.iter_mut().zip(&buf) {
                *m += x as f64;
            }
        }
        if rows == 0 {
            return;
        }
        self.center = mean.into_iter().map(|m| (m / rows as f64) as f32).collect();
        let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(d, 2, true));
        for (slot, &off) in self.exact_off.iter().enumerate() {
            if off == u32::MAX {
                continue;
            }
            let row = &self.exact[off as usize * d..(off as usize + 1) * d];
            f16_to_f32_slice(row, &mut buf);
            for (b, &m) in buf.iter_mut().zip(&self.center) {
                *b -= m;
            }
            idx.upsert_deferred_ivf(slot as u64, &buf);
        }
        idx.finalize_ivf();
        self.vector = Some(idx);
    }

    #[allow(dead_code)]
    fn exact_dot(&self, slot: usize, q: &[f32]) -> Option<f32> {
        let off = *self.exact_off.get(slot)?;
        if off == u32::MAX || q.len() != self.exact_dim {
            return None;
        }
        let base = off as usize * self.exact_dim;
        let v = &self.exact[base..base + self.exact_dim];
        Some(dot_f16_f32(v, q))
    }

    fn exact_vec_f32(&self, slot: usize) -> Option<Vec<f32>> {
        let off = *self.exact_off.get(slot)?;
        if off == u32::MAX || self.exact_dim == 0 {
            return None;
        }
        let base = off as usize * self.exact_dim;
        let row = &self.exact[base..base + self.exact_dim];
        let mut out = vec![0.0f32; self.exact_dim];
        f16_to_f32_slice(row, &mut out);
        Some(out)
    }

    fn exact_cosine(&self, slot: usize, q: &[f32], q_norm: f32) -> Option<f32> {
        let off = *self.exact_off.get(slot)?;
        if off == u32::MAX || q.len() != self.exact_dim || q_norm <= 1e-12 {
            return None;
        }
        let base = off as usize * self.exact_dim;
        let v = &self.exact[base..base + self.exact_dim];
        let (dot, v_sq) = dot_and_norm_sq_f16_f32(v, q);
        let v_norm = v_sq.sqrt();
        if v_norm <= 1e-12 {
            return None;
        }
        Some((dot / (v_norm * q_norm)).clamp(-1.0, 1.0))
    }

    /// Direct AVX2+F16C+FMA exact scan over all visible stored `f16` embeddings, returning the
    /// top `cand_k` `(slot, dot_score)` pairs sorted descending by score (tie-broken by slot).
    fn exact_scan_semantic(&self, q: &[f32], cand_k: usize, tt: &TimeTravel) -> Vec<(usize, f32)> {
        const CHUNK: usize = 256;
        let dim = self.exact_dim;
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(cand_k * 2 + CHUNK);
        let mut min_score = f32::NEG_INFINITY;
        let mut scores_buf = [0.0f32; CHUNK];

        #[inline]
        fn push_chunk(
            scored: &mut Vec<(usize, f32)>,
            min_score: &mut f32,
            cand_k: usize,
            slots: &[usize],
            scores: &[f32],
        ) {
            for (&slot, &sc) in slots.iter().zip(scores.iter()) {
                if scored.len() < cand_k || sc >= *min_score {
                    scored.push((slot, sc));
                }
            }
            if scored.len() >= cand_k * 2 + 128 {
                scored.select_nth_unstable_by(cand_k - 1, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                scored.truncate(cand_k);
                *min_score = scored.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
            }
        }

        if self.exact_contiguous && !tt.is_active() {
            let n_rows = self.exact_live_count;
            let mut row = 0usize;
            while row < n_rows {
                let take = (n_rows - row).min(CHUNK);
                let mat_start = row * dim;
                let mat_end = (row + take) * dim;
                batch_dot_f16_f32_contiguous(
                    &self.exact[mat_start..mat_end],
                    dim,
                    q,
                    &mut scores_buf[..take],
                );
                for (j, &sc) in scores_buf.iter().take(take).enumerate() {
                    if scored.len() < cand_k || sc >= min_score {
                        scored.push((row + j, sc));
                    }
                }
                if scored.len() >= cand_k * 2 + 128 {
                    scored.select_nth_unstable_by(cand_k - 1, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    scored.truncate(cand_k);
                    min_score = scored.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
                }
                row += take;
            }
        } else {
            let mut slot_buf = [0usize; CHUNK];
            let mut off_buf = [0u32; CHUNK];
            let mut len = 0usize;
            let tt_active = tt.is_active();
            for (slot, &off) in self.exact_off.iter().enumerate() {
                if off == u32::MAX {
                    continue;
                }
                if tt_active && !self.visible(slot, tt) {
                    continue;
                }
                slot_buf[len] = slot;
                off_buf[len] = off;
                len += 1;
                if len == CHUNK {
                    batch_dot_f16_f32_indexed(
                        &self.exact,
                        dim,
                        &off_buf[..len],
                        q,
                        &mut scores_buf[..len],
                    );
                    push_chunk(
                        &mut scored,
                        &mut min_score,
                        cand_k,
                        &slot_buf[..len],
                        &scores_buf[..len],
                    );
                    len = 0;
                }
            }
            if len > 0 {
                batch_dot_f16_f32_indexed(
                    &self.exact,
                    dim,
                    &off_buf[..len],
                    q,
                    &mut scores_buf[..len],
                );
                push_chunk(
                    &mut scored,
                    &mut min_score,
                    cand_k,
                    &slot_buf[..len],
                    &scores_buf[..len],
                );
            }
        }

        if scored.len() > cand_k {
            scored.select_nth_unstable_by(cand_k - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            scored.truncate(cand_k);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored
    }

    pub fn search(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
    ) -> Vec<CognitiveHit> {
        self.search_time_travel(query_text, query_embedding, now_t, k, weights, TimeTravel::default())
    }

    pub fn search_time_travel(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        tt: TimeTravel,
    ) -> Vec<CognitiveHit> {
        self.search_time_travel_inner(query_text, query_embedding, now_t, k, weights, tt).0
    }

    fn search_time_travel_inner(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        tt: TimeTravel,
    ) -> (Vec<CognitiveHit>, f32) {
        if k == 0 || self.slots.is_empty() {
            return (Vec::new(), 0.0);
        }
        // Time-travel filters discard candidates after retrieval, so over-fetch when active.
        let cand_k = (k * 6).max(32) * if tt.is_active() { 4 } else { 1 };

        // Apply gated kernel online feedback query warp only when feedback or static offset exists.
        let warped_buf: Option<Vec<f32>> = if !query_embedding.is_empty()
            && (!self.feedback_memory.is_empty() || self.feedback_memory.static_offset().is_some())
        {
            Some(self.feedback_memory.warp_query(query_embedding, self.feedback_lsn))
        } else {
            None
        };
        let effective_query: &[f32] = warped_buf.as_deref().unwrap_or(query_embedding);

        // 1. Semantic: adaptive exact AVX2+F16C scan on small/medium corpora, or
        //    TurboQuant + QJL candidate generation + batched AVX2+F16C exact rerank on large corpora.
        let mut sem_ranked: Vec<(usize, f32)> = Vec::new();
        let mut max_sem = 0.0f32;
        let mut max_cosine = 0.0f32;
        if !effective_query.is_empty()
            && self.exact_live_count > 0
            && self.exact_dim == effective_query.len()
        {
            let ivf_active = self
                .vector
                .as_ref()
                .is_some_and(|v| v.ivf_cluster_count() > 0);
            let max_exact_elems = if ivf_active {
                EXACT_SCAN_MAX_ELEMS_WITH_IVF
            } else {
                EXACT_SCAN_MAX_ELEMS_NO_IVF
            };
            let use_exact_scan =
                self.exact_live_count.saturating_mul(self.exact_dim) <= max_exact_elems;

            let scored: Vec<(usize, f32)> = if use_exact_scan {
                self.exact_scan_semantic(effective_query, cand_k, &tt)
            } else if let Some(ref vidx) = self.vector {
                // Quantized Stage-1 FastScan over-fetches a candidate pool (skipping redundant
                // Stage-2 QJL reranking because batched AVX2+F16C exact dot products immediately
                // rescore the full pool in ~10us with zero quantization error).
                let pool = (cand_k * 8).max(256);
                let offset: f32 = if self.center.len() == effective_query.len() {
                    dot_f32(effective_query, &self.center)
                } else {
                    0.0
                };
                let raw_hits = vidx.search_stage1(effective_query, pool);
                let mut vis_slots: Vec<usize> = Vec::with_capacity(raw_hits.len());
                let mut vis_offs: Vec<u32> = Vec::with_capacity(raw_hits.len());
                let mut fallback_scored: Vec<(usize, f32)> = Vec::new();
                for h in raw_hits {
                    let slot = h.id as usize;
                    if !self.visible(slot, &tt) {
                        continue;
                    }
                    let off = self.exact_off.get(slot).copied().unwrap_or(u32::MAX);
                    if off != u32::MAX {
                        vis_slots.push(slot);
                        vis_offs.push(off);
                    } else {
                        fallback_scored.push((slot, h.score + offset));
                    }
                }
                let mut rerank_dots = vec![0.0f32; vis_offs.len()];
                batch_dot_f16_f32_indexed(
                    &self.exact,
                    self.exact_dim,
                    &vis_offs,
                    effective_query,
                    &mut rerank_dots,
                );
                let mut out: Vec<(usize, f32)> = vis_slots
                    .into_iter()
                    .zip(rerank_dots)
                    .chain(fallback_scored)
                    .collect();
                if out.len() > cand_k {
                    out.select_nth_unstable_by(cand_k - 1, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    out.truncate(cand_k);
                }
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                out
            } else {
                Vec::new()
            };

            let q_norm = dot_f32(effective_query, effective_query).sqrt();
            for &(slot, _) in scored.iter().take(4) {
                if let Some(cos) = self.exact_cosine(slot, effective_query, q_norm)
                    && cos > max_cosine
                {
                    max_cosine = cos;
                }
            }

            sem_ranked = scored;
            for (_, sc) in &mut sem_ranked {
                let s = (*sc).max(0.0);
                if s > max_sem {
                    max_sem = s;
                }
                *sc = s;
            }
        }

        // 2. Lexical (Seismic BM25 over Elias-Fano)
        let mut lex_ranked: Vec<(usize, f32)> = Vec::new();
        let mut max_lex = 0.0f32;
        if !query_text.is_empty()
            && (weights.lexical != 0.0
                || weights.graph != 0.0
                || weights.abstention_threshold > 0.0)
        {
            let (hits, _) = self.seismic.search(query_text, cand_k, true);
            lex_ranked.reserve(hits.len());
            for h in hits {
                let slot = h.id as usize;
                if !self.visible(slot, &tt) {
                    continue;
                }
                if h.score > max_lex {
                    max_lex = h.score;
                }
                lex_ranked.push((slot, h.score));
            }
            lex_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        // 3. Multi-hop Associative Graph (HippoRAG-2 Sparse PPR)
        // Skip entirely when graph weight is zero and calibrated abstention is disabled.
        let mut graph_ranked: Vec<(usize, f32)> = Vec::new();
        let mut max_graph = 0.0f32;
        let mut any_ent_matched = false;
        if weights.graph != 0.0 || (weights.abstention_threshold > 0.0 && !query_text.is_empty()) {
            // Enforce bitemporal visibility and historical fact_key supersession *inside* the
            // random walk so invisible/future/expired/superseded passages cannot bridge mass.
            let graph_visible = |doc_id: u64| -> bool {
                let slot = doc_id as usize;
                slot < self.slots.len()
                    && self.visible(slot, &tt)
                    && !self.superseded_under(slot, &tt)
            };
            let seed_ents = if query_text.is_empty() {
                Vec::new()
            } else {
                extract_entities(query_text)
            };
            any_ent_matched = seed_ents
                .iter()
                .any(|e| self.graph.contains_visible_entity(e, graph_visible));
            let mut seed_mems: Vec<(u64, f32)> = Vec::with_capacity(6);
            // Only seed PPR from semantic/lexical hits when they clear minimal relevance,
            // and keep their weight modest when explicit query entities matched the graph
            // so 2-hop/3-hop entity paths aren't drowned out by generic lexical matches.
            let mem_seed_weight = if any_ent_matched { 0.15 } else { 0.5 };
            if max_sem >= 0.30 {
                for &(slot, s) in sem_ranked.iter().take(3) {
                    seed_mems.push((slot as u64, mem_seed_weight * (s / max_sem)));
                }
            }
            if max_lex > 0.0 {
                for &(slot, s) in lex_ranked.iter().take(3) {
                    seed_mems.push((slot as u64, mem_seed_weight * (s / max_lex)));
                }
            }
            let ppr_hits = self.graph.personalized_pagerank_with_visibility(
                &seed_ents,
                &seed_mems,
                cand_k,
                10,
                0.20,
                graph_visible,
            );
            graph_ranked.reserve(ppr_hits.len());
            for h in ppr_hits {
                if h.score > max_graph {
                    max_graph = h.score;
                }
                graph_ranked.push((h.memory_id as usize, h.score));
            }
            graph_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        // Calibrated abstention check: if raw evidence across all modalities is below floor, abstain!
        if weights.abstention_threshold > 0.0 {
            let raw_evidence = max_sem
                .max((max_lex / 8.0).min(1.0))
                .max(if any_ent_matched { max_graph } else { 0.0 });
            if raw_evidence < weights.abstention_threshold {
                return (Vec::new(), max_cosine);
            }
        }

        // Scale-invariant Reciprocal Rank Fusion (RRF, k = 60) across semantic, lexical, and
        // HippoRAG-2 PPR modalities without HashMap heap churn.
        const RRF_K: f32 = 60.0;

        // Zero-merge fast path when only semantic hits are present.
        if lex_ranked.is_empty() && graph_ranked.is_empty() {
            let mut max_temp = 0.0f32;
            let mut raw_temps: Vec<f32> = if weights.temporal != 0.0 {
                let mut v = Vec::with_capacity(sem_ranked.len());
                for &(slot, _) in &sem_ranked {
                    let m = &self.slots[slot];
                    let dt = (now_t - m.t0).max(0.0);
                    let decayed = (m.s0 * (-m.lambda * dt).exp()) as f32;
                    if decayed > max_temp {
                        max_temp = decayed;
                    }
                    v.push(decayed);
                }
                v
            } else {
                Vec::new()
            };

            let mut out: Vec<CognitiveHit> = Vec::with_capacity(sem_ranked.len());
            let mut pos_rank = 0usize;
            for (i, &(slot, raw_sc)) in sem_ranked.iter().enumerate() {
                let m = &self.slots[slot];
                let s_sem = if raw_sc > 0.0 {
                    let r = RRF_K / (RRF_K + pos_rank as f32);
                    pos_rank += 1;
                    r
                } else {
                    0.0
                };
                let s_temp = if max_temp > 0.0 {
                    raw_temps[i] / max_temp
                } else {
                    0.0
                };
                let mut total = weights.semantic * s_sem + weights.temporal * s_temp;
                let superseded = self.superseded_under(slot, &tt);
                if superseded {
                    total *= weights.supersede_penalty;
                }
                out.push(CognitiveHit {
                    memory_id: m.memory_id,
                    score: total,
                    semantic_score: s_sem,
                    lexical_score: 0.0,
                    graph_score: 0.0,
                    temporal_score: s_temp,
                    superseded,
                });
            }
            raw_temps.clear();
            out.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.memory_id.0.cmp(&b.memory_id.0))
            });
            out.truncate(k);
            return (out, max_cosine);
        }

        // General multi-modality fusion: pack (slot, modality_tag, rrf_score) into one small
        // Vec, sort by slot, and group linearly — zero HashMaps.
        let total_entries = sem_ranked.len() + lex_ranked.len() + graph_ranked.len();
        let mut entries: Vec<(usize, u8, f32)> = Vec::with_capacity(total_entries);

        let mut push_rrf = |ranked: &[(usize, f32)], tag: u8| {
            let mut pos_rank = 0usize;
            for &(slot, sc) in ranked {
                let rrf = if sc > 0.0 {
                    let r = RRF_K / (RRF_K + pos_rank as f32);
                    pos_rank += 1;
                    r
                } else {
                    0.0
                };
                entries.push((slot, tag, rrf));
            }
        };
        push_rrf(&sem_ranked, 0);
        push_rrf(&lex_ranked, 1);
        push_rrf(&graph_ranked, 2);

        entries.sort_unstable_by_key(|x| x.0);

        // Collapse duplicate slots and compute temporal decay in one linear scan.
        let mut merged: Vec<(usize, f32, f32, f32, f32)> = Vec::with_capacity(entries.len());
        let mut max_temp = 0.0f32;
        let mut idx = 0usize;
        while idx < entries.len() {
            let slot = entries[idx].0;
            let mut s_sem = 0.0f32;
            let mut s_lex = 0.0f32;
            let mut s_graph = 0.0f32;
            while idx < entries.len() && entries[idx].0 == slot {
                match entries[idx].1 {
                    0 => s_sem = s_sem.max(entries[idx].2),
                    1 => s_lex = s_lex.max(entries[idx].2),
                    _ => s_graph = s_graph.max(entries[idx].2),
                }
                idx += 1;
            }
            let decayed = if weights.temporal != 0.0 {
                let m = &self.slots[slot];
                let dt = (now_t - m.t0).max(0.0);
                let d = (m.s0 * (-m.lambda * dt).exp()) as f32;
                if d > max_temp {
                    max_temp = d;
                }
                d
            } else {
                0.0
            };
            merged.push((slot, s_sem, s_lex, s_graph, decayed));
        }

        // Fuse normalized scores + apply knowledge-update superseding penalty.
        let mut out: Vec<CognitiveHit> = Vec::with_capacity(merged.len());
        for (slot, s_sem, s_lex, s_graph, decayed) in merged {
            let m = &self.slots[slot];
            let s_temp = if max_temp > 0.0 {
                decayed / max_temp
            } else {
                0.0
            };
            let mut total = weights.semantic * s_sem
                + weights.lexical * s_lex
                + weights.graph * s_graph
                + weights.temporal * s_temp;

            let superseded = self.superseded_under(slot, &tt);
            if superseded {
                total *= weights.supersede_penalty;
            }

            out.push(CognitiveHit {
                memory_id: m.memory_id,
                score: total,
                semantic_score: s_sem,
                lexical_score: s_lex,
                graph_score: s_graph,
                temporal_score: s_temp,
                superseded,
            });
        }

        out.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.memory_id.0.cmp(&b.memory_id.0))
        });
        out.truncate(k);
        (out, max_cosine)
    }

    /// Session-aware hybrid cognitive search combining:
    /// 1. Chunk-level hybrid retrieval (`self.search`),
    /// 2. Timestamp-gap temporal session segmentation (`SessionSegmenter::segment`),
    /// 3. Session-level RRF fusion of session BM25 + top-3 chunk reciprocal ranks (`score_sessions_rrf`),
    /// 4. External-boundary partitioning (`partition_by_boundary`), and
    /// 5. Typed budgeted max-coverage prefix + chronological session expansion (`compose_hybrid_result`).
    #[allow(clippy::too_many_arguments)]
    pub fn search_session_hybrid(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        coverage_cfg: &TypedCoverageConfig,
        allow_external: bool,
        gap_secs: f64,
    ) -> Vec<CognitiveHit> {
        if k == 0 || self.slots.is_empty() {
            return Vec::new();
        }

        let cand_k = (k * 8)
            .max(coverage_cfg.pool_size)
            .max(64)
            .min(self.slots.len());
        let chunk_hits = self.search(query_text, query_embedding, now_t, cand_k, weights);

        let mut hit_by_slot: HashMap<usize, CognitiveHit> = HashMap::with_capacity(chunk_hits.len());
        let mut ranked_candidates: Vec<u64> = Vec::with_capacity(chunk_hits.len());
        let mut chunk_rankings: Vec<(u64, usize)> = Vec::with_capacity(chunk_hits.len());
        for (idx, hit) in chunk_hits.into_iter().enumerate() {
            if let Some(&slot) = self.id_to_slot.get(&hit.memory_id) {
                ranked_candidates.push(slot as u64);
                chunk_rankings.push((slot as u64, idx + 1));
                hit_by_slot.insert(slot, hit);
            }
        }

        let mut artifacts: Vec<ArtifactMeta> = Vec::with_capacity(self.slots.len());
        let mut artifacts_map: HashMap<u64, ArtifactMeta> = HashMap::with_capacity(self.slots.len());
        for (slot, meta) in self.slots.iter().enumerate().filter(|(_, m)| !m.deleted) {
            let art = ArtifactMeta {
                id: slot as u64,
                channel: meta.channel.clone(),
                kind: meta.kind.clone(),
                timestamp_secs: meta.t0,
                is_external: meta.is_external,
                typed_entities: meta.typed_entities.clone(),
            };
            artifacts_map.insert(slot as u64, art.clone());
            artifacts.push(art);
        }

        let units = SessionSegmenter::segment(&artifacts, gap_secs, DEFAULT_BURST_KINDS);
        let art_to_unit = SessionSegmenter::artifact_to_unit_map(&units);
        let bm25_session_ranks = bm25_score_sessions(query_text, &units, &self.slots);
        let scored_sessions = score_sessions_rrf(
            &bm25_session_ranks,
            &chunk_rankings,
            &art_to_unit,
            DEFAULT_RRF_K,
        );

        let mut session_score_by_unit: HashMap<usize, f32> =
            HashMap::with_capacity(scored_sessions.len());
        let mut ranked_unit_indices: Vec<usize> = Vec::with_capacity(scored_sessions.len());
        for s in &scored_sessions {
            session_score_by_unit.insert(s.unit_idx, s.rrf_score);
            ranked_unit_indices.push(s.unit_idx);
        }

        // When external decoys are disallowed, keep the typed coverage prefix restricted to
        // internal candidates when any exist; compose_hybrid_result also partitions sessions
        // by external_ratio so external sessions only appear after all internal sessions.
        let prefix_candidates: Vec<u64> = if allow_external {
            ranked_candidates
        } else {
            let internal: Vec<u64> = ranked_candidates
                .iter()
                .copied()
                .filter(|&slot_id| !self.slots[slot_id as usize].is_external)
                .collect();
            if internal.is_empty() {
                ranked_candidates
            } else {
                internal
            }
        };

        let composed_slots = compose_hybrid_result(
            &prefix_candidates,
            &artifacts_map,
            &ranked_unit_indices,
            &units,
            DEFAULT_EXTERNAL_THRESHOLD,
            allow_external,
            coverage_cfg,
            k,
        );

        let mut out = Vec::with_capacity(composed_slots.len());
        for slot_u64 in composed_slots {
            let slot = slot_u64 as usize;
            if let Some(hit) = hit_by_slot.get(&slot) {
                out.push(hit.clone());
            } else if let Some(meta) = self.slots.get(slot) {
                let sess_score = art_to_unit
                    .get(&slot_u64)
                    .and_then(|uid| session_score_by_unit.get(uid))
                    .copied()
                    .unwrap_or(0.0);
                out.push(CognitiveHit {
                    memory_id: meta.memory_id,
                    score: sess_score,
                    semantic_score: 0.0,
                    lexical_score: 0.0,
                    graph_score: 0.0,
                    temporal_score: 0.0,
                    superseded: meta.superseded,
                });
            }
        }
        out
    }

    /// Two-stage calibrated abstention search:
    /// - Stage 1 (`OOD-A`): cosine similarity threshold (`max_cosine < cosine_threshold`)
    /// - Stage 2 (`OOD-B`): typed anchor-then-verify constraint checking when `constraint_schema` is set.
    pub fn search_with_abstention(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        cosine_threshold: f32,
    ) -> CognitiveSearchOutcome {
        let (hits, max_cosine) = self.search_time_travel_inner(
            query_text,
            query_embedding,
            now_t,
            k,
            weights,
            TimeTravel::default(),
        );

        match &self.constraint_schema {
            Some(schema) => {
                let sessions = build_anchor_sessions(&self.slots);
                let verifier = AnchorVerifier::new(schema.clone(), sessions);
                let outcome = verifier.verify_default(query_text);
                let decision = cascade_abstain(max_cosine, cosine_threshold, &outcome);
                CognitiveSearchOutcome {
                    hits,
                    max_cosine,
                    decision,
                    verification: Some(outcome),
                }
            }
            None => {
                let decision = if !max_cosine.is_finite() || max_cosine < cosine_threshold {
                    AbstentionDecision::Abstain(Reason::LowSemanticSimilarity)
                } else {
                    AbstentionDecision::Answer
                };
                CognitiveSearchOutcome {
                    hits,
                    max_cosine,
                    decision,
                    verification: None,
                }
            }
        }
    }
}

/// Tokenizes text into lowercase alphanumeric tokens of length >= 2 for session-level BM25.
fn tokenize_session_text(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| tok.chars().count() >= 2)
        .map(str::to_lowercase)
        .collect()
}

/// Pure-`std` Okapi BM25 over segmented [`SessionUnit`] texts.
fn bm25_score_sessions(
    query_text: &str,
    units: &[SessionUnit],
    slots: &[MemMeta],
) -> Vec<(usize, f32)> {
    if query_text.is_empty() || units.is_empty() {
        return Vec::new();
    }
    let query_terms: HashSet<String> = tokenize_session_text(query_text).into_iter().collect();
    if query_terms.is_empty() {
        return Vec::new();
    }

    let n = units.len() as f64;
    let mut doc_tfs: Vec<(usize, HashMap<String, usize>, usize)> = Vec::with_capacity(units.len());
    let mut df: HashMap<String, usize> = HashMap::new();
    let mut total_len = 0usize;

    for (unit_idx, unit) in units.iter().enumerate() {
        let mut tf: HashMap<String, usize> = HashMap::new();
        let mut dl = 0usize;
        for &aid in &unit.artifact_ids {
            if let Some(meta) = slots.get(aid as usize) {
                for tok in tokenize_session_text(&meta.text_raw) {
                    dl += 1;
                    if query_terms.contains(&tok) {
                        *tf.entry(tok).or_insert(0) += 1;
                    }
                }
            }
        }
        total_len += dl;
        for term in tf.keys() {
            *df.entry(term.clone()).or_insert(0) += 1;
        }
        doc_tfs.push((unit_idx, tf, dl));
    }

    let avgdl = (total_len as f64 / n).max(1.0);
    const K1: f64 = 1.2;
    const B: f64 = 0.75;

    let mut scores = Vec::new();
    for (unit_idx, tf, dl) in doc_tfs {
        if tf.is_empty() {
            continue;
        }
        let mut score = 0.0_f64;
        for (term, &freq) in &tf {
            let doc_freq = df.get(term).copied().unwrap_or(0) as f64;
            let idf = ((n - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln().max(0.0);
            let f = freq as f64;
            let denom = f + K1 * (1.0 - B + B * (dl as f64 / avgdl));
            if denom > 0.0 {
                score += idf * (f * (K1 + 1.0)) / denom;
            }
        }
        if score > 0.0 && score.is_finite() {
            scores.push((unit_idx, score as f32));
        }
    }
    scores
}

/// Groups indexed memories into [`AnchorSession`]s by `(channel, 24h-session)` when `channel` is
/// non-empty, or as singleton sessions otherwise.
fn build_anchor_sessions(slots: &[MemMeta]) -> Vec<AnchorSession> {
    let mut by_channel_kind: BTreeMap<(&str, &str), Vec<(usize, &MemMeta)>> = BTreeMap::new();
    let mut singletons: Vec<(usize, &MemMeta)> = Vec::new();

    for (slot, meta) in slots.iter().enumerate().filter(|(_, m)| !m.deleted) {
        if meta.channel.is_empty() {
            singletons.push((slot, meta));
        } else {
            by_channel_kind
                .entry((meta.channel.as_str(), meta.kind.as_str()))
                .or_default()
                .push((slot, meta));
        }
    }

    let mut sessions = Vec::with_capacity(by_channel_kind.len() + singletons.len());

    for ((channel, kind), mut group) in by_channel_kind {
        group.sort_by(|a, b| a.1.t0.total_cmp(&b.1.t0).then_with(|| a.0.cmp(&b.0)));

        let mut start = 0usize;
        let mut burst_idx = 0usize;
        for i in 1..group.len() {
            let delta = group[i].1.t0 - group[i - 1].1.t0;
            if !delta.is_finite() || delta > DEFAULT_SESSION_GAP_SECS {
                sessions.push(build_anchor_session_from_slice(
                    format!("{channel}:{kind}:{burst_idx}"),
                    kind,
                    &group[start..i],
                ));
                burst_idx += 1;
                start = i;
            }
        }
        sessions.push(build_anchor_session_from_slice(
            format!("{channel}:{kind}:{burst_idx}"),
            kind,
            &group[start..],
        ));
    }

    for (_slot, meta) in singletons {
        sessions.push(AnchorSession {
            id: format!("mem:{}", meta.memory_id.0),
            kind: meta.kind.clone(),
            text: meta.text_raw.clone(),
            speakers: meta.speakers.clone(),
            doc_author: None,
        });
    }

    sessions
}

fn build_anchor_session_from_slice(
    id: String,
    kind: &str,
    members: &[(usize, &MemMeta)],
) -> AnchorSession {
    let mut text = String::new();
    let mut speakers = Vec::new();
    for &(_, meta) in members {
        if !meta.text_raw.is_empty() {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&meta.text_raw);
        }
        speakers.extend(meta.speakers.iter().cloned());
    }
    AnchorSession {
        id,
        kind: kind.to_string(),
        text,
        speakers,
        doc_author: None,
    }
}

#[cfg(test)]
mod bitemporal_tests {
    use super::*;

    fn mid(n: u128) -> MemoryId {
        MemoryId(n)
    }

    fn one_hot(i: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; 16];
        v[i % 16] = 1.0;
        v
    }

    /// Visible memory IDs for `query` through `tt`, with their superseded flags.
    fn view(idx: &AgentCognitiveIndex, tt: TimeTravel) -> Vec<(u128, bool)> {
        let mut out: Vec<(u128, bool)> = idx
            .search_time_travel("CEO", &one_hot(0), 1_000.0, 10, HybridWeights::default(), tt)
            .into_iter()
            .map(|h| (h.memory_id.0, h.superseded))
            .collect();
        out.sort();
        out
    }

    /// The CEO chain: Alice (valid 100.., learned 100), Bob (valid 200.., learned 250), and a
    /// late retroactive correction: Carol was actually CEO from 150 (learned 300).
    fn ceo_chain() -> AgentCognitiveIndex {
        let mut idx = AgentCognitiveIndex::new();
        let bt = |vf: f64, tx: f64| Bitemporal { valid_from: vf, valid_to: f64::INFINITY, tx_time: tx };
        idx.insert_bitemporal(mid(1), "Alice is CEO", &one_hot(0), &[], 1e-9, 1.0, 100.0, Some("ceo"), bt(100.0, 100.0));
        idx.insert_bitemporal(mid(2), "Bob is CEO", &one_hot(0), &[], 1e-9, 1.0, 250.0, Some("ceo"), bt(200.0, 250.0));
        idx.insert_bitemporal(mid(3), "Carol is CEO", &one_hot(0), &[], 1e-9, 1.0, 300.0, Some("ceo"), bt(150.0, 300.0));
        idx
    }

    #[test]
    fn default_view_is_latest_validity_latest_knowledge() {
        let idx = ceo_chain();
        assert_eq!(view(&idx, TimeTravel::default()), vec![(1, true), (2, false), (3, true)]);
    }

    #[test]
    fn as_of_valid_returns_the_version_true_at_that_instant() {
        let idx = ceo_chain();
        let at = |v: f64| TimeTravel { as_of_valid: Some(v), ..Default::default() };
        // 120: only Alice had started.
        assert_eq!(view(&idx, at(120.0)), vec![(1, false)]);
        // 170: with full knowledge, the retroactive correction says Carol.
        assert_eq!(view(&idx, at(170.0)), vec![(1, true), (3, false)]);
        // 220: Bob.
        assert_eq!(view(&idx, at(220.0)), vec![(1, true), (2, false), (3, true)]);
    }

    #[test]
    fn as_of_tx_reproduces_what_was_believed_before_later_writes() {
        let idx = ceo_chain();
        let tt = |v: f64, t: f64| TimeTravel { as_of_valid: Some(v), as_of_tx: Some(t), ..Default::default() };
        // At tx 230 nobody had heard of Bob yet: at valid 220 the answer was still Alice.
        assert_eq!(view(&idx, tt(220.0, 230.0)), vec![(1, false)]);
        // At tx 260 Bob was known, the Carol correction was not: valid 170 was believed to be Alice.
        assert_eq!(view(&idx, tt(170.0, 260.0)), vec![(1, false)]);
        // At tx 310 the correction is known: valid 170 is Carol.
        assert_eq!(view(&idx, tt(170.0, 310.0)), vec![(1, true), (3, false)]);
        // Before anything was recorded, nothing is visible.
        assert!(view(&idx, tt(170.0, 50.0)).is_empty());
    }

    #[test]
    fn valid_between_returns_every_version_true_during_the_interval() {
        let idx = ceo_chain();
        let tt = TimeTravel { valid_between: Some((120.0, 180.0)), ..Default::default() };
        // Alice (100..) and Carol (150..) were both true at some point in [120, 180]; Bob was not.
        assert_eq!(view(&idx, tt), vec![(1, false), (3, false)]);
    }

    #[test]
    fn explicit_valid_to_expires_a_fact() {
        let mut idx = AgentCognitiveIndex::new();
        let bt = Bitemporal { valid_from: 10.0, valid_to: 50.0, tx_time: 10.0 };
        idx.insert_bitemporal(mid(9), "CEO promo code", &one_hot(0), &[], 1e-9, 1.0, 10.0, None, bt);
        let at = |v: f64| TimeTravel { as_of_valid: Some(v), ..Default::default() };
        assert_eq!(view(&idx, at(49.0)), vec![(9, false)]);
        assert!(view(&idx, at(50.0)).is_empty(), "valid_to is exclusive");
    }

    #[test]
    fn insertion_order_does_not_change_the_default_view() {
        // Same chain inserted out of order must resolve identically (replay can reorder).
        let mut idx = AgentCognitiveIndex::new();
        let bt = |vf: f64, tx: f64| Bitemporal { valid_from: vf, valid_to: f64::INFINITY, tx_time: tx };
        idx.insert_bitemporal(mid(2), "Bob is CEO", &one_hot(0), &[], 1e-9, 1.0, 250.0, Some("ceo"), bt(200.0, 250.0));
        idx.insert_bitemporal(mid(1), "Alice is CEO", &one_hot(0), &[], 1e-9, 1.0, 100.0, Some("ceo"), bt(100.0, 100.0));
        idx.insert_bitemporal(mid(3), "Carol is CEO", &one_hot(0), &[], 1e-9, 1.0, 300.0, Some("ceo"), bt(150.0, 300.0));
        assert_eq!(view(&idx, TimeTravel::default()), vec![(1, true), (2, false), (3, true)]);
    }

    #[test]
    fn record_roundtrips_and_v1_records_still_decode() {
        let rec = CognitiveRecord {
            agent_id: 4,
            memory_id: mid(77),
            lambda: 1e-6,
            s0: 2.0,
            t0: 123.0,
            fact_key: Some("ceo".into()),
            entities: vec!["Alice".into()],
            embedding: vec![0.25, -1.5],
            bitemporal: Bitemporal { valid_from: 100.0, valid_to: f64::INFINITY, tx_time: 130.0 },
        };
        let bytes = rec.encode();
        let back = CognitiveRecord::decode(&bytes).unwrap();
        assert_eq!(back.bitemporal, rec.bitemporal);
        assert_eq!(back.embedding, rec.embedding);
        // A KCG1 record is the same layout without the 24-byte trailer.
        let mut v1 = bytes[..bytes.len() - 24].to_vec();
        v1[0..4].copy_from_slice(b"KCG1");
        let old = CognitiveRecord::decode(&v1).unwrap();
        assert_eq!(old.bitemporal, Bitemporal::point(123.0));
        // A truncated KCG2 trailer must be rejected, not misread.
        assert!(CognitiveRecord::decode(&bytes[..bytes.len() - 5]).is_none());
    }

    #[test]
    fn f16_codec_matches_reference_within_half_ulp() {
        use crate::simd::vector::{f16_bits_to_f32_scalar, f32_to_f16_bits_scalar};
        for &x in &[0.0f32, -0.0, 1.0, -2.5, 0.1, 1e-3, 6.1e-5, 1e-7, 65504.0, -0.333_333_34] {
            let y = f16_bits_to_f32_scalar(f32_to_f16_bits_scalar(x));
            let tol = (x.abs() * 4.9e-4).max(6e-8);
            assert!((x - y).abs() <= tol, "{x} -> {y}");
        }
        assert!(f16_bits_to_f32_scalar(f32_to_f16_bits_scalar(1e9)).is_infinite());
        assert!(f16_bits_to_f32_scalar(f32_to_f16_bits_scalar(f32::NAN)).is_nan());
    }

    #[test]
    fn exact_rerank_recovers_true_neighbours_on_anisotropic_vectors() {
        // Embedding-like geometry: a large shared mean direction plus small per-doc variation,
        // the regime where 2-bit scan-only ranking collapses.
        let (n, d) = (1500usize, 96usize);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
        };
        let mean: Vec<f32> = (0..d).map(|_| rnd()).collect();
        let mut docs = Vec::with_capacity(n);
        let mut idx = AgentCognitiveIndex::new();
        for i in 0..n {
            let mut v: Vec<f32> = mean.iter().map(|&m| m + 0.35 * rnd()).collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            idx.insert(mid(i as u128), "", &v, &[], 1e-9, 1.0, 1.0, None);
            docs.push(v);
        }
        let w = HybridWeights { semantic: 1.0, lexical: 0.0, graph: 0.0, temporal: 0.0, ..Default::default() };
        let (mut hit, mut total) = (0usize, 0usize);
        for _ in 0..60 {
            let q = &docs[(rnd().abs() * (n - 1) as f32) as usize];
            let qn: Vec<f32> = q.iter().map(|&x| x + 0.05 * rnd()).collect();
            let mut exact: Vec<(usize, f32)> =
                docs.iter().enumerate().map(|(i, v)| (i, v.iter().zip(&qn).map(|(a, b)| a * b).sum())).collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let truth: std::collections::HashSet<u128> = exact[..5].iter().map(|e| e.0 as u128).collect();
            let got = idx.search("", &qn, 1.0, 5, w);
            hit += got.iter().filter(|h| truth.contains(&h.memory_id.0)).count();
            total += 5;
        }
        let recall = hit as f64 / total as f64;
        assert!(recall >= 0.98, "Rec@5 with exact rerank = {recall:.3}");
    }

    #[test]
    fn time_travel_ppr_blocks_future_bridge_causality_leak() {
        let mut idx = AgentCognitiveIndex::new();
        let t1 = 100.0;
        let t2 = 200.0;

        // At T1, Fact A (Alpha, Bridge) and Fact C (Gamma) are completely disconnected.
        idx.insert_bitemporal(
            mid(1),
            "Alpha links to Bridge",
            &[],
            &["Alpha", "Bridge"],
            1e-9,
            1.0,
            t1,
            None,
            Bitemporal::point(t1),
        );
        idx.insert_bitemporal(
            mid(3),
            "Gamma isolated target",
            &[],
            &["Gamma"],
            1e-9,
            1.0,
            t1,
            None,
            Bitemporal::point(t1),
        );
        // At T2 > T1, Bridge Fact B (Bridge, Gamma) connects A -> Bridge -> B -> Gamma -> C.
        idx.insert_bitemporal(
            mid(2),
            "Bridge connects to Gamma",
            &[],
            &["Bridge", "Gamma"],
            1e-9,
            1.0,
            t2,
            None,
            Bitemporal::point(t2),
        );
        idx.seal();

        let weights = HybridWeights {
            semantic: 0.0,
            lexical: 0.0,
            graph: 1.0,
            temporal: 0.0,
            ..Default::default()
        };

        // Historical query as_of_tx = T1: Fact B does not exist yet, so Fact C MUST receive
        // strictly 0.0 PPR mass (zero future-information causality leak).
        let hits_t1 = idx.search_time_travel(
            "Alpha",
            &[],
            t2,
            10,
            weights,
            TimeTravel {
                as_of_tx: Some(t1),
                ..Default::default()
            },
        );
        let graph_score_of = |hits: &[CognitiveHit], id: u128| -> f32 {
            hits.iter()
                .find(|h| h.memory_id == mid(id))
                .map(|h| h.graph_score)
                .unwrap_or(0.0)
        };

        assert!(
            graph_score_of(&hits_t1, 1) > 0.0,
            "Fact A must receive positive PPR mass at T1: {hits_t1:?}"
        );
        assert_eq!(
            graph_score_of(&hits_t1, 2),
            0.0,
            "Future Fact B must not appear at T1: {hits_t1:?}"
        );
        assert_eq!(
            graph_score_of(&hits_t1, 3),
            0.0,
            "Fact C must receive strictly 0.0 PPR mass at T1 (causality leak detected!): {hits_t1:?}"
        );

        // Query as_of_tx = T2: Fact B is now visible and bridges PPR mass to Fact C.
        let hits_t2 = idx.search_time_travel(
            "Alpha",
            &[],
            t2,
            10,
            weights,
            TimeTravel {
                as_of_tx: Some(t2),
                ..Default::default()
            },
        );
        assert!(
            graph_score_of(&hits_t2, 2) > 0.0,
            "Bridge Fact B must receive positive PPR mass at T2: {hits_t2:?}"
        );
        assert!(
            graph_score_of(&hits_t2, 3) > 0.0,
            "Fact C must receive positive PPR mass at T2 via Fact B: {hits_t2:?}"
        );
    }

    #[test]
    fn time_travel_ppr_respects_fact_key_supersession() {
        let mut idx = AgentCognitiveIndex::new();
        let t1 = 100.0;
        let t2 = 200.0;

        idx.insert_bitemporal(
            mid(1),
            "Alpha hub Bridge",
            &[],
            &["Alpha", "Bridge"],
            1e-9,
            1.0,
            t1,
            None,
            Bitemporal::point(t1),
        );
        idx.insert_bitemporal(
            mid(3),
            "Gamma target",
            &[],
            &["Gamma"],
            1e-9,
            1.0,
            t1,
            None,
            Bitemporal::point(t1),
        );
        idx.insert_bitemporal(
            mid(4),
            "Delta target",
            &[],
            &["Delta"],
            1e-9,
            1.0,
            t1,
            None,
            Bitemporal::point(t1),
        );
        // Version 1 of "route" at T1: Bridge -> Gamma
        idx.insert_bitemporal(
            mid(10),
            "Bridge routes to Gamma",
            &[],
            &["Bridge", "Gamma"],
            1e-9,
            1.0,
            t1,
            Some("route"),
            Bitemporal::point(t1),
        );
        // Version 2 of "route" at T2: Bridge -> Delta (supersedes Version 1!)
        idx.insert_bitemporal(
            mid(11),
            "Bridge routes to Delta",
            &[],
            &["Bridge", "Delta"],
            1e-9,
            1.0,
            t2,
            Some("route"),
            Bitemporal::point(t2),
        );
        idx.seal();

        let weights = HybridWeights {
            semantic: 0.0,
            lexical: 0.0,
            graph: 1.0,
            temporal: 0.0,
            ..Default::default()
        };
        let graph_score_of = |hits: &[CognitiveHit], id: u128| -> f32 {
            hits.iter()
                .find(|h| h.memory_id == mid(id))
                .map(|h| h.graph_score)
                .unwrap_or(0.0)
        };

        // At T1: Version 1 (Bridge -> Gamma) is active, so Gamma is reachable and Delta is NOT.
        let hits_t1 = idx.search_time_travel(
            "Alpha",
            &[],
            t2,
            10,
            weights,
            TimeTravel {
                as_of_tx: Some(t1),
                ..Default::default()
            },
        );
        assert!(graph_score_of(&hits_t1, 3) > 0.0, "Gamma must be reachable at T1");
        assert_eq!(graph_score_of(&hits_t1, 4), 0.0, "Delta must NOT be reachable at T1");

        // At T2: Version 1 is superseded by Version 2 (Bridge -> Delta), so Delta is reachable
        // and superseded Version 1 can no longer bridge PPR mass to Gamma.
        let hits_t2 = idx.search_time_travel(
            "Alpha",
            &[],
            t2,
            10,
            weights,
            TimeTravel {
                as_of_tx: Some(t2),
                ..Default::default()
            },
        );
        assert!(graph_score_of(&hits_t2, 4) > 0.0, "Delta must be reachable at T2");
        assert_eq!(
            graph_score_of(&hits_t2, 3),
            0.0,
            "Superseded Version 1 must not bridge PPR mass to Gamma at T2"
        );
    }
}
