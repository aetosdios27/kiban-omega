//! Phase V3 — Unified Per-Agent Cognitive Memory Index & Hybrid Retrieval Fusion.
//!
//! Combines all Kiban-Ω cognitive retrieval engines behind one crash-safe facade:
//! - **V1 TurboQuant** (online 2-bit centered block-quantized vector search + `f16` exact rerank)
//! - **V2.1 Seismic** (BM25 text search)
//! - **V2.2 HippoRAG-2** (ICML '25 sparse Personalized PageRank for multi-hop recall)
//! - **Tropical Multi-`λ` Decay** (heterogeneous per-memory exponential decay)
//! - **Knowledge-Update Superseding** (`fact_key` demotion of outdated facts)
//! - **Calibrated Abstention** (score-floor gating for unanswerable queries)
//! - **Bitemporal Memory** (valid time × transaction time; time-travel queries on both axes)
//! - **Exact Rerank** (f16 full-precision rescoring of quantized semantic candidates)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, RwLock};

use crate::manifold::MemoryId;
use crate::manifold::scratch::{Rows, Scratch, Text};
use crate::simd::vector::{
    batch_dot_f16_f32_contiguous, dot_and_norm_sq_f16_f32, dot_f32,
    f16_to_f32_slice, f32_to_f16_slice,
};
use crate::retrieval::{
    AbstentionDecision, AnchorSession, AnchorVerifier, ArtifactMeta, ConstraintSchema,
    FeedbackReceipt, HippoRagGraph, KernelFeedbackMemory, Reason, SeismicIndex, SessionSegmenter,
    SessionUnit, TypedCoverageConfig, VerificationOutcome, cascade_abstain, extract_entities,
    score_sessions_rrf,
    scope::{Crowd, Scopes},
    names::Numbers,
    seismic::FxBuildHasher,
    session_burst::{
        DEFAULT_BURST_KINDS, DEFAULT_EXTERNAL_THRESHOLD, DEFAULT_RRF_K, DEFAULT_SESSION_GAP_SECS,
        compose_hybrid_result_cached,
    },
};
use crate::security::provenance::{PROVENANCE_TAG, Provenance, TrustTier};
use crate::vector::live_cones::{LiveCones, Regroup};
use crate::vector::{TurboQuantConfig, TurboQuantIndex};

/// Reserved ordered-key prefix used to persist cognitive metadata through the Light-Cone WAL.
pub const COGNITIVE_WAL_PREFIX: &[u8] = b"\x00cog:";
const COG_MAGIC_V1: &[u8; 4] = b"KCG1";
const COG_MAGIC: &[u8; 4] = b"KCG2";
/// Starts what follows a record whose embedding is also a tangent vector in hyperbolic space: this,
/// and the abstraction radius in `f32`, NaN for the length of the vector. Version 0.2.0 does not read
/// that far, so it opens such records as ordinary ones.
const HYPERBOLIC_TAG: &[u8; 4] = b"HYP1";
/// Starts what comes last in the record of a memory with a scope: this, and the length and the name.
const SCOPE_TAG: &[u8; 4] = b"KSC1";
/// `Some` for a memory that is in the hyperbolic index as well, with its abstraction radius if that is
/// not the length of the embedding.
pub(crate) type HyperbolicRadius = Option<Option<f32>>;

/// What the record of a memory may hold besides a [`CognitiveRecord`].
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Extras {
    pub(crate) hyperbolic: HyperbolicRadius,
    /// Empty for none.
    pub(crate) scope: String,
    /// Optional `KPR1` cryptographic provenance commitment.
    pub(crate) provenance: Option<Provenance>,
}

impl Extras {
    /// Bytes they add to a record.
    pub(crate) fn len(&self) -> usize {
        let scope = if self.scope.is_empty() { 0 } else { SCOPE_TAG.len() + 2 + self.scope.len() };
        let hyp = if self.hyperbolic.is_some() { HYPERBOLIC_TAG.len() + 4 } else { 0 };
        let prov = self.provenance.as_ref().map_or(0, Provenance::wire_len);
        scope + hyp + prov
    }
}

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

    /// Whether this was recorded before it is true: "from Monday on, ...".
    fn is_ahead(&self) -> bool {
        self.valid_from > self.tx_time
    }

    /// Whether this version of a fact has replaced the older ones at `now`. One that has ended
    /// gives way to them again, and one recorded ahead of time waits for its start.
    fn stands(&self, now: f64) -> bool {
        now < self.valid_to && !(self.is_ahead() && now < self.valid_from)
    }
}

/// Time-travel filter for cognitive search. All `None` = current knowledge, current validity:
/// a memory whose `valid_to` has passed is not found. One that is yet to become true is.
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

    /// Whether a memory with these times is part of the world as seen through this.
    #[inline]
    fn sees(&self, bt: &Bitemporal) -> bool {
        self.knows(bt)
            && self.valid_between.is_none_or(|(a, b)| {
                a <= b && bt.valid_from < bt.valid_to && bt.valid_from <= b && bt.valid_to > a
            })
    }

    /// Whether a version of a fact with these times replaces the older ones.
    #[inline]
    fn knows(&self, bt: &Bitemporal) -> bool {
        !self.as_of_tx.is_some_and(|t| bt.tx_time > t)
            && self.as_of_valid.is_none_or(|at| bt.valid_from <= at && at < bt.valid_to)
            && !self.valid_between.is_some_and(|(_, b)| bt.valid_from > b)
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

/// One change of a fact, returned by [`AgentCognitiveIndex::search_changes`] /
/// [`KibanOmega::search_cognitive_changes`](crate::db::KibanOmega::search_cognitive_changes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CognitiveChange {
    /// The version of the fact that was replaced, and the next one.
    pub before: MemoryId,
    pub after: MemoryId,
    /// When the new version starts to be true (its `valid_from`).
    pub changed_at: f64,
    /// How far apart the embeddings of the two are, both scaled to length 1: near 0 for the same
    /// fact in other words, up to 2. `None` if one of them has no embedding.
    pub drift: Option<f32>,
    pub score: f32,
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

    /// The agent in a key made by [`Self::wal_key_of`].
    pub(crate) fn agent_of_wal_key(key: &[u8]) -> Option<u32> {
        let agent = key.strip_prefix(COGNITIVE_WAL_PREFIX)?.first_chunk()?;
        Some(u32::from_be_bytes(*agent))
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
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `f32` has no invalid bit patterns and matches little-endian wire layout.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    self.embedding.as_ptr().cast::<u8>(),
                    self.embedding.len() * std::mem::size_of::<f32>(),
                )
            };
            out.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        for &v in &self.embedding {
            out.extend_from_slice(&v.to_le_bytes());
        }
        // KCG2 trailer: bitemporal coordinates.
        out.extend_from_slice(&self.bitemporal.valid_from.to_le_bytes());
        out.extend_from_slice(&self.bitemporal.valid_to.to_le_bytes());
        out.extend_from_slice(&self.bitemporal.tx_time.to_le_bytes());
        out
    }

    /// [`Self::encode`], followed by the extras. The scope must fit in 64 KiB.
    pub(crate) fn encode_with(&self, extras: &Extras) -> Vec<u8> {
        let mut out = self.encode();
        if let Some(radius) = extras.hyperbolic {
            out.extend_from_slice(HYPERBOLIC_TAG);
            out.extend_from_slice(&radius.unwrap_or(f32::NAN).to_le_bytes());
        }
        if !extras.scope.is_empty() {
            out.extend_from_slice(SCOPE_TAG);
            out.extend_from_slice(&(extras.scope.len() as u16).to_le_bytes());
            out.extend_from_slice(extras.scope.as_bytes());
        }
        if let Some(prov) = &extras.provenance {
            prov.encode_into(&mut out);
        }
        out
    }

    /// Decodes a cognitive sidecar record from bytes written by [`Self::encode`].
    pub fn decode(data: &[u8]) -> Option<Self> {
        Self::decode_with(data).map(|(rec, _)| rec)
    }

    /// The same for [`Self::encode_with`].
    pub(crate) fn decode_with(data: &[u8]) -> Option<(Self, Extras)> {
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
        let remaining = data.len().saturating_sub(off);
        let mut entities = Vec::with_capacity(num_ents.min(remaining / 2));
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
        let emb_bytes = dim * 4;
        if off + emb_bytes > data.len() {
            return None;
        }
        #[cfg(target_endian = "little")]
        let embedding = {
            let mut v = vec![0.0f32; dim];
            // SAFETY: `v` has `dim * 4` writable bytes and `data[off..off + emb_bytes]` is valid,
            // non-overlapping, and matches little-endian `f32` wire layout.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().add(off),
                    v.as_mut_ptr().cast::<u8>(),
                    emb_bytes,
                );
            }
            off += emb_bytes;
            v
        };
        #[cfg(not(target_endian = "little"))]
        let embedding = {
            let mut v = Vec::with_capacity(dim);
            for _ in 0..dim {
                v.push(f32::from_le_bytes(data[off..off + 4].try_into().ok()?));
                off += 4;
            }
            v
        };
        let bitemporal = if v2 {
            if off + 24 > data.len() {
                return None;
            }
            let rd = |o: usize| f64::from_le_bytes(data[o..o + 8].try_into().unwrap());
            off += 24;
            Bitemporal { valid_from: rd(off - 24), valid_to: rd(off - 16), tx_time: rd(off - 8) }
        } else {
            Bitemporal::point(t0)
        };

        let mut extras = Extras::default();
        let mut rest = if v2 { &data[off..] } else { &[] };
        if let Some(radius) = rest.strip_prefix(HYPERBOLIC_TAG) {
            let (radius, after) = radius.split_first_chunk()?;
            extras.hyperbolic = Some(Some(f32::from_le_bytes(*radius)).filter(|r| !r.is_nan()));
            rest = after;
        }
        if let Some(scope) = rest.strip_prefix(SCOPE_TAG) {
            let (len, after_len) = scope.split_first_chunk()?;
            let len = u16::from_le_bytes(*len) as usize;
            if after_len.len() < len {
                return None;
            }
            let (name, after) = after_len.split_at(len);
            extras.scope = String::from_utf8(name.to_vec()).ok()?;
            rest = after;
        }
        if let Some(prov_body) = rest.strip_prefix(PROVENANCE_TAG) {
            let (prov, after) = Provenance::decode_body(prov_body)?;
            extras.provenance = Some(prov);
            rest = after;
        }
        let _ = rest;

        let rec = Self {
            agent_id,
            memory_id: MemoryId(mem_raw),
            lambda,
            s0,
            t0,
            fact_key,
            entities,
            embedding,
            bitemporal,
        };
        Some((rec, extras))
    }
}

#[derive(Clone, Debug)]
struct MemMeta {
    memory_id: MemoryId,
    lambda: f64,
    s0: f64,
    t0: f64,
    /// Raw text retained for session-level BM25 and anchor-then-verify constraint checks.
    text_raw: Text,
    /// `None` for a memory without any of it, as most are.
    context: Option<Box<Context>>,
    /// Which key the record of this memory is under.
    revision: u32,
    /// Deleted. The slot stays, emptied, because slots are positions.
    deleted: bool,
}

/// What only some memories come with.
#[derive(Clone, Debug, Default, PartialEq)]
struct Context {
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
    /// Optional `KPR1` cryptographic provenance record for `kiban why` / `blame_memory`.
    provenance: Option<Provenance>,
    /// Trust tier of this memory. Untagged memories default to trusted.
    trust: TrustTier,
}

impl Context {
    fn boxed(self) -> Option<Box<Self>> {
        (self != Self::default()).then(|| Box::new(self))
    }
}

/// A memory without a [`Context`] reads like one with an empty one.
impl std::ops::Deref for MemMeta {
    type Target = Context;

    #[inline]
    fn deref(&self) -> &Context {
        static NONE: std::sync::LazyLock<Context> = std::sync::LazyLock::new(Context::default);
        self.context.as_deref().unwrap_or_else(|| &NONE)
    }
}

impl MemMeta {
    /// A session with only this memory in it.
    fn anchor_session(&self, id: String) -> AnchorSession {
        AnchorSession {
            id,
            kind: self.kind.clone(),
            text: self.text_raw.get().into_owned(),
            speakers: self.speakers.clone(),
            doc_author: None,
        }
    }
}

/// When a memory holds and which versions of the same fact are next to it. Kept apart from the rest
/// of the memory, because a search may have to look at this for all of them.
#[derive(Clone, Copy, Debug)]
struct Version {
    bt: Bitemporal,
    /// The slot of the next newer version, or `NONE`. The newest is the current one, and all others
    /// are superseded unless a search looks at the past.
    newer: u32,
    older: u32,
}

const NONE: u32 = u32::MAX;

/// Normalizes a fact key the same way on insert, lookup, and supersession.
fn normalize_fact_key(fact_key: Option<&str>) -> Option<String> {
    fact_key
        .map(|fk| fk.trim().to_lowercase())
        .filter(|k| !k.is_empty())
}

/// Normalizes a scope the same way [`Scopes::set`] does.
fn normalize_scope(scope: &str) -> String {
    scope.trim().to_lowercase()
}

/// How much the distance between two versions of a fact counts among its changes, as a power. A
/// fact in other words moves its embedding about half as far as a new fact does. This only lowers
/// the score of small moves: a fixed limit would depend on the embedding model.
const DRIFT_POWER: f32 = 0.25;

/// Total order of fact versions: later valid_from wins, then later tx_time, then later insert.
fn is_newer(versions: &[Version], a: u32, b: u32) -> bool {
    let (x, y) = (&versions[a as usize].bt, &versions[b as usize].bt);
    x.valid_from
        .total_cmp(&y.valid_from)
        .then_with(|| x.tx_time.total_cmp(&y.tx_time))
        .then(a.cmp(&b))
        .is_gt()
}

/// Per-agent hybrid cognitive index (2-bit TurboQuant + Seismic + HippoRAG-2 PPR + Decay +
/// bitemporal fact versioning + f16 exact rerank + gated kernel online feedback +
/// session-burst retrieval + typed anchor-then-verify abstention).
pub struct AgentCognitiveIndex {
    /// Around the mean of the embeddings: models put most of every vector's mass on one shared
    /// direction, and without it the 2-bit budget is spent on the part that tells them apart.
    vector: Option<TurboQuantIndex>,
    seismic: SeismicIndex,
    graph: HippoRagGraph,
    slots: Vec<MemMeta>,
    versions: Vec<Version>,
    /// The project each memory was stored under, if any.
    scopes: Scopes,
    /// Which embeddings are close to each other. Only kept once there are scopes.
    crowd: Option<Crowd>,
    /// The slots of the memories by their ids: see [`Self::slot_of`].
    by_id: Numbers,
    /// Memories that are not deleted.
    live: usize,
    /// The slot of the newest version of every `(scope, fact_key)` pair.
    facts: HashMap<(String, String), u32>,
    /// f16 copies of the embeddings for exact rescoring of quantized candidates.
    exact: Rows,
    exact_dim: usize,
    exact_off: Vec<u32>,
    /// Number of live slots currently holding an f16 embedding (`exact_off[slot] != u32::MAX`).
    exact_live_count: usize,
    /// The sum of those embeddings, and that of their squared lengths.
    exact_sum: Vec<f64>,
    exact_squares: f64,
    /// `true` iff every slot `0..slots.len()` is non-deleted and stored contiguously at
    /// `exact_off[slot] == slot as u32` (enables zero-gather contiguous SIMD exact scan).
    exact_contiguous: bool,
    /// When the first of the memories with an end stops being true.
    first_end: f64,
    /// The memories with an end, and those recorded ahead of time.
    dated: Vec<u32>,
    /// When the last of the memories recorded ahead of time starts to be true.
    last_start: f64,
    /// Commutative set-union online query-warp feedback memory (zero-rebuild adaptation).
    feedback_memory: KernelFeedbackMemory,
    /// Monotonic logical sequence number for recorded feedback receipts.
    feedback_lsn: u64,
    /// Optional workspace constraint schema for Stage-2 (`OOD-B`) anchor-then-verify abstention.
    constraint_schema: Option<ConstraintSchema>,
    /// Cached Stage-2 [`AnchorVerifier`] maintained incrementally on in-order inserts.
    anchor_cache: RwLock<AnchorCacheSlot>,
    /// Cached session segmentation, BM25 postings, and entity DFs for [`Self::search_session_hybrid`],
    /// maintained incrementally on in-order inserts.
    session_cache: RwLock<SessionCacheSlot>,
    /// Opt-in Lorentz-Hyperbolic (`H^d`) hierarchical memory index (lazily initialized on first use).
    hyperbolic: Option<LiveCones>,
    /// Latest provenance commitment per `branch_id` for automatic tamper-evident hash chaining.
    last_provenance: HashMap<u64, [u8; 32]>,
}

struct SessionCacheSlot {
    dirty: bool,
    cache: Option<Arc<SessionCache>>,
}

struct AnchorCacheSlot {
    dirty: bool,
    cache: Option<Arc<AnchorCache>>,
}

/// Cached Stage-2 [`AnchorVerifier`] together with the tail session per `(channel, kind)` for
/// O(1) incremental updates on in-order inserts.
struct AnchorCache {
    verifier: AnchorVerifier,
    /// `(channel, kind)` -> `(session_idx, last_t0, next_burst_idx)`.
    last_by_channel_kind: HashMap<(String, String), (usize, f64, usize)>,
}

impl AnchorCache {
    fn build(schema: ConstraintSchema, slots: &[MemMeta]) -> Self {
        let (sessions, last_by_channel_kind) = build_anchor_sessions(slots);
        Self {
            verifier: AnchorVerifier::new(schema, sessions),
            last_by_channel_kind,
        }
    }

    /// Incrementally applies a newly inserted memory at `meta`. Returns `false` if the insert is
    /// out of timestamp order for an existing `(channel, kind)`, signalling a lazy rebuild.
    fn try_insert(&mut self, meta: &MemMeta) -> bool {
        if meta.channel.is_empty() {
            self.verifier.push_session(meta.anchor_session(format!("mem:{}", meta.memory_id.0)));
            return true;
        }
        let key = (meta.channel.clone(), meta.kind.clone());
        if let Some((sess_idx, last_t0, next_burst)) = self.last_by_channel_kind.get_mut(&key) {
            if meta.t0.total_cmp(last_t0).is_lt() {
                return false;
            }
            let delta = meta.t0 - *last_t0;
            if delta.is_finite() && delta <= DEFAULT_SESSION_GAP_SECS {
                self.verifier
                    .append_to_session(*sess_idx, &meta.text_raw.get(), &meta.speakers);
                *last_t0 = meta.t0;
            } else {
                let burst_idx = *next_burst;
                let new_idx = self.verifier.push_session(meta.anchor_session(format!("{}:{}:{burst_idx}", meta.channel, meta.kind)));
                *sess_idx = new_idx;
                *last_t0 = meta.t0;
                *next_burst = burst_idx + 1;
            }
        } else {
            let new_idx = self.verifier.push_session(meta.anchor_session(format!("{}:{}:0", meta.channel, meta.kind)));
            self.last_by_channel_kind.insert(key, (new_idx, meta.t0, 1));
        }
        true
    }
}

/// Cached corpus-wide structures for [`AgentCognitiveIndex::search_session_hybrid`], updated
/// incrementally on in-order inserts and rebuilt lazily after deletes, context edits, or
/// out-of-order timestamps.
struct SessionCache {
    effective_gap: f64,
    live_count: usize,
    total_len: usize,
    units: Vec<SessionUnit>,
    /// Number of external artifacts in each unit (parallel to `units`).
    unit_ext_count: Vec<usize>,
    /// Chronologically last burst unit index for each burst-eligible channel.
    last_burst_by_channel: HashMap<String, usize>,
    art_to_unit: HashMap<u64, usize>,
    avgdl: f64,
    unit_dl: Vec<usize>,
    /// Lowercased session token -> sorted `(unit_idx, term_freq)` postings for exact Okapi BM25.
    postings: HashMap<String, Vec<(usize, u32)>>,
    /// Per-entity-type document frequencies across live memories.
    entity_df_by_type: HashMap<String, HashMap<String, usize>>,
    /// Untyped union document frequencies across live memories.
    entity_df_all: HashMap<String, usize>,
}

/// Counts a memory once for each of its entities, per entity type and over all types.
fn count_entities(
    typed_entities: &HashMap<String, Vec<String>>,
    by_type: &mut HashMap<String, HashMap<String, usize>>,
    all: &mut HashMap<String, usize>,
) {
    let mut seen_all: HashSet<&str> = HashSet::new();
    let mut seen_ty: HashSet<&str> = HashSet::new();
    for (ty, vals) in typed_entities {
        seen_ty.clear();
        let df_map = by_type.entry(ty.clone()).or_default();
        for v in vals {
            if seen_ty.insert(v.as_str()) {
                *df_map.entry(v.clone()).or_insert(0) += 1;
            }
            if seen_all.insert(v.as_str()) {
                *all.entry(v.clone()).or_insert(0) += 1;
            }
        }
    }
}

impl SessionCache {
    fn build(slots: &[MemMeta], effective_gap: f64) -> Self {
        let mut artifacts: Vec<ArtifactMeta> = Vec::with_capacity(slots.len());
        let mut entity_df_by_type: HashMap<String, HashMap<String, usize>> = HashMap::new();
        let mut entity_df_all: HashMap<String, usize> = HashMap::new();

        for (slot, meta) in slots.iter().enumerate().filter(|(_, m)| !m.deleted) {
            artifacts.push(ArtifactMeta {
                id: slot as u64,
                channel: meta.channel.clone(),
                kind: meta.kind.clone(),
                timestamp_secs: meta.t0,
                is_external: meta.is_external,
                typed_entities: HashMap::new(),
            });
            count_entities(&meta.typed_entities, &mut entity_df_by_type, &mut entity_df_all);
        }

        let live_count = artifacts.len();
        let units = SessionSegmenter::segment(&artifacts, effective_gap, DEFAULT_BURST_KINDS);
        let art_to_unit = SessionSegmenter::artifact_to_unit_map(&units);

        let mut unit_ext_count: Vec<usize> = Vec::with_capacity(units.len());
        let mut last_burst_by_channel: HashMap<String, usize> = HashMap::new();
        let mut unit_dl: Vec<usize> = Vec::with_capacity(units.len());
        let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        let mut total_len = 0usize;
        let mut unit_tf: HashMap<String, u32> = HashMap::new();

        for (unit_idx, unit) in units.iter().enumerate() {
            if unit.is_burst {
                last_burst_by_channel.insert(unit.channel.clone(), unit_idx);
            }
            unit_tf.clear();
            let mut dl = 0usize;
            let mut ext_count = 0usize;
            for &aid in &unit.artifact_ids {
                if let Some(meta) = slots.get(aid as usize) {
                    if meta.is_external {
                        ext_count += 1;
                    }
                    for tok in tokenize_session_text(&meta.text_raw.get()) {
                        dl += 1;
                        *unit_tf.entry(tok).or_insert(0) += 1;
                    }
                }
            }
            unit_ext_count.push(ext_count);
            total_len += dl;
            unit_dl.push(dl);
            for (term, freq) in unit_tf.drain() {
                postings.entry(term).or_default().push((unit_idx, freq));
            }
        }

        let avgdl = if units.is_empty() {
            1.0
        } else {
            (total_len as f64 / units.len() as f64).max(1.0)
        };

        Self {
            effective_gap,
            live_count,
            total_len,
            units,
            unit_ext_count,
            last_burst_by_channel,
            art_to_unit,
            avgdl,
            unit_dl,
            postings,
            entity_df_by_type,
            entity_df_all,
        }
    }

    /// Incrementally updates the cache for a newly inserted memory at `slot`. Returns `false` if
    /// the timestamp is older than the last burst in the same channel, signalling a lazy rebuild.
    fn try_insert(&mut self, slot: usize, meta: &MemMeta) -> bool {
        let is_burst = DEFAULT_BURST_KINDS.contains(&meta.kind.as_str());
        let last = self.last_burst_by_channel.get(&meta.channel).copied().filter(|_| is_burst);
        if last.is_some_and(|uid| meta.t0.total_cmp(&self.units[uid].end_ts).is_lt()) {
            return false;
        }
        let joined = last.filter(|&uid| {
            let delta = meta.t0 - self.units[uid].end_ts;
            delta.is_finite() && delta <= self.effective_gap
        });
        let unit_idx = if let Some(uid) = joined {
            let unit = &mut self.units[uid];
            unit.artifact_ids.push(slot as u64);
            unit.end_ts = meta.t0;
            self.unit_ext_count[uid] += usize::from(meta.is_external);
            unit.external_ratio =
                (self.unit_ext_count[uid] as f64 / unit.artifact_ids.len() as f64) as f32;
            uid
        } else {
            let uid = self.units.len();
            self.units.push(SessionUnit {
                unit_id: uid,
                channel: meta.channel.clone(),
                kind: meta.kind.clone(),
                artifact_ids: vec![slot as u64],
                start_ts: meta.t0,
                end_ts: meta.t0,
                external_ratio: if meta.is_external { 1.0 } else { 0.0 },
                is_burst,
            });
            self.unit_ext_count.push(usize::from(meta.is_external));
            if is_burst {
                self.last_burst_by_channel.insert(meta.channel.clone(), uid);
            }
            uid
        };

        self.live_count += 1;
        self.art_to_unit.insert(slot as u64, unit_idx);

        let mut unit_tf: HashMap<String, u32> = HashMap::new();
        let mut dl = 0usize;
        for tok in tokenize_session_text(&meta.text_raw.get()) {
            dl += 1;
            *unit_tf.entry(tok).or_insert(0) += 1;
        }
        self.total_len += dl;
        if joined.is_none() {
            self.unit_dl.push(dl);
            for (term, freq) in unit_tf {
                self.postings.entry(term).or_default().push((unit_idx, freq));
            }
        } else {
            self.unit_dl[unit_idx] += dl;
            for (term, freq) in unit_tf {
                let posting = self.postings.entry(term).or_default();
                match posting.binary_search_by_key(&unit_idx, |&(u, _)| u) {
                    Ok(pos) => posting[pos].1 += freq,
                    Err(pos) => posting.insert(pos, (unit_idx, freq)),
                }
            }
        }
        self.avgdl = (self.total_len as f64 / self.units.len() as f64).max(1.0);

        count_entities(&meta.typed_entities, &mut self.entity_df_by_type, &mut self.entity_df_all);
        true
    }

    /// Exact Okapi BM25 over cached segmented [`SessionUnit`] postings.
    fn bm25_score(&self, query_text: &str) -> Vec<(usize, f32)> {
        if query_text.is_empty() || self.units.is_empty() {
            return Vec::new();
        }
        let query_terms: HashSet<String> = tokenize_session_text(query_text).into_iter().collect();
        if query_terms.is_empty() {
            return Vec::new();
        }

        let n = self.units.len() as f64;
        let avgdl = self.avgdl;
        const K1: f64 = 1.2;
        const B: f64 = 0.75;

        let mut acc: HashMap<usize, f64, FxBuildHasher> = HashMap::with_hasher(FxBuildHasher);
        for term in &query_terms {
            let Some(posting) = self.postings.get(term.as_str()) else {
                continue;
            };
            let doc_freq = posting.len() as f64;
            let idf = ((n - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln().max(0.0);
            if idf == 0.0 {
                continue;
            }
            for &(unit_idx, freq) in posting {
                let f = freq as f64;
                let dl = self.unit_dl[unit_idx] as f64;
                let denom = f + K1 * (1.0 - B + B * (dl / avgdl));
                if denom > 0.0 {
                    *acc.entry(unit_idx).or_insert(0.0) += idf * (f * (K1 + 1.0)) / denom;
                }
            }
        }

        acc.into_iter()
            .filter_map(|(unit_idx, score)| {
                (score > 0.0 && score.is_finite()).then_some((unit_idx, score as f32))
            })
            .collect()
    }
}

/// Whether the mean of the embeddings has moved is checked whenever their number is a power of two,
/// from the first of these to the last. By then the mean is that of a large sample.
const RECENTER_FIRST: usize = 32;
const RECENTER_LAST: usize = 1 << 14;
/// The square of how far the mean may move before everything is quantized again, as a part of the
/// mean square of how far the embeddings are from it.
const RECENTER_MOVED: f64 = 0.2;

/// Up to so many embeddings are all compared exactly. Of more, the quantized index picks the
/// `candidates` that are.
const EXACT_SCAN_MAX: usize = 512;

impl Default for AgentCognitiveIndex {
    fn default() -> Self {
        Self::new()
    }
}

/// The cosine of two copies of one embedding is at least this, whatever rounding they went through.
/// Those of different texts are hardly ever so close.
const SAME_EMBEDDING: f32 = 0.999;

/// Minimum exact semantic cosine similarity that counts as real evidence for a text query.
const SEMANTIC_FLOOR: f32 = 0.25;

/// Puts `slot`, which has the lexical score `score`, before all others in `ranked` with that
/// score. It may be missing there: of those tied for the last places, the oldest got them.
fn first_among_equals(ranked: &mut Vec<(usize, f32)>, slot: usize, score: f32) {
    if score <= 0.0 || ranked.last().is_none_or(|r| score < r.1) {
        return;
    }
    let first = ranked.partition_point(|r| r.1 > score);
    match ranked.iter().position(|r| r.0 == slot) {
        Some(at) => ranked[first..=at].rotate_right(1),
        None => ranked.insert(first, (slot, score)),
    }
}

fn id_hash(id: MemoryId) -> u64 {
    // Not all halves differ between any two ids.
    (id.0 as u64).wrapping_mul(0x517c_c1b7_2722_0a95) ^ (id.0 >> 64) as u64
}

impl AgentCognitiveIndex {
    pub fn new() -> Self {
        Self {
            vector: None,
            seismic: SeismicIndex::default(),
            graph: HippoRagGraph::default(),
            slots: Vec::new(),
            versions: Vec::new(),
            scopes: Scopes::default(),
            crowd: None,
            by_id: Numbers::default(),
            live: 0,
            facts: HashMap::new(),
            exact: Rows::default(),
            exact_dim: 0,
            exact_off: Vec::new(),
            exact_live_count: 0,
            exact_sum: Vec::new(),
            exact_squares: 0.0,
            exact_contiguous: true,
            first_end: f64::INFINITY,
            dated: Vec::new(),
            last_start: f64::NEG_INFINITY,
            feedback_memory: KernelFeedbackMemory::default(),
            feedback_lsn: 0,
            constraint_schema: None,
            anchor_cache: RwLock::new(AnchorCacheSlot {
                dirty: false,
                cache: None,
            }),
            session_cache: RwLock::new(SessionCacheSlot {
                dirty: false,
                cache: None,
            }),
            hyperbolic: None,
            last_provenance: HashMap::new(),
        }
    }

    /// Where a memory that was not deleted is.
    fn slot_of(&self, id: MemoryId) -> Option<usize> {
        let is_it = |slot: u32| {
            let m = &self.slots[slot as usize];
            m.memory_id == id && !m.deleted
        };
        self.by_id.find(id_hash(id), is_it).map(|slot| slot as usize)
    }

    /// An index that keeps the embeddings for exact rescoring in a file.
    pub(crate) fn with_scratch(scratch: Option<Arc<Scratch>>) -> Self {
        Self { exact: Rows::new(0, scratch), ..Self::new() }
    }

    #[inline]
    fn mark_caches_dirty(&mut self) {
        self.anchor_cache.get_mut().unwrap().dirty = true;
        self.session_cache.get_mut().unwrap().dirty = true;
    }

    /// Whether the session and the anchor cache are there and need no rebuild.
    #[cfg(test)]
    pub(crate) fn caches_are_warm(&self) -> [bool; 2] {
        let session = self.session_cache.read().unwrap();
        let anchor = self.anchor_cache.read().unwrap();
        [session.cache.is_some() && !session.dirty, anchor.cache.is_some() && !anchor.dirty]
    }

    #[inline]
    fn update_caches_on_insert(&mut self, slot: usize) {
        let meta = &self.slots[slot];
        {
            let sc = self.session_cache.get_mut().unwrap();
            if !sc.dirty
                && let Some(arc) = sc.cache.as_mut()
                && !Arc::get_mut(arc).is_some_and(|c| c.try_insert(slot, meta))
            {
                sc.dirty = true;
            }
        }
        {
            let ac = self.anchor_cache.get_mut().unwrap();
            if !ac.dirty
                && let Some(arc) = ac.cache.as_mut()
                && !Arc::get_mut(arc).is_some_and(|c| c.try_insert(meta))
            {
                ac.dirty = true;
            }
        }
    }

    /// Returns `(quantized_vector_bytes, fp16_rerank_bytes)` currently held in RAM.
    ///
    /// `TurboQuantIndex` stores centered 2-bit quantized codes in 32-vector blocks (without
    /// Stage-2 QJL sketches, since `AgentCognitiveIndex` rescores candidates in exact `f16`).
    /// `quantized_vector_bytes` comes from [`TurboQuantIndex::memory_bytes`] (excluding its
    /// `HashMap`), and `fp16_rerank_bytes` covers `self.exact` (`2 * dim` bytes/vec) and offsets.
    pub fn vector_ram_bytes(&self) -> (usize, usize) {
        let q_bytes = self
            .vector
            .as_ref()
            .map(TurboQuantIndex::memory_bytes)
            .unwrap_or(0);
        let fp16_bytes = self.exact.ram_bytes()
            + self.exact_off.len() * std::mem::size_of::<u32>();
        (q_bytes, fp16_bytes)
    }

    /// Total estimated vector + slot metadata RAM in bytes (explicitly including the `f16` rerank store).
    pub fn estimated_ram_bytes(&self) -> usize {
        let (q_bytes, fp16_bytes) = self.vector_ram_bytes();
        let meta_bytes =
            self.slots.len() * (std::mem::size_of::<MemMeta>() + std::mem::size_of::<Version>());
        q_bytes + fp16_bytes + meta_bytes + self.crowd.as_ref().map_or(0, Crowd::ram_bytes)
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
        self.insert_inner(
            memory_id,
            text,
            embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            bt,
            "",
            TrustTier::VerifiedAgent,
            String::new(),
            String::new(),
            false,
            HashMap::new(),
            Vec::new(),
        );
    }

    /// Inserts a scoped memory whose storing record has a known trust tier.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert_bitemporal_scoped(
        &mut self,
        memory_id: MemoryId,
        scope: &str,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
        trust: TrustTier,
    ) {
        self.insert_inner(
            memory_id,
            text,
            embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            bt,
            scope,
            trust,
            String::new(),
            String::new(),
            false,
            HashMap::new(),
            Vec::new(),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_inner(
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
        scope: &str,
        trust: TrustTier,
        channel: String,
        kind: String,
        is_external: bool,
        typed_entities: HashMap<String, Vec<String>>,
        speakers: Vec<String>,
    ) {
        let slot = self.slots.len();
        let key = normalize_fact_key(fact_key);
        self.live += usize::from(self.slot_of(memory_id).is_none());
        self.slots.push(MemMeta {
            memory_id,
            lambda,
            s0,
            t0,
            text_raw: Text::new(text, self.exact.scratch()),
            context: Context {
                fact_key: key.clone(),
                channel,
                kind,
                is_external,
                typed_entities,
                speakers,
                provenance: None,
                trust,
            }
            .boxed(),
            revision: 0,
            deleted: false,
        });
        self.versions.push(Version { bt, newer: NONE, older: NONE });
        self.first_end = self.first_end.min(bt.valid_to);
        if bt.is_ahead() {
            self.last_start = self.last_start.max(bt.valid_from);
        }
        if bt.is_ahead() || bt.valid_to < f64::INFINITY {
            self.dated.push(slot as u32);
        }
        // The latest counts, should one id come twice.
        let (hash, slots) = (id_hash(memory_id), &self.slots);
        let same = |s: u32| slots[s as usize].memory_id == memory_id;
        if !self.by_id.replace(hash, same, slot as u32) {
            self.by_id.add(hash, slot as u32, |s| id_hash(slots[s as usize].memory_id));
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
        self.assign_scope(slot, scope);
        if let Some(key) = key {
            let scope_key = normalize_scope(scope);
            self.link_version((scope_key, key), slot as u32);
        }
        self.update_caches_on_insert(slot);
    }

    /// Sets the scope of a slot and starts the scope crowd index if this is the first scope.
    fn assign_scope(&mut self, slot: usize, scope: &str) {
        self.scopes.set(slot, scope);
        if self.crowd.is_none() && self.scopes.in_use() {
            self.crowd = Some(Crowd::default());
            for slot in 0..self.slots.len() {
                self.meet_neighbours(slot);
            }
        }
    }

    /// Puts a new memory where it belongs among the versions of its scoped fact. A lower-trust
    /// write never joins a chain that already holds a higher-trust version.
    fn link_version(&mut self, key: (String, String), slot: u32) {
        let Some(&current) = self.facts.get(&key) else {
            self.facts.insert(key, slot);
            return;
        };
        let new_trust = self.slots[slot as usize].trust;
        let mut max_trust = self.slots[current as usize].trust;
        let mut cur = self.versions[current as usize].older;
        while cur != NONE {
            max_trust = max_trust.max(self.slots[cur as usize].trust);
            cur = self.versions[cur as usize].older;
        }
        if new_trust < max_trust {
            return;
        }
        let newest = self.facts.get_mut(&key).expect("fact chain exists");
        // A new version is nearly always the newest one.
        let (mut newer, mut older) = (NONE, *newest);
        while older != NONE && is_newer(&self.versions, older, slot) {
            (newer, older) = (older, self.versions[older as usize].older);
        }
        let me = &mut self.versions[slot as usize];
        (me.newer, me.older) = (newer, older);
        if newer == NONE {
            *newest = slot;
        } else {
            self.versions[newer as usize].older = slot;
            self.graph.set_hidden(slot.into(), true);
        }
        if older != NONE {
            self.versions[older as usize].newer = slot;
            self.graph.set_hidden(older.into(), true);
        }
    }

    /// Takes a memory out from among the versions of its fact. If it was the current one, the next
    /// older one is again.
    fn unlink_version(&mut self, key: &(String, String), slot: u32) {
        let me = &mut self.versions[slot as usize];
        let (newer, older) =
            (std::mem::replace(&mut me.newer, NONE), std::mem::replace(&mut me.older, NONE));
        self.graph.set_hidden(slot.into(), false);
        if older != NONE {
            self.versions[older as usize].newer = newer;
        }
        if newer != NONE {
            self.versions[newer as usize].older = older;
        } else if older == NONE {
            if self.facts.get(key).copied() == Some(slot) {
                self.facts.remove(key);
            }
        } else {
            self.graph.set_hidden(older.into(), false);
            if let Some(newest) = self.facts.get_mut(key)
                && *newest == slot
            {
                *newest = older;
            }
        }
    }

    /// Whether an embedding of `dim` numbers can be searched together with the ones here.
    fn fits(&self, dim: usize) -> bool {
        dim > 0 && (dim == self.exact_dim || self.exact_off.iter().all(|&off| off == u32::MAX))
    }

    /// The embedding must fit, and the slot must have none.
    fn store_embedding(&mut self, slot: usize, embedding: &[f32]) {
        if embedding.len() != self.exact_dim {
            self.exact_dim = embedding.len();
            self.exact = Rows::new(embedding.len(), self.exact.scratch().cloned());
            self.exact_sum = vec![0.0; embedding.len()];
            self.exact_squares = 0.0;
            self.vector = Some(TurboQuantIndex::new(TurboQuantConfig::new(embedding.len(), 2, false)));
            self.exact_live_count = 0;
            self.exact_contiguous = slot == 0 && self.slots.len() == 1;
            self.crowd = self.crowd.take().map(|_| Crowd::default());
        }
        let row_idx = self.exact.len();
        self.exact_off[slot] = row_idx as u32;
        self.exact_live_count += 1;
        if self.exact_contiguous {
            self.exact_contiguous =
                row_idx == slot && self.exact_live_count == self.slots.len();
        }
        self.exact.push(|row| f32_to_f16_slice(embedding, row));
        self.count_embedding(row_idx, 1.0);
        if let Some(index) = &mut self.vector {
            index.upsert(slot as u64, embedding);
        }
        if self.crowd.is_some() {
            self.meet_neighbours(slot);
        }
        let n = self.exact_live_count;
        if n.is_power_of_two() && (RECENTER_FIRST..=RECENTER_LAST).contains(&n) {
            self.recenter_if_moved();
        }
    }

    /// Compares the embedding of a memory with those next to it in the quantized index.
    fn meet_neighbours(&mut self, slot: usize) {
        let Some(embedding) = self.exact_vec_f32(slot) else { return };
        let (Some(crowd), Some(index)) = (&mut self.crowd, &self.vector) else { return };
        let rows: Vec<u32> = index.next_to(slot as u64).map(|id| self.exact_off[id as usize]).collect();
        let mut products = vec![0.0; rows.len()];
        self.exact.dots(&rows, &embedding, &mut products);
        let length = dot_f32(&embedding, &embedding).sqrt();
        crowd.add(self.exact_off[slot], length, &rows, &products);
    }

    fn drop_embedding(&mut self, slot: usize) {
        if let Some(v) = &mut self.vector {
            v.delete(slot as u64);
        }
        let off = std::mem::replace(&mut self.exact_off[slot], u32::MAX);
        if off != u32::MAX {
            if let Some(crowd) = &mut self.crowd {
                crowd.remove(off);
            }
            self.count_embedding(off as usize, -1.0);
            self.exact_live_count = self.exact_live_count.saturating_sub(1);
            self.exact_contiguous = false;
            self.exact.zero(off as usize);
        }
    }

    /// Adds an embedding `times` times to the sums. One that is not finite would spoil them.
    fn count_embedding(&mut self, row: usize, times: f64) {
        let mut embedding = vec![0.0; self.exact_dim];
        f16_to_f32_slice(self.exact.row(row, &mut Vec::new()), &mut embedding);
        let square = dot_f32(&embedding, &embedding);
        if square.is_finite() {
            self.exact_squares += times * f64::from(square);
            for (sum, x) in self.exact_sum.iter_mut().zip(embedding) {
                *sum += times * f64::from(x);
            }
        }
    }

    /// Replaces the embedding of a memory whose record is now under the key of `revision`.
    pub(crate) fn set_embedding(&mut self, memory_id: MemoryId, embedding: &[f32], revision: u32) {
        if let Some(slot) = self.slot_of(memory_id) {
            self.drop_embedding(slot);
            if self.fits(embedding.len()) {
                self.store_embedding(slot, embedding);
            }
            self.slots[slot].revision = revision;
        }
    }

    pub(crate) fn revision(&self, memory_id: MemoryId) -> Option<u32> {
        self.slot_of(memory_id).map(|slot| self.slots[slot].revision)
    }

    pub(crate) fn set_revision(&mut self, memory_id: MemoryId, revision: u32) {
        if let Some(slot) = self.slot_of(memory_id) {
            self.slots[slot].revision = revision;
        }
    }

    /// Whether a newer version of the same fact has replaced this memory at `now`.
    pub fn is_superseded(&self, memory_id: MemoryId, now: f64) -> bool {
        self.slot_of(memory_id).is_some_and(|slot| self.superseded_under(slot, &TimeTravel::default(), now))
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
        self.insert_inner(
            memory_id,
            text,
            embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            Bitemporal::point(t0),
            "",
            TrustTier::VerifiedAgent,
            channel.to_string(),
            kind.to_string(),
            is_external,
            typed_entities,
            speakers,
        );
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
        if let Some(slot) = self.slot_of(memory_id)
            && let Some(meta) = self.slots.get_mut(slot)
        {
            let context = Context {
                fact_key: meta.fact_key.clone(),
                channel: channel.to_string(),
                kind: kind.to_string(),
                is_external,
                typed_entities,
                speakers,
                provenance: meta.provenance.clone(),
                trust: meta.trust,
            };
            meta.context = context.boxed();
            self.mark_caches_dirty();
        }
    }

    #[cfg(test)]
    pub(crate) fn scopes_of_slots(&self) -> Vec<u32> {
        self.scopes.of_slots().to_vec()
    }

    /// Attaches `KPR1` cryptographic provenance to an already-inserted memory and advances the
    /// branch's latest provenance chain head.
    pub(crate) fn set_provenance(&mut self, memory_id: MemoryId, prov: Provenance) {
        self.last_provenance.insert(prov.branch_id, prov.commitment);
        if let Some(slot) = self.slot_of(memory_id)
            && let Some(meta) = self.slots.get_mut(slot)
        {
            let ctx = meta.context.get_or_insert_with(|| Box::new(Context::default()));
            ctx.trust = prov.trust;
            ctx.provenance = Some(prov);
        }
    }

    /// Returns the `KPR1` provenance attached to `memory_id`, if any.
    #[allow(dead_code)]
    pub(crate) fn provenance(&self, memory_id: MemoryId) -> Option<&Provenance> {
        let slot = self.slot_of(memory_id)?;
        self.slots[slot].provenance.as_ref()
    }

    /// Returns the most recent provenance commitment recorded for `branch_id` (or `[0; 32]`).
    pub(crate) fn last_provenance_commitment(&self, branch_id: u64) -> [u8; 32] {
        self.last_provenance.get(&branch_id).copied().unwrap_or([0u8; 32])
    }

    /// Collects the metadata needed to construct a [`crate::security::BlameReport`].
    #[allow(clippy::type_complexity)]
    pub(crate) fn inspect_for_blame(
        &self,
        memory_id: MemoryId,
        now: f64,
    ) -> Option<(String, String, Option<String>, Bitemporal, bool, Option<Provenance>)> {
        let slot = self.slot_of(memory_id)?;
        let meta = &self.slots[slot];
        let version = self.versions[slot];
        Some((
            meta.text_raw.get().into_owned(),
            self.scopes.name_of(slot).to_string(),
            meta.fact_key.clone(),
            version.bt,
            self.superseded_under(slot, &TimeTravel::default(), now),
            meta.provenance.clone(),
        ))
    }

    /// Returns `(memory_id, revision)` for every non-deleted memory in insertion order.
    pub(crate) fn live_ids_with_revisions(&self) -> Vec<(MemoryId, u32)> {
        self.slots
            .iter()
            .filter(|m| !m.deleted)
            .map(|m| (m.memory_id, m.revision))
            .collect()
    }

    /// Walks the version chain of `fact_key` (normalized) from newest to oldest across all scopes.
    pub(crate) fn fact_chain_ids(&self, fact_key: &str) -> Vec<MemoryId> {
        self.fact_chain_ids_for(fact_key, None)
    }

    /// Walks the version chain of `fact_key` within one scope from newest to oldest.
    pub(crate) fn fact_chain_ids_in_scope(&self, fact_key: &str, scope: &str) -> Vec<MemoryId> {
        let scope = normalize_scope(scope);
        self.fact_chain_ids_for(fact_key, Some(&scope))
    }

    fn fact_chain_ids_for(&self, fact_key: &str, scope: Option<&str>) -> Vec<MemoryId> {
        let Some(key) = normalize_fact_key(Some(fact_key)) else {
            return Vec::new();
        };
        let mut slots: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(slot, meta)| {
                !meta.deleted
                    && meta.fact_key.as_deref() == Some(key.as_str())
                    && scope.is_none_or(|want| normalize_scope(self.scopes.name_of(*slot)) == want)
            })
            .map(|(slot, _)| slot)
            .collect();
        slots.sort_by(|&a, &b| {
            let (a, b) = (a as u32, b as u32);
            if is_newer(&self.versions, a, b) {
                std::cmp::Ordering::Less
            } else if is_newer(&self.versions, b, a) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        slots.into_iter().map(|slot| self.slots[slot].memory_id).collect()
    }

    /// Puts a memory in a scope, usually a project, or takes it out if `scope` is empty. Once an
    /// agent has scopes, a search ranks near copies lower. Once it has two, it also prefers those
    /// that the question names something of or whose words it matches best. Both only happen in
    /// searches with an embedding.
    pub fn set_scope(&mut self, memory_id: MemoryId, scope: &str) {
        let Some(slot) = self.slot_of(memory_id) else { return };
        let old_scope = normalize_scope(self.scopes.name_of(slot));
        let new_scope = normalize_scope(scope);
        if old_scope == new_scope {
            return;
        }
        let fact_key = self.slots[slot].fact_key.clone();
        if let Some(fact_key) = fact_key {
            self.unlink_version(&(old_scope, fact_key.clone()), slot as u32);
            self.assign_scope(slot, scope);
            self.link_version((new_scope, fact_key), slot as u32);
        } else {
            self.assign_scope(slot, scope);
        }
    }

    /// Removes a memory from every index. If it was the current version of a fact, the newest
    /// remaining version becomes current again. Returns `false` if it is not here.
    pub fn delete(&mut self, memory_id: MemoryId) -> bool {
        let Some(slot) = self.slot_of(memory_id) else {
            return false;
        };
        let id = slot as u64;
        let old_scope = normalize_scope(self.scopes.name_of(slot));
        self.drop_embedding(slot);
        if let Some(h) = &mut self.hyperbolic {
            h.delete(slot);
        }
        self.seismic.delete(id);
        self.graph.delete_memory(id);
        self.scopes.remove(slot);

        let m = &mut self.slots[slot];
        m.deleted = true;
        self.live -= 1;
        self.exact_contiguous = false;
        m.text_raw.erase();
        // What is left is what the caches still count a deleted memory by.
        let context = m.context.take().map(|c| *c).unwrap_or_default();
        m.context = Context { kind: context.kind, is_external: context.is_external, ..Context::default() }.boxed();
        if let Some(key) = context.fact_key {
            self.unlink_version(&(old_scope, key), slot as u32);
        }
        self.mark_caches_dirty();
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
            .filter_map(|&id| self.slot_of(id))
            .filter_map(|slot| self.exact_vec_f32(slot))
            .collect();
        let ignored_vecs: Vec<Vec<f32>> = ignored_ids
            .iter()
            .filter_map(|&id| self.slot_of(id))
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
        self.anchor_cache.get_mut().unwrap().dirty = true;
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
    /// lazily initializing the opt-in index on first use. The index is a
    /// [`MobiusConeIndex`](crate::vector::MobiusConeIndex), so radii up to 30 keep their neighbours
    /// apart; larger ones count as 16.
    ///
    /// Every time the number of memories has doubled this makes all cones anew.
    pub fn attach_hyperbolic(
        &mut self,
        memory_id: MemoryId,
        tangent_embedding: &[f32],
        abstraction_radius: Option<f32>,
    ) {
        if tangent_embedding.is_empty() {
            return;
        }
        self.place_hyperbolic(memory_id, tangent_embedding, abstraction_radius);
        if let Some(mut made) = self.sort_in_hyperbolic() {
            made.build();
            self.adopt_hyperbolic(made);
        }
    }

    /// The first part of [`Self::attach_hyperbolic`], which leaves the upkeep to the caller. Without
    /// an embedding it only takes away one that is there.
    pub(crate) fn place_hyperbolic(
        &mut self,
        memory_id: MemoryId,
        tangent_embedding: &[f32],
        abstraction_radius: Option<f32>,
    ) {
        let Some(slot) = self.slot_of(memory_id) else {
            return;
        };
        if let Some(index) = &mut self.hyperbolic {
            index.delete(slot);
        }
        if tangent_embedding.is_empty() {
            return;
        }
        // Like the other embeddings, all need the same length, unless there are none left.
        let dim = tangent_embedding.len();
        let index = match &mut self.hyperbolic {
            Some(index) if index.dim() == dim => index,
            Some(index) if !index.is_empty() => return,
            none => none.insert(LiveCones::new(dim)),
        };
        index.insert(slot, tangent_embedding, abstraction_radius);
    }

    /// The upkeep of the hyperbolic index that is due after an insert. If that takes long, it is for
    /// the caller to do: [`Regroup::build`], without a lock, and then [`Self::adopt_hyperbolic`].
    pub(crate) fn sort_in_hyperbolic(&mut self) -> Option<Regroup> {
        self.hyperbolic.as_mut()?.sort_in()
    }

    /// The upkeep after a store was opened and all of its memories were placed.
    pub(crate) fn sort_first_hyperbolic(&mut self) {
        if let Some(index) = &mut self.hyperbolic {
            index.sort_first();
        }
    }

    pub(crate) fn adopt_hyperbolic(&mut self, made: Regroup) {
        if let Some(index) = &mut self.hyperbolic {
            index.adopt(made);
        }
    }

    /// Searches the opt-in Lorentz-Hyperbolic hierarchy index for `query_tangent`.
    ///
    /// - If `query_radius` is `Some(r)`, `query_tangent` is rescaled to hyperbolic radius `r`
    ///   before applying the origin exponential map, like the memories themselves.
    /// - If `min_radius` or `max_radius` is provided, only memories with a radius in
    ///   `[min_r, max_r]` are found.
    /// - `rerank_candidates` is how many of the memories that look best by their codes are compared
    ///   more closely. 128, or `4 * k`, are in any case.
    ///
    /// The distances and scores of the hits are exact.
    pub fn search_hyperbolic(
        &self,
        query_tangent: &[f32],
        query_radius: Option<f32>,
        min_radius: Option<f32>,
        max_radius: Option<f32>,
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<CognitiveHyperbolicHit> {
        let Some(index) = self.hyperbolic.as_ref() else {
            return Vec::new();
        };
        if k == 0 || query_tangent.len() != index.dim() {
            return Vec::new();
        }
        let band = (min_radius.is_some() || max_radius.is_some())
            .then(|| (min_radius.unwrap_or(0.0), max_radius.unwrap_or(f32::INFINITY)));
        index
            .search(query_tangent, query_radius, band, k, rerank_candidates)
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

    /// Whether some memory is not true any more at `now`, or not yet. Few stores have one, and
    /// the others need no check of each memory.
    fn is_dated(&self, now: f64) -> bool {
        self.first_end <= now || now < self.last_start
    }

    /// The memories that a search sees otherwise at `now` than if none had an end or were recorded
    /// ahead of time, and whether it sees them.
    fn seen_otherwise(&self, now: f64) -> Vec<(u64, bool)> {
        let mut out = Vec::new();
        for &slot in &self.dated {
            // From the newest version of a fact down to the one that stands. The others are
            // replaced, as always.
            let mut next = slot;
            while next != NONE && (next != slot || self.versions[slot as usize].newer == NONE) {
                let version = &self.versions[next as usize];
                out.push((next.into(), now < version.bt.valid_to));
                next = if version.bt.stands(now) { NONE } else { version.older };
            }
        }
        out
    }

    /// Is this memory replaced by a newer version of the same fact, as seen through `tt`?
    #[inline]
    fn superseded_under(&self, slot: usize, tt: &TimeTravel, now: f64) -> bool {
        let newer = |slot: u32| Some(self.versions[slot as usize].newer).filter(|&v| v != NONE);
        let mut newer_ones = std::iter::successors(newer(slot as u32), |&v| newer(v));
        if !tt.is_active() {
            let mut newer_ones = newer_ones.map(|v| self.versions[v as usize].bt);
            return if self.is_dated(now) { newer_ones.any(|bt| bt.stands(now)) } else { newer_ones.next().is_some() };
        }
        // In an interval query every version that overlaps the interval was true at some point.
        if tt.valid_between.is_some() && tt.as_of_valid.is_none() {
            return false;
        }
        newer_ones.any(|v| tt.knows(&self.versions[v as usize].bt))
    }

    /// Quantizes everything again if the mean of the embeddings is no longer close to the one that
    /// was subtracted, compared with how far the embeddings are from it.
    fn recenter_if_moved(&mut self) {
        let Some(old) = &self.vector else {
            return;
        };
        let (d, n) = (self.exact_dim, self.exact_live_count as f64);
        let mean: Vec<f32> = self.exact_sum.iter().map(|sum| (sum / n) as f32).collect();
        let square = |x: f32| f64::from(x) * f64::from(x);
        let moved: f64 = mean.iter().zip(old.center()).map(|(x, m)| square(x - m)).sum();
        let spread = self.exact_squares / n - mean.iter().map(|&x| square(x)).sum::<f64>();
        if moved <= spread * RECENTER_MOVED {
            return;
        }
        let mut index = TurboQuantIndex::with_center(TurboQuantConfig::new(d, 2, false), mean);
        let (mut buf, mut row) = (vec![0.0f32; d], Vec::new());
        for (slot, &off) in self.exact_off.iter().enumerate().filter(|(_, off)| **off != u32::MAX) {
            f16_to_f32_slice(self.exact.row(off as usize, &mut row), &mut buf);
            index.upsert(slot as u64, &buf);
        }
        self.vector = Some(index);
    }

    fn exact_vec_f32(&self, slot: usize) -> Option<Vec<f32>> {
        let off = *self.exact_off.get(slot)?;
        if off == u32::MAX || self.exact_dim == 0 {
            return None;
        }
        let mut out = vec![0.0f32; self.exact_dim];
        f16_to_f32_slice(self.exact.row(off as usize, &mut Vec::new()), &mut out);
        Some(out)
    }

    fn exact_cosine(&self, slot: usize, q: &[f32], q_norm: f32) -> Option<f32> {
        let off = *self.exact_off.get(slot)?;
        if off == u32::MAX || q.len() != self.exact_dim || q_norm <= 1e-12 {
            return None;
        }
        let mut buf = Vec::new();
        let (dot, v_sq) = dot_and_norm_sq_f16_f32(self.exact.row(off as usize, &mut buf), q);
        let v_norm = v_sq.sqrt();
        if v_norm <= 1e-12 {
            return None;
        }
        Some((dot / (v_norm * q_norm)).clamp(-1.0, 1.0))
    }

    /// Direct AVX2+F16C+FMA exact scan over all visible stored `f16` embeddings, returning the
    /// top `cand_k` `(slot, dot_score)` pairs sorted descending by score (tie-broken by slot).
    fn exact_scan_semantic(
        &self,
        q: &[f32],
        cand_k: usize,
        among: Option<&dyn Fn(u64) -> bool>,
    ) -> Vec<(usize, f32)> {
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

        if self.exact_contiguous && among.is_none() && let Some(flat) = self.exact.flat() {
            let n_rows = self.exact_live_count;
            let mut row = 0usize;
            while row < n_rows {
                let take = (n_rows - row).min(CHUNK);
                let mat_start = row * dim;
                let mat_end = (row + take) * dim;
                batch_dot_f16_f32_contiguous(
                    &flat[mat_start..mat_end],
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
            for (slot, &off) in self.exact_off.iter().enumerate() {
                // A deleted memory has no embedding.
                if off == u32::MAX || among.is_some_and(|among| !among(slot as u64)) {
                    continue;
                }
                slot_buf[len] = slot;
                off_buf[len] = off;
                len += 1;
                if len == CHUNK {
                    self.exact.dots(&off_buf[..len], q, &mut scores_buf[..len]);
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
                self.exact.dots(&off_buf[..len], q, &mut scores_buf[..len]);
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
        self.search_time_travel_inner(query_text, query_embedding, now_t, k, weights, tt, None).0
    }

    /// What changed about the things the query is about, the best match first: "when did Ana move?".
    ///
    /// A change is two versions of a fact (memories with the same `fact_key`) that follow each
    /// other in valid time and differ in their text. With `between`, only changes in that time
    /// count, both ends included. Either version can match the query, so "who left the team?" finds
    /// a change by what was true before it. The further the embedding moved, the higher the score,
    /// so that new facts come before old ones in other words.
    pub fn search_changes(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        between: Option<(f64, f64)>,
    ) -> Vec<CognitiveChange> {
        let (from, to) = between.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
        let changed = |older: u32, newer: u32| {
            older != NONE && newer != NONE && {
                let at = self.versions[newer as usize].bt.valid_from;
                let text = |slot: u32| self.slots[slot as usize].text_raw.get();
                from <= at && at <= to && (text(older) != text(newer) || text(newer).is_empty())
            }
        };
        let changes_of = |slot: u32| {
            let Version { older, newer, .. } = self.versions[slot as usize];
            [(older, slot), (slot, newer)].into_iter().filter(move |&(a, b)| changed(a, b))
        };
        let in_a_change = |slot: u64| changes_of(slot as u32).next().is_some();
        // Old versions count as much as new ones.
        let ever = TimeTravel {
            valid_between: Some((f64::NEG_INFINITY, f64::INFINITY)),
            ..Default::default()
        };
        // Two memories can stand for the same change, and `drift` still reorders them.
        let wide = k.saturating_mul(5).min(self.slots.len());
        let (hits, _) = self.search_time_travel_inner(
            query_text, query_embedding, now_t, wide, weights, ever, Some(&in_a_change),
        );
        let mut found: Vec<CognitiveChange> = Vec::new();
        let mut seen = HashSet::new();
        for (rank, hit) in hits.iter().enumerate() {
            for (older, newer) in changes_of(self.slot_of(hit.memory_id).unwrap() as u32) {
                // The better one of the two versions comes first.
                if !seen.insert(newer) {
                    continue;
                }
                let drift = self.drift(older as usize, newer as usize);
                let moved = drift.map_or(1.0, |d| d.powf(DRIFT_POWER));
                found.push(CognitiveChange {
                    before: self.slots[older as usize].memory_id,
                    after: self.slots[newer as usize].memory_id,
                    changed_at: self.versions[newer as usize].bt.valid_from,
                    drift,
                    score: 60.0 / (60.0 + rank as f32) * moved,
                });
            }
        }
        // Stable, so that equal ones stay in the order of the search.
        found.sort_by(|a, b| b.score.total_cmp(&a.score));
        found.truncate(k);
        found
    }

    /// The distance between the embeddings of two memories, scaled to length 1.
    fn drift(&self, a: usize, b: usize) -> Option<f32> {
        let a = self.exact_vec_f32(a)?;
        let cos = self.exact_cosine(b, &a, dot_f32(&a, &a).sqrt())?;
        Some((2.0 - 2.0 * cos).max(0.0).sqrt())
    }

    #[allow(clippy::too_many_arguments)]
    fn search_time_travel_inner(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        tt: TimeTravel,
        only: Option<&dyn Fn(u64) -> bool>,
    ) -> (Vec<CognitiveHit>, f32) {
        if k == 0 || self.slots.is_empty() {
            return (Vec::new(), 0.0);
        }
        let cand_k = (k * 6).max(32);
        // Nothing outside the world as seen through `tt` may take the place of what is in it.
        let sees = |slot: u64| {
            let bt = &self.versions[slot as usize].bt;
            tt.sees(bt) && (tt.is_active() || now_t < bt.valid_to) && only.is_none_or(|only| only(slot))
        };
        let among: Option<&dyn Fn(u64) -> bool> =
            if tt.is_active() || self.is_dated(now_t) || only.is_some() { Some(&sees) } else { None };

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
        //    2-bit centered TurboQuant candidate generation + batched AVX2+F16C exact rerank on large corpora.
        let mut sem_ranked: Vec<(usize, f32)> = Vec::new();
        let mut max_cosine = 0.0f32;
        if !effective_query.is_empty()
            && self.exact_live_count > 0
            && self.exact_dim == effective_query.len()
        {
            // What is thinned out needs some more to choose from. A search of the past must not see
            // what came later, so it does without.
            let crowd = self.crowd.as_ref().filter(|_| !tt.is_active());
            let keep = if crowd.is_some() { cand_k + 64 } else { cand_k };
            let mut scored: Vec<(usize, f32)> = if self.exact_live_count <= EXACT_SCAN_MAX {
                self.exact_scan_semantic(effective_query, keep, among)
            } else if let Some(ref vidx) = self.vector {
                // Quantized Stage-1 FastScan over-fetches a candidate pool (skipping redundant
                // Stage-2 QJL reranking because batched AVX2+F16C exact dot products immediately
                // rescore the full pool in ~10us with zero quantization error).
                let pool = cand_k + 64;
                let mut vis_slots: Vec<usize> = Vec::with_capacity(pool);
                let mut vis_offs: Vec<u32> = Vec::with_capacity(pool);
                for h in vidx.candidates(effective_query, cand_k, pool, among) {
                    let slot = h.id as usize;
                    // A deleted memory is in neither index.
                    if self.exact_off[slot] != u32::MAX {
                        vis_slots.push(slot);
                        vis_offs.push(self.exact_off[slot]);
                    }
                }
                let mut rerank_dots = vec![0.0f32; vis_offs.len()];
                self.exact.dots(&vis_offs, effective_query, &mut rerank_dots);
                let mut out: Vec<(usize, f32)> = vis_slots
                    .into_iter()
                    .zip(rerank_dots)
                    .collect();
                if out.len() > keep {
                    out.select_nth_unstable_by(keep - 1, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    out.truncate(keep);
                }
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                out
            } else {
                Vec::new()
            };

            let q_norm = dot_f32(effective_query, effective_query).sqrt();
            if let Some(crowd) = crowd {
                crowd.thin_out(&mut scored, q_norm, |slot| self.exact_off[slot]);
                scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                scored.truncate(cand_k);
            }
            sem_ranked = scored;
            for (_, sc) in &mut sem_ranked {
                *sc = sc.max(0.0);
            }
            let filter_floor = !query_text.is_empty();
            let mut kept = Vec::with_capacity(sem_ranked.len());
            for (slot, sc) in sem_ranked.drain(..) {
                let cos = self.exact_cosine(slot, effective_query, q_norm).unwrap_or(0.0);
                if cos > max_cosine {
                    max_cosine = cos;
                }
                if !filter_floor || (sc > 0.0 && cos >= SEMANTIC_FLOOR) {
                    kept.push((slot, sc));
                }
            }
            sem_ranked = kept;
        }
        let max_sem = sem_ranked.first().map_or(0.0, |best| best.1.max(0.0));

        // 2. Lexical (BM25)
        let mut lex_ranked: Vec<(usize, f32)> = Vec::new();
        let mut max_lex = 0.0f32;
        if !query_text.is_empty() {
            // Memories with the same words have the same score, and the oldest comes first. So one
            // searched for by its own embedding could come last of them and lose to an older one.
            let q_norm = dot_f32(effective_query, effective_query).sqrt();
            let is_query = |slot| self.exact_cosine(slot, effective_query, q_norm).is_some_and(|c| c >= SAME_EMBEDDING);
            let own = sem_ranked.first().map(|r| r.0).filter(|&slot| is_query(slot));
            let mut nearest = [(own.map_or(u64::MAX, |slot| slot as u64), 0.0)];
            let hits = self.seismic.search_and_score(query_text, cand_k, among, &mut nearest);
            max_lex = hits.first().map_or(0.0, |h| h.score);
            lex_ranked = hits.into_iter().map(|h| (h.id as usize, h.score)).collect();
            let [(slot, score)] = nearest;
            first_among_equals(&mut lex_ranked, slot as usize, score);
            lex_ranked.retain(|&(_, sc)| sc > 0.0);
        }

        // Which projects this is about. By words alone, questions that compare a project with the
        // others lost a little by this.
        let focus = if self.scopes.in_use() && !sem_ranked.is_empty() && !query_text.is_empty() && !tt.is_active() {
            let entities = extract_entities(query_text);
            let words = if weights.lexical == 0.0 { &[][..] } else { &lex_ranked[..] };
            self.scopes.focus(entities.iter().map(|e| self.graph.memories_with(e)), words, self.live)
        } else {
            None
        };
        let factor = |slot: usize| focus.as_ref().map_or(1.0, |focus| focus.factor(slot));

        // 3. Multi-hop Associative Graph (HippoRAG-2 Sparse PPR)
        // Skip entirely when graph weight is zero and calibrated abstention is disabled.
        let mut graph_ranked: Vec<(usize, f32)> = Vec::new();
        let mut max_graph = 0.0f32;
        let mut any_ent_matched = false;
        if weights.graph != 0.0 || !query_text.is_empty() {
            // Enforce bitemporal visibility and historical fact_key supersession *inside* the
            // random walk so invisible/future/expired/superseded passages cannot bridge mass.
            // The graph itself knows which memories are deleted, and which ones are superseded
            // when nobody asks about the past.
            let past = among
                .is_some()
                .then_some(|slot: u64| sees(slot) && !self.superseded_under(slot as usize, &tt, now_t));
            let seed_ents = if query_text.is_empty() {
                Vec::new()
            } else {
                extract_entities(query_text)
            };
            any_ent_matched = seed_ents.iter().any(|e| match past {
                Some(sees) => self.graph.contains_visible_entity(e, sees),
                None => self.graph.contains_seen_entity(e),
            });
            let mut seed_mems: Vec<(u64, f32)> = Vec::with_capacity(6);
            // Only seed PPR from semantic/lexical hits when they clear minimal relevance,
            // and keep their weight modest when explicit query entities matched the graph
            // so 2-hop/3-hop entity paths aren't drowned out by generic lexical matches.
            let mem_seed_weight = if any_ent_matched { 0.15 } else { 0.5 };
            if max_sem > 0.0 && max_cosine >= SEMANTIC_FLOOR {
                for &(slot, s) in sem_ranked.iter().take(3) {
                    seed_mems.push((slot as u64, mem_seed_weight * (s / max_sem)));
                }
            }
            if max_lex > 0.0 {
                for &(slot, s) in lex_ranked.iter().take(3) {
                    seed_mems.push((slot as u64, mem_seed_weight * (s / max_lex)));
                }
            }
            let ppr_hits = match past {
                Some(_) if !tt.is_active() && only.is_none() => self.graph.personalized_pagerank_except(
                    &seed_ents, &seed_mems, cand_k, 10, 0.20, &self.seen_otherwise(now_t),
                ),
                Some(sees) => self.graph.personalized_pagerank_with_visibility(
                    &seed_ents, &seed_mems, cand_k, 10, 0.20, sees,
                ),
                None => {
                    self.graph.personalized_pagerank(&seed_ents, &seed_mems, cand_k, 10, 0.20)
                }
            };
            graph_ranked.reserve(ppr_hits.len());
            for h in ppr_hits {
                if h.score <= 0.0 {
                    continue;
                }
                if h.score > max_graph {
                    max_graph = h.score;
                }
                graph_ranked.push((h.memory_id as usize, h.score));
            }
            graph_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        // Calibrated abstention check against raw relevance evidence, not rank-position RRF.
        if weights.abstention_threshold > 0.0 {
            let lex_evidence = if max_lex > 0.0 {
                (max_lex / (max_lex + 0.5)).min(1.0)
            } else {
                0.0
            };
            let graph_evidence = if any_ent_matched { max_graph.clamp(0.0, 1.0) } else { 0.0 };
            let raw_evidence = max_cosine.max(lex_evidence).max(graph_evidence);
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
                let superseded = self.superseded_under(slot, &tt, now_t);
                if superseded {
                    total *= weights.supersede_penalty;
                }
                total *= factor(slot);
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
            let cmp = |a: &CognitiveHit, b: &CognitiveHit| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.memory_id.0.cmp(&b.memory_id.0))
            };
            if out.len() > k {
                out.select_nth_unstable_by(k - 1, cmp);
                out.truncate(k);
            }
            out.sort_unstable_by(cmp);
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

            let superseded = self.superseded_under(slot, &tt, now_t);
            if superseded {
                total *= weights.supersede_penalty;
            }
            total *= factor(slot);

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

        let cmp = |a: &CognitiveHit, b: &CognitiveHit| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.memory_id.0.cmp(&b.memory_id.0))
        };
        if out.len() > k {
            out.select_nth_unstable_by(k - 1, cmp);
            out.truncate(k);
        }
        out.sort_unstable_by(cmp);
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
            if let Some(slot) = self.slot_of(hit.memory_id) {
                ranked_candidates.push(slot as u64);
                chunk_rankings.push((slot as u64, idx + 1));
                hit_by_slot.insert(slot, hit);
            }
        }

        let effective_gap = if gap_secs.is_finite() && gap_secs >= 0.0 {
            gap_secs
        } else {
            DEFAULT_SESSION_GAP_SECS
        };

        let cache: Arc<SessionCache> = {
            let guard = self.session_cache.read().unwrap();
            if !guard.dirty
                && let Some(c) = guard.cache.as_ref()
                && c.effective_gap.to_bits() == effective_gap.to_bits()
            {
                Arc::clone(c)
            } else {
                drop(guard);
                let built = Arc::new(SessionCache::build(&self.slots, effective_gap));
                let mut w = self.session_cache.write().unwrap();
                w.cache = Some(Arc::clone(&built));
                w.dirty = false;
                built
            }
        };

        let bm25_session_ranks = cache.bm25_score(query_text);
        let scored_sessions = score_sessions_rrf(
            &bm25_session_ranks,
            &chunk_rankings,
            &cache.art_to_unit,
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

        let df = match coverage_cfg.target_entity_type.as_deref() {
            Some(ty) => cache.entity_df_by_type.get(ty),
            None => Some(&cache.entity_df_all),
        };
        let composed_slots = compose_hybrid_result_cached(
            &prefix_candidates,
            cache.live_count,
            df,
            |aid| {
                self.slots
                    .get(aid as usize)
                    .filter(|m| !m.deleted)
                    .map(|m| &m.typed_entities)
            },
            &ranked_unit_indices,
            &cache.units,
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
            } else if let Some(meta) = self.slots.get(slot).filter(|_| now_t < self.versions[slot].bt.valid_to) {
                let sess_score = cache
                    .art_to_unit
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
                    superseded: self.superseded_under(slot, &TimeTravel::default(), now_t),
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
            None,
        );

        match &self.constraint_schema {
            Some(schema) => {
                let cache: Arc<AnchorCache> = {
                    let guard = self.anchor_cache.read().unwrap();
                    if !guard.dirty
                        && let Some(c) = guard.cache.as_ref()
                    {
                        Arc::clone(c)
                    } else {
                        drop(guard);
                        let built = Arc::new(AnchorCache::build(schema.clone(), &self.slots));
                        let mut w = self.anchor_cache.write().unwrap();
                        w.cache = Some(Arc::clone(&built));
                        w.dirty = false;
                        built
                    }
                };
                let outcome = cache.verifier.verify_default(query_text);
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

/// Groups indexed memories into [`AnchorSession`]s by `(channel, 24h-session)` when `channel` is
/// non-empty, or as singleton sessions otherwise, and returns the tail session per `(channel, kind)`.
#[allow(clippy::type_complexity)]
fn build_anchor_sessions(
    slots: &[MemMeta],
) -> (Vec<AnchorSession>, HashMap<(String, String), (usize, f64, usize)>) {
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
    let mut last_by_channel_kind: HashMap<(String, String), (usize, f64, usize)> =
        HashMap::with_capacity(by_channel_kind.len());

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
        let last_idx = sessions.len();
        let last_t0 = group[group.len() - 1].1.t0;
        sessions.push(build_anchor_session_from_slice(
            format!("{channel}:{kind}:{burst_idx}"),
            kind,
            &group[start..],
        ));
        last_by_channel_kind.insert(
            (channel.to_string(), kind.to_string()),
            (last_idx, last_t0, burst_idx + 1),
        );
    }

    for (_slot, meta) in singletons {
        sessions.push(meta.anchor_session(format!("mem:{}", meta.memory_id.0)));
    }

    (sessions, last_by_channel_kind)
}

fn build_anchor_session_from_slice(
    id: String,
    kind: &str,
    members: &[(usize, &MemMeta)],
) -> AnchorSession {
    let mut text = String::new();
    let mut speakers = Vec::new();
    for &(_, meta) in members {
        let own = meta.text_raw.get();
        if !own.is_empty() {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&own);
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
    fn a_plain_search_leaves_out_what_has_ended() {
        let bt = |from, to, tx| Bitemporal { valid_from: from, valid_to: to, tx_time: tx };
        let forever = f64::INFINITY;
        let found = |idx: &AgentCognitiveIndex, now: f64, embedding: &[f32]| {
            let hits = idx.search("deploy window", embedding, now, 10, HybridWeights::default());
            let mut found: Vec<_> = hits.iter().map(|h| (h.memory_id.0, h.superseded)).collect();
            found.sort_unstable();
            found
        };
        // By words alone, by meaning alone and by both.
        for (text, embedding) in [("deploy window", vec![]), ("", vec![1.0, 0.0]), ("deploy window", vec![1.0, 0.0])] {
            let mut idx = AgentCognitiveIndex::new();
            let mut add = |id: u128, key: Option<&str>, bt: Bitemporal| {
                idx.insert_bitemporal(MemoryId(id), text, &embedding, &[], 0.0, 1.0, bt.tx_time, key, bt);
            };
            add(1, Some("window"), bt(10.0, forever, 10.0));
            // Replaces the first for a while.
            add(2, Some("window"), bt(20.0, 50.0, 20.0));
            // Known from 30 on, true from 100 on.
            add(3, Some("window"), bt(100.0, forever, 30.0));
            add(4, None, bt(20.0, 60.0, 20.0));
            assert_eq!(found(&idx, 40.0, &embedding), [(1, true), (2, false), (3, false), (4, false)]);
            assert_eq!(found(&idx, 50.0, &embedding), [(1, false), (3, false), (4, false)]);
            assert_eq!(found(&idx, 99.0, &embedding), [(1, false), (3, false)]);
            assert_eq!(found(&idx, 100.0, &embedding), [(1, true), (3, false)]);
            assert!(idx.is_superseded(MemoryId(1), 40.0) && !idx.is_superseded(MemoryId(1), 50.0));
        }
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
    fn a_memory_searched_by_its_own_embedding_comes_before_all_with_the_same_words() {
        let mut state = 1u32;
        let mut embedding = || -> Vec<f32> {
            let next = |_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as i32 as f32 / 2f32.powi(33)
            };
            (0..64).map(next).collect()
        };
        // Hundreds with the same score, so that most have no place among the lexical candidates.
        let embeddings: Vec<Vec<f32>> = (0..1500).map(|_| embedding()).collect();
        let mut idx = AgentCognitiveIndex::new();
        for (i, e) in embeddings.iter().enumerate() {
            idx.insert(mid(i as u128), &format!("note {} about project{}", 1000 + i, i % 3), e, &[], 0.0, 1.0, i as f64, None);
        }
        for (i, e) in embeddings.iter().enumerate() {
            let words = format!("project{}", i % 3);
            let hits = idx.search(&words, e, 1e6, 10, HybridWeights::default());
            assert_eq!(hits[0].memory_id, mid(i as u128));
        }
    }

    #[test]
    fn only_the_embedding_of_a_memory_breaks_a_tie() {
        let mut idx = AgentCognitiveIndex::new();
        for (i, e) in [[1.0, 0.0], [0.0, 1.0]].iter().enumerate() {
            idx.insert(mid(i as u128), "the same words", e, &[], 0.0, 1.0, 0.0, None);
        }
        let best = |q: &[f32]| {
            let hit = &idx.search("words", q, 0.0, 2, HybridWeights::default())[0];
            assert_eq!(hit.memory_id, mid(1));
            hit.score
        };
        // First by meaning and by words, or second by words as it is newer.
        assert_eq!(best(&[0.0, 1.0]), best(&[0.001, 5.0]));
        assert!(best(&[0.1, 1.0]) < best(&[0.0, 1.0]));
    }

    #[test]
    fn first_among_equals_moves_nothing_else() {
        let ranked = [(4, 3.0), (1, 2.0), (2, 2.0), (3, 2.0), (0, 1.0)];
        let with = |slot, score| {
            let mut ranked = ranked.to_vec();
            first_among_equals(&mut ranked, slot, score);
            ranked.into_iter().map(|r| r.0).collect::<Vec<_>>()
        };
        assert_eq!(with(3, 2.0), [4, 3, 1, 2, 0]);
        assert_eq!(with(1, 2.0), [4, 1, 2, 3, 0]);
        assert_eq!(with(9, 1.0), [4, 1, 2, 3, 9, 0]);
        // No words in common, or fewer than the last one here.
        assert_eq!(with(9, 0.0), [4, 1, 2, 3, 0]);
        assert_eq!(with(9, 0.5), [4, 1, 2, 3, 0]);
    }

    fn changes(idx: &AgentCognitiveIndex, q: &str, between: Option<(f64, f64)>) -> Vec<(u128, u128)> {
        idx.search_changes(q, &[], 1000.0, 10, HybridWeights::default(), between)
            .into_iter()
            .map(|c| (c.before.0, c.after.0))
            .collect()
    }

    #[test]
    fn changes_are_pairs_of_versions_next_to_each_other() {
        let mut idx = ceo_chain();
        let sorted = |idx: &AgentCognitiveIndex, between| {
            let mut found = changes(idx, "who became CEO?", between);
            found.sort_unstable();
            found
        };
        // Alice until 150, Carol until 200, although Carol was learned last. Then Bob.
        assert_eq!(sorted(&idx, None), vec![(1, 3), (3, 2)]);
        assert_eq!(sorted(&idx, Some((150.0, 199.0))), vec![(1, 3)]);
        assert_eq!(sorted(&idx, Some((151.0, 200.0))), vec![(3, 2)]);
        assert_eq!(sorted(&idx, Some((201.0, 900.0))), vec![]);
        assert_eq!(sorted(&idx, Some((f64::NAN, 900.0))), vec![]);
        // Without Carol, Bob came after Alice.
        idx.delete(mid(3));
        assert_eq!(sorted(&idx, None), vec![(1, 2)]);
        idx.delete(mid(2));
        assert_eq!(sorted(&idx, None), vec![]);
    }

    #[test]
    fn a_change_is_found_by_what_was_before_it() {
        let mut idx = AgentCognitiveIndex::new();
        let mut put = |id, text: &str, t, key| idx.insert(mid(id), text, &[], &[], 1e-9, 1.0, t, key);
        put(1, "Ana lives in Lisbon", 100.0, Some("home of ana"));
        put(2, "Ana lives in Lisbon", 150.0, Some("home of ana"));
        put(3, "Ana lives in Oslo", 200.0, Some("home of ana"));
        put(4, "Lisbon is sunny", 300.0, None);
        put(5, "Lisbon has trams", 300.0, Some("lisbon"));
        // Saying it again is no change, and neither are facts with one version.
        assert_eq!(changes(&idx, "who left Lisbon?", None), vec![(2, 3)]);
        assert_eq!(idx.search_changes("Lisbon", &[], 1000.0, 9, HybridWeights::default(), None)[0].drift, None);
        assert!(idx.search_changes("Lisbon", &[], 1000.0, 0, HybridWeights::default(), None).is_empty());
    }

    #[test]
    fn new_facts_come_before_old_ones_in_other_words() {
        for others in [0, EXACT_SCAN_MAX] {
            let mut idx = AgentCognitiveIndex::new();
            let near = |i: usize, by: f32| {
                let mut v = one_hot(i);
                let next = (i + 1) % v.len();
                v[next] += by;
                v
            };
            // Memories that match as well but are no change must not crowd the changes out.
            for i in 0..others {
                idx.insert(mid(1000 + i as u128), "Ana has a job", &near(0, 0.1), &[], 1e-9, 1.0, 1.0, None);
            }
            let mut put = |id, text: &str, v: &[f32], t| {
                idx.insert(mid(id), text, v, &[], 1e-9, 1.0, t, Some("job of ana"));
            };
            put(1, "Ana works at Initech", &near(0, 0.0), 100.0);
            put(2, "Ana has a job at Initech", &near(0, 0.1), 200.0);
            put(3, "Ana works at Hooli", &near(1, 0.0), 300.0);
            let found = idx.search_changes(
                "where does Ana have a job?", &near(0, 0.1), 1000.0, 10, HybridWeights::default(), None,
            );
            let pairs: Vec<_> = found.iter().map(|c| (c.before.0, c.after.0, c.changed_at)).collect();
            assert_eq!(pairs, vec![(2, 3, 300.0), (1, 2, 200.0)], "{others} others");
            assert!(found[0].drift.unwrap() > 1.0 && found[1].drift.unwrap() < 0.2, "{found:?}");
        }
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
    fn versions_are_judged_as_if_all_of_them_were_compared() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut below = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) % n
        };
        for _ in 0..60 {
            let mut idx = AgentCognitiveIndex::new();
            let mut model: Vec<Option<(u64, Bitemporal)>> = Vec::new();
            for slot in 0..1 + below(40) {
                // Few different times, so that many are equal.
                let from = below(8) as f64;
                let to = if below(3) == 0 { from + below(5) as f64 } else { f64::INFINITY };
                let bt = Bitemporal { valid_from: from, valid_to: to, tx_time: below(8) as f64 };
                let fact = below(5);
                let key = (fact != 0).then(|| format!(" Fact {fact} "));
                idx.insert_bitemporal(
                    mid(slot.into()), "note", &one_hot(slot as usize), &["Hub"], 1e-9, 1.0, 1.0,
                    key.as_deref(), bt,
                );
                model.push(Some((fact, bt)));
                if below(4) == 0 {
                    let gone = below(slot + 1);
                    assert_eq!(idx.delete(mid(gone.into())), model[gone as usize].take().is_some());
                }
            }
            for _ in 0..12 {
                let mut some = |n| (below(2) == 0).then(|| below(n) as f64);
                let (as_of_valid, as_of_tx, start) = (some(10), some(10), some(10));
                let valid_between = start.map(|a| (a, a + below(4) as f64));
                let tt = TimeTravel { as_of_valid, as_of_tx, valid_between };
                let (now, present) = (below(12) as f64, !tt.is_active());
                let known = |bt: &Bitemporal| {
                    as_of_tx.is_none_or(|t| bt.tx_time <= t)
                        && as_of_valid.is_none_or(|v| bt.valid_from <= v && v < bt.valid_to)
                };
                let overlaps = |bt: &Bitemporal, a: f64, b: f64| {
                    bt.valid_from < bt.valid_to && bt.valid_from <= b && bt.valid_to > a
                };
                let mut want = Vec::new();
                for (slot, memory) in model.iter().enumerate() {
                    let Some((fact, bt)) = memory else { continue };
                    if !known(bt) || (present && bt.valid_to <= now) || valid_between.is_some_and(|(a, b)| !overlaps(bt, a, b)) {
                        continue;
                    }
                    let rank = |slot: usize, bt: &Bitemporal| {
                        (bt.valid_from as u64, bt.tx_time as u64, slot)
                    };
                    let newer = model.iter().enumerate().any(|(other, m)| {
                        m.as_ref().is_some_and(|(f, o)| {
                            f == fact && known(o) && rank(other, o) > rank(slot, bt)
                                && valid_between.is_none_or(|(_, b)| o.valid_from <= b)
                                && (!present || now < o.valid_to && (o.valid_from <= now || o.valid_from <= o.tx_time))
                        })
                    });
                    let all_count = valid_between.is_some() && as_of_valid.is_none();
                    want.push((slot as u128, *fact != 0 && newer && !all_count));
                }
                let everything = HybridWeights { graph: 1.0, ..Default::default() };
                let hits = idx.search_time_travel("note", &one_hot(0), now, 100, everything, tt);
                let mut got: Vec<_> = hits.iter().map(|h| (h.memory_id.0, h.superseded)).collect();
                got.sort_unstable();
                assert_eq!(got, want, "{tt:?} at {now} in {model:?}");
                // Walks go through what is not superseded, and all of it shares one entity.
                for hit in idx.search_time_travel("Hub", &[], now, 100, everything, tt) {
                    assert_eq!(hit.graph_score > 0.0, !hit.superseded, "{tt:?} in {model:?}");
                }
            }
        }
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

        // The extras come after everything that version 0.2.0 reads.
        assert_eq!(rec.encode_with(&Extras::default()), bytes);
        let sample_prov = Provenance::seal(
            crate::security::ProvenanceDraft::new(
                crate::security::TrustTier::HumanSigned,
                "user:cli",
            )
            .with_branch(3),
            rec.agent_id,
            rec.memory_id,
            b"sample persisted text",
            None,
        );
        for hyperbolic in [None, Some(None), Some(Some(0.0)), Some(Some(10.5))] {
            for scope in ["", "Überwald", "HYP1"] {
                for provenance in [None, Some(sample_prov.clone())] {
                    let extras = Extras {
                        hyperbolic,
                        scope: scope.into(),
                        provenance,
                    };
                    let longer = rec.encode_with(&extras);
                    assert_eq!(longer.len(), bytes.len() + extras.len());
                    assert!(longer.starts_with(&bytes));
                    let (back, found) = CognitiveRecord::decode_with(&longer).unwrap();
                    assert_eq!((back.bitemporal, &found), (rec.bitemporal, &extras));
                    if extras.len() > 0 {
                        assert!(CognitiveRecord::decode(&longer[..longer.len() - 1]).is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn decode_bounds_entity_capacity_by_remaining_bytes() {
        let mut bytes = vec![0u8; 53];
        bytes[0..4].copy_from_slice(COG_MAGIC);
        bytes[51..53].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(CognitiveRecord::decode(&bytes).is_none());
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

    #[test]
    fn session_and_abstention_caches_invalidate_on_all_mutations() {
        use crate::retrieval::{PredicateRule, Reason};

        let mut idx = AgentCognitiveIndex::new();
        let w = HybridWeights::default();
        let cov = TypedCoverageConfig {
            target_entity_type: Some("person".into()),
            ..Default::default()
        };

        // 1. Insert first memory in #eng slack burst, warm session cache.
        idx.insert_with_context(
            mid(1),
            "alpha rollout planning",
            &one_hot(0),
            &[],
            1e-9,
            1.0,
            100.0,
            None,
            "#eng",
            "slack",
            false,
            HashMap::from([("person".into(), vec!["alice".into()])]),
            vec!["alice".into()],
        );
        let h1 = idx.search_session_hybrid("alpha rollout", &one_hot(0), 200.0, 5, w, &cov, false, 3600.0);
        assert_eq!(h1.len(), 1);
        assert_eq!(h1[0].memory_id, mid(1));

        // 2. Insert a second memory in the same burst -> cache must invalidate and expand it.
        idx.insert_with_context(
            mid(2),
            "unrelated follow up message",
            &one_hot(1),
            &[],
            1e-9,
            1.0,
            200.0,
            None,
            "#eng",
            "slack",
            false,
            HashMap::new(),
            vec!["bob".into()],
        );
        let h2 = idx.search_session_hybrid("alpha rollout", &one_hot(0), 300.0, 5, w, &cov, false, 3600.0);
        assert!(h2.iter().any(|h| h.memory_id == mid(2)), "cached session missed new burst member");

        // 3. Different gap_secs (50s < 100s gap) must re-segment without stale cache.
        let h_tight = idx.search_session_hybrid("alpha rollout", &one_hot(0), 300.0, 5, w, &cov, false, 50.0);
        assert_eq!(h_tight[0].memory_id, mid(1));

        // 4. attach_context flipping mid(2) to external must take effect on cached session search.
        idx.attach_context(mid(2), "#other", "doc", true, HashMap::new(), vec![]);
        let h_after_ctx =
            idx.search_session_hybrid("alpha rollout", &one_hot(0), 300.0, 5, w, &cov, false, 3600.0);
        assert_eq!(h_after_ctx[0].memory_id, mid(1));

        // 5. Delete mid(2) -> must disappear from cached session search.
        assert!(idx.delete(mid(2)));
        let h_after_del =
            idx.search_session_hybrid("alpha rollout", &one_hot(0), 300.0, 5, w, &cov, false, 3600.0);
        assert!(h_after_del.iter().all(|h| h.memory_id != mid(2)));

        // 6. Warm anchor cache with a constraint schema: "reverted" not yet present -> Abstain(UnsatisfiedConstraint).
        let mut schema = ConstraintSchema::with_default_stopwords();
        schema.predicates.push(PredicateRule::new(
            "reverted",
            vec!["reverted".into()],
            vec![vec!["reverted".into()]],
        ));
        idx.set_constraint_schema(schema.clone());
        let o1 = idx.search_with_abstention("was alpha rollout reverted?", &one_hot(0), 300.0, 5, w, 0.2);
        assert_eq!(o1.decision, AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint));

        // 7. Insert supporting memory in same channel -> anchor cache must invalidate and Answer.
        idx.insert_with_context(
            mid(3),
            "alpha rollout was reverted after latency spike",
            &one_hot(0),
            &[],
            1e-9,
            1.0,
            250.0,
            None,
            "#eng",
            "slack",
            false,
            HashMap::new(),
            vec!["alice".into(), "bob".into()],
        );
        let o2 = idx.search_with_abstention("was alpha rollout reverted?", &one_hot(0), 300.0, 5, w, 0.2);
        assert_eq!(o2.decision, AbstentionDecision::Answer);

        // 8. Updating schema (add role directory) must invalidate anchor cache.
        schema.role_directory.insert("carol".into(), "QA Specialist".into());
        idx.set_constraint_schema(schema);
        let o3 = idx.search_with_abstention(
            "what did the QA Specialist say about alpha rollout?",
            &one_hot(0),
            300.0,
            5,
            w,
            0.2,
        );
        assert_eq!(o3.decision, AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint));

        // 9. attach_context adding carol as speaker must invalidate anchor cache -> Answer.
        idx.attach_context(
            mid(3),
            "#eng",
            "slack",
            false,
            HashMap::new(),
            vec!["alice".into(), "carol".into()],
        );
        let o4 = idx.search_with_abstention(
            "what did the QA Specialist say about alpha rollout?",
            &one_hot(0),
            300.0,
            5,
            w,
            0.2,
        );
        assert_eq!(o4.decision, AbstentionDecision::Answer);

        // 10. Deleting mid(3) must invalidate anchor cache -> back to Abstain.
        assert!(idx.delete(mid(3)));
        let o5 = idx.search_with_abstention(
            "what did the QA Specialist say about alpha rollout?",
            &one_hot(0),
            300.0,
            5,
            w,
            0.2,
        );
        assert_eq!(o5.decision, AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint));
    }

    /// Results stay right when every write drops the caches, but the next search then rebuilds
    /// them from the whole corpus. So this looks at the caches, not at the results.
    #[test]
    fn writes_in_order_keep_the_session_and_anchor_caches() {
        use crate::retrieval::{ConstraintSchema, PredicateRule};

        let mut idx = AgentCognitiveIndex::new();
        // Without a constraint in the question, nothing asks the anchor cache.
        let mut schema = ConstraintSchema::with_default_stopwords();
        schema.predicates.push(PredicateRule::new(
            "reverted",
            vec!["reverted".into()],
            vec![vec!["reverted".into()]],
        ));
        idx.set_constraint_schema(schema);
        let w = HybridWeights::default();
        let cov = TypedCoverageConfig::default();
        let insert = |idx: &mut AgentCognitiveIndex, id: usize| {
            idx.insert_with_context(
                mid(id as u128),
                "alpha rollout went fine",
                &one_hot(0),
                &[],
                1e-9,
                1.0,
                100.0 * id as f64,
                None,
                "#eng",
                "slack",
                false,
                HashMap::new(),
                vec!["alice".into()],
            );
        };
        insert(&mut idx, 1);
        idx.search_session_hybrid("alpha", &one_hot(0), 6000.0, 5, w, &cov, true, 1000.0);
        idx.search_with_abstention("was alpha rollout reverted?", &one_hot(0), 6000.0, 5, w, 0.1);
        assert!(idx.session_cache.get_mut().unwrap().cache.is_some(), "the search built no session cache");
        assert!(idx.anchor_cache.get_mut().unwrap().cache.is_some(), "the search built no anchor cache");
        for id in 2..20 {
            insert(&mut idx, id);
            let session = idx.session_cache.get_mut().unwrap();
            assert!(!session.dirty, "write {id} dropped the session cache");
            let anchor = idx.anchor_cache.get_mut().unwrap();
            assert!(!anchor.dirty, "write {id} dropped the anchor cache");
        }
    }

    #[test]
    fn incremental_session_and_anchor_caches_match_fresh_rebuild_and_isolate_gaps() {
        use crate::retrieval::{ConstraintSchema, PredicateRule};
        use std::sync::Arc;

        let mut schema = ConstraintSchema::with_default_stopwords();
        schema.predicates.push(PredicateRule::new(
            "reverted",
            vec!["reverted".into()],
            vec![vec!["reverted".into()]],
        ));
        let w = HybridWeights::default();
        let cov = TypedCoverageConfig::default();

        // Warm both caches on an initial memory, then append in-order burst members, a new burst
        // past the gap, a singleton non-burst doc, and an out-of-order memory.
        let mut inc = AgentCognitiveIndex::new();
        inc.set_constraint_schema(schema.clone());
        let rows: Vec<(u128, &str, usize, f64, &str, &str, bool)> = vec![
            (1, "alpha rollout started cleanly", 0, 100.0, "#eng", "slack", false),
            (2, "second message in same burst", 1, 200.0, "#eng", "slack", false),
            (3, "later burst after gap with reverted note", 2, 5000.0, "#eng", "slack", true),
            (4, "standalone design doc on alpha", 3, 5100.0, "#docs", "doc", false),
            (5, "out of order backfill message", 4, 150.0, "#eng", "slack", false),
        ];

        for (step, &(id, text, dim_i, t0, ch, kind, ext)) in rows.iter().enumerate() {
            inc.insert_with_context(
                mid(id),
                text,
                &one_hot(dim_i),
                &[],
                1e-9,
                1.0,
                t0,
                None,
                ch,
                kind,
                ext,
                HashMap::from([("topic".into(), vec![format!("t{dim_i}")])]),
                vec!["alice".into()],
            );
            // Query after every single insert to keep both caches warm and exercise incremental updates.
            let got_sess: Vec<u128> = inc
                .search_session_hybrid("alpha rollout", &one_hot(0), 6000.0, 5, w, &cov, true, 1000.0)
                .into_iter()
                .map(|h| h.memory_id.0)
                .collect();
            let got_abst = inc.search_with_abstention(
                "was alpha rollout reverted?",
                &one_hot(0),
                6000.0,
                5,
                w,
                0.1,
            );

            // Compare against a freshly built index with the exact same prefix of rows.
            let mut fresh = AgentCognitiveIndex::new();
            fresh.set_constraint_schema(schema.clone());
            for &(fid, ftext, fdim_i, ft0, fch, fkind, fext) in &rows[..=step] {
                fresh.insert_with_context(
                    mid(fid),
                    ftext,
                    &one_hot(fdim_i),
                    &[],
                    1e-9,
                    1.0,
                    ft0,
                    None,
                    fch,
                    fkind,
                    fext,
                    HashMap::from([("topic".into(), vec![format!("t{fdim_i}")])]),
                    vec!["alice".into()],
                );
            }
            let exp_sess: Vec<u128> = fresh
                .search_session_hybrid("alpha rollout", &one_hot(0), 6000.0, 5, w, &cov, true, 1000.0)
                .into_iter()
                .map(|h| h.memory_id.0)
                .collect();
            let exp_abst = fresh.search_with_abstention(
                "was alpha rollout reverted?",
                &one_hot(0),
                6000.0,
                5,
                w,
                0.1,
            );
            assert_eq!(got_sess, exp_sess, "session mismatch at step {step}");
            assert_eq!(got_abst.decision, exp_abst.decision, "abstention mismatch at step {step}");
        }

        // Concurrent readers with different gap_secs must never observe each other's segmentation.
        let shared = Arc::new(inc);
        let cov_expand = TypedCoverageConfig {
            prefix_k: 1,
            ..TypedCoverageConfig::default()
        };
        let exp_tight: Vec<u128> = shared
            .search_session_hybrid("alpha rollout", &one_hot(0), 6000.0, 5, w, &cov_expand, true, 10.0)
            .into_iter()
            .map(|h| h.memory_id.0)
            .collect();
        let exp_wide: Vec<u128> = shared
            .search_session_hybrid("alpha rollout", &one_hot(0), 6000.0, 5, w, &cov_expand, true, 10_000.0)
            .into_iter()
            .map(|h| h.memory_id.0)
            .collect();
        assert_ne!(exp_tight, exp_wide, "test requires tight and wide gaps to differ");

        std::thread::scope(|s| {
            let a = Arc::clone(&shared);
            let b = Arc::clone(&shared);
            let cov_ref = &cov_expand;
            let t1 = s.spawn(move || {
                for _ in 0..40 {
                    let got: Vec<u128> = a
                        .search_session_hybrid("alpha rollout", &one_hot(0), 6000.0, 5, w, cov_ref, true, 10.0)
                        .into_iter()
                        .map(|h| h.memory_id.0)
                        .collect();
                    assert_eq!(got, exp_tight);
                }
            });
            let t2 = s.spawn(move || {
                for _ in 0..40 {
                    let got: Vec<u128> = b
                        .search_session_hybrid("alpha rollout", &one_hot(0), 6000.0, 5, w, cov_ref, true, 10_000.0)
                        .into_iter()
                        .map(|h| h.memory_id.0)
                        .collect();
                    assert_eq!(got, exp_wide);
                }
            });
            t1.join().unwrap();
            t2.join().unwrap();
        });
    }
}
