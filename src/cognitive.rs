//! Phase V3 — Unified Per-Agent Cognitive Memory Index & Hybrid Retrieval Fusion.
//!
//! Combines all Kiban-Ω cognitive retrieval engines behind one crash-safe facade:
//! - **V1 TurboQuant + QJL** (online `3 b/dim` unbiased vector search)
//! - **V2.1 Seismic** (SIGIR '24 block-summary sparse BM25 over B5 Elias-Fano)
//! - **V2.2 HippoRAG-2** (ICML '25 sparse Personalized PageRank for multi-hop recall)
//! - **Tropical Multi-`λ` Decay** (heterogeneous per-memory exponential decay)
//! - **Knowledge-Update Superseding** (`fact_key` demotion of outdated facts)
//! - **Calibrated Abstention** (score-floor gating for unanswerable queries)

use std::collections::HashMap;

use crate::manifold::MemoryId;
use crate::retrieval::{HippoRagGraph, SeismicIndex, extract_entities};
use crate::vector::{TurboQuantConfig, TurboQuantIndex};

/// Reserved ordered-key prefix used to persist cognitive metadata through the Light-Cone WAL.
pub const COGNITIVE_WAL_PREFIX: &[u8] = b"\x00cog:";
const COG_MAGIC: &[u8; 4] = b"KCG1";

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
        out
    }

    /// Decodes a cognitive sidecar record from bytes written by [`Self::encode`].
    pub fn decode(data: &[u8]) -> Option<Self> {
        if data.len() < 4 + 4 + 16 + 24 + 1 + 2 + 2 + 2 || &data[0..4] != COG_MAGIC {
            return None;
        }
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

        Some(Self {
            agent_id,
            memory_id: MemoryId(mem_raw),
            lambda,
            s0,
            t0,
            fact_key,
            entities,
            embedding,
        })
    }
}

#[derive(Clone, Debug)]
struct MemMeta {
    memory_id: MemoryId,
    lambda: f64,
    s0: f64,
    t0: f64,
    superseded: bool,
}

/// Per-agent hybrid cognitive index (TurboQuant+QJL + Seismic + HippoRAG-2 PPR + Decay + Fact Superseding).
#[derive(Default)]
pub struct AgentCognitiveIndex {
    vector: Option<TurboQuantIndex>,
    seismic: SeismicIndex,
    graph: HippoRagGraph,
    slots: Vec<MemMeta>,
    latest_fact: HashMap<String, usize>,
}

impl AgentCognitiveIndex {
    pub fn new() -> Self {
        Self::default()
    }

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
        let slot = self.slots.len();
        self.slots.push(MemMeta {
            memory_id,
            lambda,
            s0,
            t0,
            superseded: false,
        });

        // Knowledge-update superseding: mark older record with same fact_key as superseded
        if let Some(fk) = fact_key {
            let key = fk.trim().to_lowercase();
            if !key.is_empty() {
                if let Some(&old_slot) = self.latest_fact.get(&key) {
                    // Only supersede if newer or equal timestamp
                    if t0 >= self.slots[old_slot].t0 {
                        self.slots[old_slot].superseded = true;
                        self.latest_fact.insert(key, slot);
                    } else {
                        self.slots[slot].superseded = true;
                    }
                } else {
                    self.latest_fact.insert(key, slot);
                }
            }
        }

        if !embedding.is_empty() {
            let vec_idx = self.vector.get_or_insert_with(|| {
                TurboQuantIndex::new(TurboQuantConfig::new(embedding.len(), 2, true))
            });
            if vec_idx.dim() == embedding.len() {
                vec_idx.upsert(slot as u64, embedding);
            }
        }

        if !text.is_empty() {
            self.seismic.insert(slot as u64, text);
        }
        self.graph.upsert_memory(slot as u64, text, entities);
    }

    pub fn seal(&mut self) {
        self.seismic.seal();
    }

    pub fn search(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
    ) -> Vec<CognitiveHit> {
        if k == 0 || self.slots.is_empty() {
            return Vec::new();
        }
        let cand_k = (k * 6).max(32);

        // 1. Semantic (TurboQuant + QJL)
        let mut sem_scores: HashMap<usize, f32> = HashMap::new();
        let mut max_sem = 0.0f32;
        if let Some(ref vidx) = self.vector
            && !query_embedding.is_empty()
            && vidx.dim() == query_embedding.len()
        {
            for h in vidx.search(query_embedding, cand_k, (cand_k * 2).max(64)) {
                let s = h.score.max(0.0);
                if s > max_sem {
                    max_sem = s;
                }
                sem_scores.insert(h.id as usize, s);
            }
        }

        // 2. Lexical (Seismic BM25 over Elias-Fano)
        let mut lex_scores: HashMap<usize, f32> = HashMap::new();
        let mut max_lex = 0.0f32;
        if !query_text.is_empty() {
            let (hits, _) = self.seismic.search(query_text, cand_k, true);
            for h in hits {
                if h.score > max_lex {
                    max_lex = h.score;
                }
                lex_scores.insert(h.id as usize, h.score);
            }
        }

        // 3. Multi-hop Associative Graph (HippoRAG-2 Sparse PPR)
        let seed_ents = extract_entities(query_text);
        let any_ent_matched = seed_ents.iter().any(|e| self.graph.contains_entity(e));
        let mut seed_mems: Vec<(u64, f32)> = Vec::new();
        // Only seed PPR from semantic/lexical hits when they clear minimal relevance,
        // and keep their weight modest when explicit query entities matched the graph
        // so 2-hop/3-hop entity paths aren't drowned out by generic lexical matches.
        let mem_seed_weight = if any_ent_matched { 0.15 } else { 0.5 };
        if max_sem >= 0.30 {
            let mut top_sem: Vec<(usize, f32)> = sem_scores.iter().map(|(&i, &s)| (i, s)).collect();
            top_sem.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (slot, s) in top_sem.into_iter().take(3) {
                seed_mems.push((slot as u64, mem_seed_weight * (s / max_sem)));
            }
        }
        if max_lex > 0.0 {
            let mut top_lex: Vec<(usize, f32)> = lex_scores.iter().map(|(&i, &s)| (i, s)).collect();
            top_lex.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (slot, s) in top_lex.into_iter().take(3) {
                seed_mems.push((slot as u64, mem_seed_weight * (s / max_lex)));
            }
        }
        let ppr_hits = self
            .graph
            .personalized_pagerank(&seed_ents, &seed_mems, cand_k, 10, 0.20);
        let mut graph_scores: HashMap<usize, f32> = HashMap::new();
        let mut max_graph = 0.0f32;
        for h in ppr_hits {
            if h.score > max_graph {
                max_graph = h.score;
            }
            graph_scores.insert(h.memory_id as usize, h.score);
        }

        // Calibrated abstention check: if raw evidence across all modalities is below floor, abstain!
        if weights.abstention_threshold > 0.0 {
            let raw_evidence = max_sem
                .max((max_lex / 8.0).min(1.0))
                .max(if any_ent_matched { max_graph } else { 0.0 });
            if raw_evidence < weights.abstention_threshold {
                return Vec::new();
            }
        }

        // Gather union of all candidate slots
        let mut cands: HashMap<usize, ()> = HashMap::new();
        for &s in sem_scores.keys() {
            cands.insert(s, ());
        }
        for &s in lex_scores.keys() {
            cands.insert(s, ());
        }
        for &s in graph_scores.keys() {
            cands.insert(s, ());
        }

        // Compute heterogeneous exponential temporal decay score for candidates
        let mut temp_scores: HashMap<usize, f32> = HashMap::with_capacity(cands.len());
        let mut max_temp = 0.0f32;
        for &slot in cands.keys() {
            let m = &self.slots[slot];
            let dt = (now_t - m.t0).max(0.0);
            let decayed = (m.s0 * (-m.lambda * dt).exp()) as f32;
            if decayed > max_temp {
                max_temp = decayed;
            }
            temp_scores.insert(slot, decayed);
        }

        // Fuse normalized scores + apply knowledge-update superseding penalty
        let mut out: Vec<CognitiveHit> = Vec::with_capacity(cands.len());
        for slot in cands.into_keys() {
            let m = &self.slots[slot];
            let s_sem = if max_sem > 0.0 {
                sem_scores.get(&slot).copied().unwrap_or(0.0) / max_sem
            } else {
                0.0
            };
            let s_lex = if max_lex > 0.0 {
                lex_scores.get(&slot).copied().unwrap_or(0.0) / max_lex
            } else {
                0.0
            };
            let s_graph = if max_graph > 0.0 {
                graph_scores.get(&slot).copied().unwrap_or(0.0) / max_graph
            } else {
                0.0
            };
            let s_temp = if max_temp > 0.0 {
                temp_scores.get(&slot).copied().unwrap_or(0.0) / max_temp
            } else {
                0.0
            };

            let mut total = weights.semantic * s_sem
                + weights.lexical * s_lex
                + weights.graph * s_graph
                + weights.temporal * s_temp;

            if m.superseded {
                total *= weights.supersede_penalty;
            }

            out.push(CognitiveHit {
                memory_id: m.memory_id,
                score: total,
                semantic_score: s_sem,
                lexical_score: s_lex,
                graph_score: s_graph,
                temporal_score: s_temp,
                superseded: m.superseded,
            });
        }

        out.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.memory_id.0.cmp(&b.memory_id.0))
        });
        out.truncate(k);
        out
    }
}
