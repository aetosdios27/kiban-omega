//! HippoRAG-2 (ICML '25) Sparse Personalized PageRank over a Schemaless Entity ↔ MemoryId Graph.
//!
//! Enables zero-LLM, sub-millisecond **multi-hop associative recall** across disjoint
//! agent sessions where no single passage contains all query entities:
//!
//! ```text
//! Query("Alice", "Zurich")
//!   -> Entity("alice") -> Memory 1 ("Alice works at Hyperion Labs")
//!   -> Entity("hyperion_labs") -> Memory 2 ("Hyperion Labs moved HQ to Zurich")
//! ```
//!
//! Uses active-frontier sparse PPR (`p_{t+1} = alpha * s + (1 - alpha) * A^T p_t`)
//! over bipartite `Entity <-> MemoryId` adjacency lists so 10 iterations over 50k nodes
//! and 200k edges execute in tens of microseconds.

use std::collections::{HashMap, HashSet};

/// Fast deterministic entity extractor for agent memories (zero LLM required):
/// extracts capitalized proper nouns/phrases, `snake_case` / `camelCase` identifiers,
/// `key:value` tags, and explicit handles, normalized to lowercase.
pub fn extract_entities(text: &str) -> Vec<String> {
    let mut entities: HashSet<String> = HashSet::new();
    let tokens: Vec<&str> = text
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '"' | '\''))
        .filter(|s| !s.is_empty())
        .collect();

    let mut i = 0usize;
    while i < tokens.len() {
        let raw = tokens[i].trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ':'));
        if raw.len() < 2 {
            i += 1;
            continue;
        }
        let first = raw.chars().next().unwrap();
        let is_cap = first.is_uppercase();
        let has_internal_cap = raw.chars().skip(1).any(|c| c.is_uppercase());
        let has_code_sep = raw.contains('_') || raw.contains("::") || raw.starts_with('@');

        if is_cap {
            // Merge consecutive capitalized tokens into a multi-word proper noun (up to 3 words)
            let mut phrase = raw.to_lowercase();
            let mut j = i + 1;
            while j < tokens.len() && j < i + 3 {
                let next_raw =
                    tokens[j].trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ':'));
                if next_raw.len() >= 2 && next_raw.chars().next().unwrap().is_uppercase() {
                    phrase.push(' ');
                    phrase.push_str(&next_raw.to_lowercase());
                    j += 1;
                } else {
                    break;
                }
            }
            if !is_common_sentence_starter(&phrase) {
                entities.insert(phrase);
            }
            // Also index individual capitalized words when part of a multi-word phrase
            if j > i + 1 {
                for tok in &tokens[i..j] {
                    let w = tok
                        .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ':'))
                        .to_lowercase();
                    if w.len() >= 3 && !is_common_sentence_starter(&w) {
                        entities.insert(w);
                    }
                }
            }
            i = j;
            continue;
        } else if has_internal_cap || has_code_sep {
            entities.insert(raw.to_lowercase());
        }
        i += 1;
    }

    let mut out: Vec<String> = entities.into_iter().collect();
    out.sort();
    out
}

#[inline]
fn is_common_sentence_starter(s: &str) -> bool {
    matches!(
        s,
        "the"
            | "this"
            | "that"
            | "what"
            | "where"
            | "when"
            | "which"
            | "who"
            | "how"
            | "why"
            | "yes"
            | "no"
            | "and"
            | "but"
            | "for"
            | "with"
            | "from"
            | "after"
            | "before"
            | "during"
            | "note"
            | "user"
            | "assistant"
    )
}

/// PPR hit returned by [`HippoRagGraph::personalized_pagerank`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PprHit {
    pub memory_id: u64,
    pub score: f32,
}

/// Schemaless bipartite `Entity <-> MemoryId` graph with sparse Personalized PageRank.
#[derive(Clone, Debug, Default)]
pub struct HippoRagGraph {
    entity_to_id: HashMap<String, u32>,
    entity_adj: Vec<Vec<u32>>,
    mem_ext_ids: Vec<u64>,
    mem_live: Vec<bool>,
    mem_adj: Vec<Vec<u32>>,
    mem_id_to_slot: HashMap<u64, u32>,
    edge_count: usize,
}

impl HippoRagGraph {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn num_entities(&self) -> usize {
        self.entity_adj.len()
    }

    #[inline]
    pub fn num_memories(&self) -> usize {
        self.mem_ext_ids.len()
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_count
    }

    #[inline]
    pub fn contains_entity(&self, name: &str) -> bool {
        self.entity_to_id.contains_key(&name.trim().to_lowercase())
    }

    /// Returns `true` if `name` exists in the graph and is linked to at least one live,
    /// visible memory according to `is_visible`.
    pub fn contains_visible_entity<F>(&self, name: &str, mut is_visible: F) -> bool
    where
        F: FnMut(u64) -> bool,
    {
        let key = name.trim().to_lowercase();
        let Some(&e_id) = self.entity_to_id.get(&key) else {
            return false;
        };
        self.entity_adj[e_id as usize].iter().any(|&m_slot| {
            self.mem_live[m_slot as usize] && is_visible(self.mem_ext_ids[m_slot as usize])
        })
    }

    fn intern_entity(&mut self, name: &str) -> u32 {
        let norm = name.trim().to_lowercase();
        if let Some(&id) = self.entity_to_id.get(&norm) {
            return id;
        }
        let id = self.entity_adj.len() as u32;
        self.entity_to_id.insert(norm, id);
        self.entity_adj.push(Vec::new());
        id
    }

    /// Links `memory_id` to both auto-extracted entities from `text` and explicit `entities`.
    pub fn upsert_memory(&mut self, memory_id: u64, text: &str, explicit_entities: &[&str]) {
        let m_slot = if let Some(&existing) = self.mem_id_to_slot.get(&memory_id) {
            self.mem_live[existing as usize] = true;
            existing
        } else {
            let s = self.mem_ext_ids.len() as u32;
            self.mem_ext_ids.push(memory_id);
            self.mem_live.push(true);
            self.mem_adj.push(Vec::new());
            self.mem_id_to_slot.insert(memory_id, s);
            s
        };

        let mut all_ents: HashSet<String> = extract_entities(text).into_iter().collect();
        for &e in explicit_entities {
            let t = e.trim().to_lowercase();
            if t.len() >= 2 {
                all_ents.insert(t);
            }
        }

        for ent in all_ents {
            let e_id = self.intern_entity(&ent);
            let m_list = &mut self.mem_adj[m_slot as usize];
            if !m_list.contains(&e_id) {
                m_list.push(e_id);
                self.entity_adj[e_id as usize].push(m_slot);
                self.edge_count += 1;
            }
        }
    }

    /// Marks `memory_id` as deleted in `O(1)`.
    pub fn delete_memory(&mut self, memory_id: u64) -> bool {
        if let Some(&slot) = self.mem_id_to_slot.get(&memory_id)
            && self.mem_live[slot as usize]
        {
            self.mem_live[slot as usize] = false;
            return true;
        }
        false
    }

    /// Runs sparse Personalized PageRank seeded from `seed_entities` (default 10 iterations,
    /// `alpha = 0.20`) while excluding any memory `doc_id` with `!is_visible(doc_id)` from the
    /// random walk so invisible/future/expired/superseded passages cannot bridge mass.
    pub fn ppr_with_visibility<F>(
        &self,
        seed_entities: &[&str],
        top_k: usize,
        is_visible: F,
    ) -> Vec<PprHit>
    where
        F: FnMut(u64) -> bool,
    {
        let owned: Vec<String> = seed_entities.iter().map(|s| (*s).to_string()).collect();
        self.personalized_pagerank_with_visibility(&owned, &[], top_k, 10, 0.20, is_visible)
    }

    /// Runs `iterations` (default 10) of active-frontier sparse Personalized PageRank
    /// (`alpha = 0.25` teleport probability) over the bipartite `Entity <-> Memory` graph.
    ///
    /// - `seed_entities`: normalized entity strings (e.g. extracted from query text)
    /// - `seed_memories`: `(memory_id, weight)` pairs from top-k dense/lexical retrieval
    ///
    /// Returns top-`k` live memories ranked by stationary PPR mass.
    pub fn personalized_pagerank(
        &self,
        seed_entities: &[String],
        seed_memories: &[(u64, f32)],
        k: usize,
        iterations: usize,
        alpha: f32,
    ) -> Vec<PprHit> {
        self.personalized_pagerank_with_visibility(
            seed_entities,
            seed_memories,
            k,
            iterations,
            alpha,
            |_| true,
        )
    }

    /// Visibility-gated sparse Personalized PageRank over the bipartite `Entity <-> Memory` graph.
    ///
    /// Any memory `doc_id` with `!is_visible(doc_id)` is completely excluded from the random walk:
    /// - It is never seeded and receives strictly `0.0` probability mass,
    /// - Entity -> Memory transitions are re-normalized strictly over visible neighbor memories
    ///   (entities with zero visible memories teleport back to the seed distribution like dangling
    ///   nodes),
    /// - Seed entity degrees are computed strictly over visible neighbors so future/invisible
    ///   memories cannot perturb historical PPR scores or bridge mass across entities.
    pub fn personalized_pagerank_with_visibility<F>(
        &self,
        seed_entities: &[String],
        seed_memories: &[(u64, f32)],
        k: usize,
        iterations: usize,
        alpha: f32,
        mut is_visible: F,
    ) -> Vec<PprHit>
    where
        F: FnMut(u64) -> bool,
    {
        if k == 0 || self.mem_ext_ids.is_empty() {
            return Vec::new();
        }

        let num_e = self.entity_adj.len();
        let num_m = self.mem_ext_ids.len();
        // On-demand visibility cache per memory slot: 0 = unknown, 1 = invisible, 2 = visible.
        let mut vis_cache = vec![0u8; num_m];
        let mut check_vis = |m_slot: u32| -> bool {
            let idx = m_slot as usize;
            if !self.mem_live[idx] {
                return false;
            }
            match vis_cache[idx] {
                2 => true,
                1 => false,
                _ => {
                    let v = is_visible(self.mem_ext_ids[idx]);
                    vis_cache[idx] = if v { 2 } else { 1 };
                    v
                }
            }
        };

        let mut seed_e: Vec<(u32, f32)> = Vec::new();
        let mut seed_m: Vec<(u32, f32)> = Vec::new();
        let mut total_seed = 0.0f32;

        for e in seed_entities {
            let key = e.trim().to_lowercase();
            if let Some(&e_id) = self.entity_to_id.get(&key) {
                let mut vis_deg = 0usize;
                for &m_slot in &self.entity_adj[e_id as usize] {
                    if check_vis(m_slot) {
                        vis_deg += 1;
                    }
                }
                if vis_deg == 0 {
                    continue;
                }
                let w = 1.0 / (vis_deg as f32).sqrt();
                seed_e.push((e_id, w));
                total_seed += w;
            }
        }
        for &(m_ext, w) in seed_memories {
            if w > 0.0
                && let Some(&m_slot) = self.mem_id_to_slot.get(&m_ext)
                && check_vis(m_slot)
            {
                seed_m.push((m_slot, w));
                total_seed += w;
            }
        }
        if total_seed <= 0.0 {
            return Vec::new();
        }

        let inv_tot = 1.0 / total_seed;
        for (_, w) in &mut seed_e {
            *w *= inv_tot;
        }
        for (_, w) in &mut seed_m {
            *w *= inv_tot;
        }

        // Fast path: when the graph has zero entity edges, every memory is a dangling node whose
        // mass teleports strictly back to `seed_m` on every iteration, so the stationary
        // distribution equals the normalized `seed_m` without allocating O(num_m) work buffers.
        if num_e == 0 || self.edge_count == 0 {
            let mut hits: Vec<PprHit> = Vec::with_capacity(seed_m.len());
            for &(m_slot, w) in &seed_m {
                let ext = self.mem_ext_ids[m_slot as usize];
                if let Some(existing) = hits.iter_mut().find(|h| h.memory_id == ext) {
                    existing.score += w;
                } else {
                    hits.push(PprHit {
                        memory_id: ext,
                        score: w,
                    });
                }
            }
            hits.sort_by(|a, b| b.score.total_cmp(&a.score));
            hits.truncate(k);
            return hits;
        }

        // Flat zero-hash buffers + sparse active-node lists for O(active_edges) PPR
        let mut p_e = vec![0.0f32; num_e];
        let mut p_m = vec![0.0f32; num_m];
        let mut next_e = vec![0.0f32; num_e];
        let mut next_m = vec![0.0f32; num_m];
        let mut active_e: Vec<u32> = Vec::with_capacity(256);
        let mut active_m: Vec<u32> = Vec::with_capacity(256);
        let mut next_active_e: Vec<u32> = Vec::with_capacity(256);
        let mut next_active_m: Vec<u32> = Vec::with_capacity(256);

        for &(e_id, w) in &seed_e {
            if p_e[e_id as usize] == 0.0 {
                active_e.push(e_id);
            }
            p_e[e_id as usize] += w;
        }
        for &(m_slot, w) in &seed_m {
            if p_m[m_slot as usize] == 0.0 {
                active_m.push(m_slot);
            }
            p_m[m_slot as usize] += w;
        }

        let stay = 1.0 - alpha;
        let eps = 1e-5f32;

        for _ in 0..iterations {
            next_active_e.clear();
            next_active_m.clear();

            for &(e_id, w) in &seed_e {
                let slot = &mut next_e[e_id as usize];
                if *slot == 0.0 {
                    next_active_e.push(e_id);
                }
                *slot += alpha * w;
            }
            for &(m_slot, w) in &seed_m {
                let slot = &mut next_m[m_slot as usize];
                if *slot == 0.0 {
                    next_active_m.push(m_slot);
                }
                *slot += alpha * w;
            }

            let mut dangling_mass = 0.0f32;

            // Propagate Entity -> visible Memory (strictly re-normalized over visible neighbors)
            for &e_id in &active_e {
                let mass = p_e[e_id as usize];
                p_e[e_id as usize] = 0.0;
                if mass < eps {
                    continue;
                }
                let nbrs = &self.entity_adj[e_id as usize];
                let mut vis_count = 0usize;
                for &m_slot in nbrs {
                    if check_vis(m_slot) {
                        vis_count += 1;
                    }
                }
                if vis_count == 0 {
                    dangling_mass += stay * mass;
                    continue;
                }
                let share = stay * mass / (vis_count as f32);
                for &m_slot in nbrs {
                    if check_vis(m_slot) {
                        let dst = &mut next_m[m_slot as usize];
                        if *dst == 0.0 {
                            next_active_m.push(m_slot);
                        }
                        *dst += share;
                    }
                }
            }

            // Propagate visible Memory -> Entity (invisible memories never enter active_m)
            for &m_slot in &active_m {
                let mass = p_m[m_slot as usize];
                p_m[m_slot as usize] = 0.0;
                if mass < eps {
                    continue;
                }
                let nbrs = &self.mem_adj[m_slot as usize];
                if nbrs.is_empty() {
                    dangling_mass += stay * mass;
                    continue;
                }
                let share = stay * mass / (nbrs.len() as f32);
                for &e_id in nbrs {
                    let dst = &mut next_e[e_id as usize];
                    if *dst == 0.0 {
                        next_active_e.push(e_id);
                    }
                    *dst += share;
                }
            }

            // Teleport dangling-node mass back to the seed distribution
            if dangling_mass > 0.0 {
                for &(e_id, w) in &seed_e {
                    let slot = &mut next_e[e_id as usize];
                    if *slot == 0.0 {
                        next_active_e.push(e_id);
                    }
                    *slot += dangling_mass * w;
                }
                for &(m_slot, w) in &seed_m {
                    let slot = &mut next_m[m_slot as usize];
                    if *slot == 0.0 {
                        next_active_m.push(m_slot);
                    }
                    *slot += dangling_mass * w;
                }
            }

            std::mem::swap(&mut p_e, &mut next_e);
            std::mem::swap(&mut p_m, &mut next_m);
            std::mem::swap(&mut active_e, &mut next_active_e);
            std::mem::swap(&mut active_m, &mut next_active_m);
        }

        let mut hits: Vec<PprHit> = active_m
            .into_iter()
            .filter(|&slot| check_vis(slot) && p_m[slot as usize] > 0.0)
            .map(|slot| PprHit {
                memory_id: self.mem_ext_ids[slot as usize],
                score: p_m[slot as usize],
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.memory_id.cmp(&b.memory_id))
        });
        hits.truncate(k);
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hipporag_ppr_recalls_2hop_and_3hop_disjoint_sessions() {
        let mut g = HippoRagGraph::new();

        // 3-hop chain across completely disjoint sessions:
        // Session 1: Alice -> Project Nebula
        // Session 2: Project Nebula -> Meridian Cluster
        // Session 3: Meridian Cluster -> Zurich Datacenter
        g.upsert_memory(
            1,
            "Alice leads the architecture team for Project Nebula.",
            &["Alice", "Project Nebula"],
        );
        g.upsert_memory(
            2,
            "Project Nebula runs its primary benchmarks on Meridian Cluster.",
            &["Project Nebula", "Meridian Cluster"],
        );
        g.upsert_memory(
            3,
            "Meridian Cluster was migrated to Zurich Datacenter last Tuesday.",
            &["Meridian Cluster", "Zurich Datacenter"],
        );

        // Distractor memories
        for i in 10..60u64 {
            g.upsert_memory(
                i,
                &format!("Bob reviewed routine ticket {i} in London Office."),
                &["Bob", "London Office"],
            );
        }

        // Query mentions ONLY "Alice" — must surface 2-hop (mem 2) and 3-hop (mem 3) above all distractors!
        let hits = g.personalized_pagerank(&["Alice".to_string()], &[], 5, 10, 0.20);
        let ids: Vec<u64> = hits.iter().map(|h| h.memory_id).collect();
        assert_eq!(ids[0], 1, "1-hop direct memory must rank first: {hits:?}");
        assert!(
            ids.contains(&2),
            "2-hop associative memory 2 missing: {hits:?}"
        );
        assert!(
            ids.contains(&3),
            "3-hop associative memory 3 missing: {hits:?}"
        );
    }

    #[test]
    fn ppr_with_visibility_blocks_future_bridge_causality_leak() {
        // T1-only baseline graph: Fact A (Alpha, Bridge) and Fact C (Gamma) are disconnected.
        let mut g_t1 = HippoRagGraph::new();
        g_t1.upsert_memory(1, "", &["Alpha", "Bridge"]);
        g_t1.upsert_memory(3, "", &["Gamma"]);

        // T2 graph adds Bridge Fact B (Bridge, Gamma) connecting A -> Bridge -> B -> Gamma -> C.
        let mut g_t2 = g_t1.clone();
        g_t2.upsert_memory(2, "", &["Bridge", "Gamma"]);

        // Querying g_t2 with visibility restricted to T1 (id != 2):
        // 1. Fact C must receive strictly 0.0 PPR mass (absent from hits).
        // 2. Fact B must receive strictly 0.0 PPR mass.
        // 3. Fact A's score must exactly match the T1-only graph (zero degree/mass perturbation).
        let hits_t1_view = g_t2.ppr_with_visibility(&["Alpha"], 10, |id| id != 2);
        let hits_t1_pure = g_t1.ppr_with_visibility(&["Alpha"], 10, |_| true);

        let score_of = |hits: &[PprHit], id: u64| -> f32 {
            hits.iter()
                .find(|h| h.memory_id == id)
                .map(|h| h.score)
                .unwrap_or(0.0)
        };

        assert!(
            score_of(&hits_t1_view, 1) > 0.0,
            "Fact A must be reachable at T1: {hits_t1_view:?}"
        );
        assert_eq!(
            score_of(&hits_t1_view, 2),
            0.0,
            "Invisible future bridge Fact B must receive 0.0 mass: {hits_t1_view:?}"
        );
        assert_eq!(
            score_of(&hits_t1_view, 3),
            0.0,
            "Disconnected Fact C must receive strictly 0.0 PPR mass at T1 (no causality leak): {hits_t1_view:?}"
        );
        assert!(
            (score_of(&hits_t1_view, 1) - score_of(&hits_t1_pure, 1)).abs() < 1e-6,
            "Future bridge perturbed T1 score: view={} vs pure={}",
            score_of(&hits_t1_view, 1),
            score_of(&hits_t1_pure, 1)
        );

        // Querying g_t2 at T2 (all facts visible): Fact C MUST now receive positive PPR mass via Fact B.
        let hits_t2_view = g_t2.ppr_with_visibility(&["Alpha"], 10, |_| true);
        assert!(
            score_of(&hits_t2_view, 2) > 0.0,
            "Bridge Fact B must receive positive mass at T2: {hits_t2_view:?}"
        );
        assert!(
            score_of(&hits_t2_view, 3) > 0.0,
            "Fact C must receive positive PPR mass at T2 via Fact B: {hits_t2_view:?}"
        );
    }
}
