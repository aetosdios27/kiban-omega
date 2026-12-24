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
//! Uses adaptive sparse-to-fused-dense Personalized PageRank (`p_{t+1} = alpha * s + (1 - alpha) * A^T p_t`)
//! over bipartite `Entity <-> MemoryId` adjacency lists / CSR with thread-local zero-allocation scratch.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;

use super::seismic::FxBuildHasher;

#[inline]
fn is_entity_split_byte(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b',' | b';' | b'(' | b')' | b'[' | b']' | b'"' | b'\'')
}

#[inline]
fn is_entity_trim_byte(b: u8) -> bool {
    matches!(b, b'.' | b'!' | b'?' | b':')
}

#[inline]
fn trim_ascii_punct(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if is_entity_trim_byte(first) {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if is_entity_trim_byte(last) {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

#[inline]
fn emit_ascii_lower<F: FnMut(&str)>(slice: &[u8], emit: &mut F) {
    if slice.len() <= 256 {
        let mut buf = [0u8; 256];
        for (dst, &src) in buf[..slice.len()].iter_mut().zip(slice) {
            *dst = src.to_ascii_lowercase();
        }
        // SAFETY: all bytes are ASCII.
        let s = unsafe { std::str::from_utf8_unchecked(&buf[..slice.len()]) };
        emit(s);
    } else {
        let mut s = String::with_capacity(slice.len());
        for &b in slice {
            s.push(b.to_ascii_lowercase() as char);
        }
        emit(&s);
    }
}

/// Zero-allocation streaming entity extractor (may emit duplicates; callers deduplicate).
/// Matches [`extract_entities`] semantics identically.
pub(crate) fn for_each_entity<F: FnMut(&str)>(text: &str, mut emit: F) {
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let n = bytes.len();

        // Collect token spans with a tiny 3-slot sliding window (zero Vec allocation!).
        let mut cursor = 0usize;
        let fetch = |cur: &mut usize| -> Option<(usize, usize)> {
            while *cur < n && is_entity_split_byte(bytes[*cur]) {
                *cur += 1;
            }
            if *cur >= n {
                return None;
            }
            let start = *cur;
            while *cur < n && !is_entity_split_byte(bytes[*cur]) {
                *cur += 1;
            }
            Some((start, *cur))
        };

        let mut win: [Option<(usize, usize)>; 3] =
            [fetch(&mut cursor), fetch(&mut cursor), fetch(&mut cursor)];

        let mut phrase_buf = [0u8; 256];
        let mut phrase_overflow = String::new();

        while let Some((s0, e0)) = win[0] {
            let raw = trim_ascii_punct(&bytes[s0..e0]);
            if raw.len() < 2 {
                win[0] = win[1];
                win[1] = win[2];
                win[2] = fetch(&mut cursor);
                continue;
            }
            let is_cap = raw[0].is_ascii_uppercase();
            if is_cap {
                // Merge up to 3 consecutive capitalized tokens into a phrase.
                let mut count = 1usize;
                let mut raws: [&[u8]; 3] = [raw, &[], &[]];
                for slot in 1..3 {
                    if let Some((sj, ej)) = win[slot] {
                        let next_raw = trim_ascii_punct(&bytes[sj..ej]);
                        if next_raw.len() >= 2 && next_raw[0].is_ascii_uppercase() {
                            raws[slot] = next_raw;
                            count += 1;
                            continue;
                        }
                    }
                    break;
                }

                let total_len: usize =
                    raws[..count].iter().map(|r| r.len()).sum::<usize>() + (count - 1);
                if total_len <= phrase_buf.len() {
                    let mut off = 0usize;
                    for (idx, r) in raws[..count].iter().enumerate() {
                        if idx > 0 {
                            phrase_buf[off] = b' ';
                            off += 1;
                        }
                        for &b in *r {
                            phrase_buf[off] = b.to_ascii_lowercase();
                            off += 1;
                        }
                    }
                    // SAFETY: all bytes are ASCII.
                    let phrase = unsafe { std::str::from_utf8_unchecked(&phrase_buf[..off]) };
                    if !is_common_sentence_starter(phrase) {
                        emit(phrase);
                    }
                } else {
                    phrase_overflow.clear();
                    for (idx, r) in raws[..count].iter().enumerate() {
                        if idx > 0 {
                            phrase_overflow.push(' ');
                        }
                        for &b in *r {
                            phrase_overflow.push(b.to_ascii_lowercase() as char);
                        }
                    }
                    if !is_common_sentence_starter(&phrase_overflow) {
                        emit(&phrase_overflow);
                    }
                }

                // Also emit individual capitalized words (>= 3 bytes) when part of a multi-word phrase.
                if count > 1 {
                    for r in &raws[..count] {
                        if r.len() >= 3 {
                            if r.len() <= phrase_buf.len() {
                                for (dst, &src) in phrase_buf[..r.len()].iter_mut().zip(*r) {
                                    *dst = src.to_ascii_lowercase();
                                }
                                let w = unsafe {
                                    std::str::from_utf8_unchecked(&phrase_buf[..r.len()])
                                };
                                if !is_common_sentence_starter(w) {
                                    emit(w);
                                }
                            } else {
                                phrase_overflow.clear();
                                for &b in *r {
                                    phrase_overflow.push(b.to_ascii_lowercase() as char);
                                }
                                if !is_common_sentence_starter(&phrase_overflow) {
                                    emit(&phrase_overflow);
                                }
                            }
                        }
                    }
                }

                // Advance window by `count`
                match count {
                    1 => {
                        win[0] = win[1];
                        win[1] = win[2];
                        win[2] = fetch(&mut cursor);
                    }
                    2 => {
                        win[0] = win[2];
                        win[1] = fetch(&mut cursor);
                        win[2] = fetch(&mut cursor);
                    }
                    _ => {
                        win[0] = fetch(&mut cursor);
                        win[1] = fetch(&mut cursor);
                        win[2] = fetch(&mut cursor);
                    }
                }
                continue;
            } else {
                let has_internal_cap = raw[1..].iter().any(|b| b.is_ascii_uppercase());
                let has_code_sep =
                    raw[0] == b'@' || raw.contains(&b'_') || raw.windows(2).any(|w| w == b"::");
                if has_internal_cap || has_code_sep {
                    emit_ascii_lower(raw, &mut emit);
                }
                win[0] = win[1];
                win[1] = win[2];
                win[2] = fetch(&mut cursor);
            }
        }
        return;
    }

    // Unicode fallback (exact original semantics).
    let tokens: Vec<&str> = text
        .split(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '"' | '\'')
        })
        .filter(|s| !s.is_empty())
        .collect();

    let mut i = 0usize;
    let mut phrase = String::new();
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
            phrase.clear();
            for ch in raw.chars() {
                for lc in ch.to_lowercase() {
                    phrase.push(lc);
                }
            }
            let mut j = i + 1;
            while j < tokens.len() && j < i + 3 {
                let next_raw = tokens[j].trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ':'));
                if next_raw.len() >= 2 && next_raw.chars().next().unwrap().is_uppercase() {
                    phrase.push(' ');
                    for ch in next_raw.chars() {
                        for lc in ch.to_lowercase() {
                            phrase.push(lc);
                        }
                    }
                    j += 1;
                } else {
                    break;
                }
            }
            if !is_common_sentence_starter(&phrase) {
                emit(&phrase);
            }
            if j > i + 1 {
                for tok in &tokens[i..j] {
                    let w = tok
                        .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ':'))
                        .to_lowercase();
                    if w.len() >= 3 && !is_common_sentence_starter(&w) {
                        emit(&w);
                    }
                }
            }
            i = j;
            continue;
        } else if has_internal_cap || has_code_sep {
            let low = raw.to_lowercase();
            emit(&low);
        }
        i += 1;
    }
}

/// Fast deterministic entity extractor for agent memories (zero LLM required):
/// extracts capitalized proper nouns/phrases, `snake_case` / `camelCase` identifiers,
/// `key:value` tags, and explicit handles, normalized to lowercase.
pub fn extract_entities(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for_each_entity(text, |ent| out.push(ent.to_string()));
    out.sort_unstable();
    out.dedup();
    out
}

#[inline]
fn is_common_sentence_starter(s: &str) -> bool {
    // Longest starter is "assistant" (9 bytes).
    if s.len() > 9 {
        return false;
    }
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

/// Reusable thread-local scratch buffers so PPR executes with zero per-query allocations.
struct PprScratch {
    p_e: Vec<f32>,
    next_e: Vec<f32>,
    p_m: Vec<f32>,
    next_m: Vec<f32>,
    scaled_m: Vec<f32>,
    active_e: Vec<u32>,
    next_active_e: Vec<u32>,
    active_m: Vec<u32>,
    next_active_m: Vec<u32>,
    vis_cache: Vec<u8>,
    vis_stamp: Vec<u32>,
    ent_degree: Vec<f32>,
    ent_deg_stamp: Vec<u32>,
    epoch: u32,
    seed_e: Vec<(u32, f32)>,
    seed_m: Vec<(u32, f32)>,
}

impl PprScratch {
    fn new() -> Self {
        Self {
            p_e: Vec::new(),
            next_e: Vec::new(),
            p_m: Vec::new(),
            next_m: Vec::new(),
            scaled_m: Vec::new(),
            active_e: Vec::with_capacity(256),
            next_active_e: Vec::with_capacity(256),
            active_m: Vec::with_capacity(256),
            next_active_m: Vec::with_capacity(256),
            vis_cache: Vec::new(),
            vis_stamp: Vec::new(),
            ent_degree: Vec::new(),
            ent_deg_stamp: Vec::new(),
            epoch: 0,
            seed_e: Vec::with_capacity(16),
            seed_m: Vec::with_capacity(16),
        }
    }

    #[inline]
    fn prepare(&mut self, num_e: usize, num_m: usize) -> u32 {
        if self.p_e.len() < num_e {
            self.p_e.resize(num_e, 0.0);
            self.next_e.resize(num_e, 0.0);
            self.ent_degree.resize(num_e, 0.0);
            self.ent_deg_stamp.resize(num_e, 0);
        }
        if self.p_m.len() < num_m {
            self.p_m.resize(num_m, 0.0);
            self.next_m.resize(num_m, 0.0);
            self.scaled_m.resize(num_m, 0.0);
            self.vis_cache.resize(num_m, 0);
            self.vis_stamp.resize(num_m, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.vis_stamp.fill(0);
            self.ent_deg_stamp.fill(0);
            self.epoch = 1;
        }
        self.active_e.clear();
        self.next_active_e.clear();
        self.active_m.clear();
        self.next_active_m.clear();
        self.epoch
    }
}

thread_local! {
    static PPR_SCRATCH: RefCell<PprScratch> = RefCell::new(PprScratch::new());
}

#[inline]
fn ppr_hit_is_worse(a: PprHit, b: PprHit) -> bool {
    match a.score.total_cmp(&b.score) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => a.memory_id > b.memory_id,
    }
}

#[inline]
fn ppr_heap_push(heap: &mut Vec<PprHit>, k: usize, cand: PprHit) {
    if heap.len() < k {
        let mut idx = heap.len();
        heap.push(cand);
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            if ppr_hit_is_worse(heap[idx], heap[parent]) {
                heap.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    } else if ppr_hit_is_worse(heap[0], cand) {
        heap[0] = cand;
        let len = heap.len();
        let mut idx = 0usize;
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let smallest = if right < len && ppr_hit_is_worse(heap[right], heap[left]) {
                right
            } else {
                left
            };
            if ppr_hit_is_worse(heap[smallest], heap[idx]) {
                heap.swap(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }
}

/// Fused single-pass CSR/slice kernel for one entity: pulls `scaled_m` into `acc` while
/// scattering `share_e` into `next_m` (4x unrolled, branchless).
#[inline]
fn fused_pull_push(nbrs: &[u32], scaled_m: &[f32], next_m: &mut [f32], share_e: f32) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let (chunks, rem) = nbrs.as_chunks::<4>();
    for ch in chunks {
        let m0 = ch[0] as usize;
        let m1 = ch[1] as usize;
        let m2 = ch[2] as usize;
        let m3 = ch[3] as usize;
        {
            acc0 += scaled_m[m0];
            acc1 += scaled_m[m1];
            acc2 += scaled_m[m2];
            acc3 += scaled_m[m3];
            next_m[m0] += share_e;
            next_m[m1] += share_e;
            next_m[m2] += share_e;
            next_m[m3] += share_e;
        }
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    for &m in rem {
        let mi = m as usize;
        {
            acc += scaled_m[mi];
            next_m[mi] += share_e;
        }
    }
    acc
}

/// Read-only 4x-unrolled pull of `scaled_m` for an entity with `p_e[e] < eps`.
#[inline]
fn pull_only(nbrs: &[u32], scaled_m: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let (chunks, rem) = nbrs.as_chunks::<4>();
    for ch in chunks {
        {
            acc0 += scaled_m[ch[0] as usize];
            acc1 += scaled_m[ch[1] as usize];
            acc2 += scaled_m[ch[2] as usize];
            acc3 += scaled_m[ch[3] as usize];
        }
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    for &m in rem {
        {
            acc += scaled_m[m as usize];
        }
    }
    acc
}

/// Write-only 4x-unrolled push of `share_e` into `next_m` (used on final iteration when `next_e` is unused).
#[inline]
fn push_only(nbrs: &[u32], next_m: &mut [f32], share_e: f32) {
    let (chunks, rem) = nbrs.as_chunks::<4>();
    for ch in chunks {
        {
            next_m[ch[0] as usize] += share_e;
            next_m[ch[1] as usize] += share_e;
            next_m[ch[2] as usize] += share_e;
            next_m[ch[3] as usize] += share_e;
        }
    }
    for &m in rem {
        {
            next_m[m as usize] += share_e;
        }
    }
}

/// Schemaless bipartite `Entity <-> MemoryId` graph with adaptive sparse/fused-CSR Personalized PageRank.
#[derive(Clone, Debug)]
pub struct HippoRagGraph {
    entity_to_id: HashMap<String, u32, FxBuildHasher>,
    entity_adj: Vec<Vec<u32>>,
    /// Precomputed `1.0 / entity_adj[e].len() as f32` (exact when all memories are visible).
    entity_degree: Vec<f32>,
    mem_ext_ids: Vec<u64>,
    /// `1` if live, `0` if deleted.
    mem_live: Vec<u8>,
    dead_count: usize,
    mem_adj: Vec<Vec<u32>>,
    /// Precomputed `1.0 / mem_adj[m].len() as f32` (or `0.0` if degree 0).
    mem_degree: Vec<f32>,
    mem_id_to_slot: HashMap<u64, u32, FxBuildHasher>,
    /// True while `mem_ext_ids[slot] == slot as u64` for every inserted slot.
    sequential_ids: bool,
    edge_count: usize,
    /// Compact CSR representation populated by [`Self::seal`] for zero-pointer-chase PPR.
    csr_valid: bool,
    entity_csr_off: Vec<u32>,
    entity_csr_nbrs: Vec<u32>,
    mem_csr_off: Vec<u32>,
    mem_csr_nbrs: Vec<u32>,
    /// Reusable scratch buffer for `upsert_memory`.
    upsert_scratch: Vec<u32>,
}

impl Default for HippoRagGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl HippoRagGraph {
    pub fn new() -> Self {
        Self {
            entity_to_id: HashMap::with_hasher(FxBuildHasher),
            entity_adj: Vec::new(),
            entity_degree: Vec::new(),
            mem_ext_ids: Vec::new(),
            mem_live: Vec::new(),
            dead_count: 0,
            mem_adj: Vec::new(),
            mem_degree: Vec::new(),
            mem_id_to_slot: HashMap::with_hasher(FxBuildHasher),
            sequential_ids: true,
            edge_count: 0,
            csr_valid: false,
            entity_csr_off: Vec::new(),
            entity_csr_nbrs: Vec::new(),
            mem_csr_off: Vec::new(),
            mem_csr_nbrs: Vec::new(),
            upsert_scratch: Vec::new(),
        }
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

    /// Builds flat CSR adjacency arrays so subsequent PPR queries avoid pointer chasing across
    /// per-node `Vec<u32>` allocations.
    pub fn seal(&mut self) {
        if self.csr_valid {
            return;
        }
        let num_e = self.entity_adj.len();
        let num_m = self.mem_adj.len();

        self.entity_csr_off.clear();
        self.entity_csr_off.reserve(num_e + 1);
        self.entity_csr_nbrs.clear();
        self.entity_csr_nbrs.reserve(self.edge_count);
        self.entity_csr_off.push(0);
        for adj in &self.entity_adj {
            self.entity_csr_nbrs.extend_from_slice(adj);
            self.entity_csr_off.push(self.entity_csr_nbrs.len() as u32);
        }

        self.mem_csr_off.clear();
        self.mem_csr_off.reserve(num_m + 1);
        self.mem_csr_nbrs.clear();
        self.mem_csr_nbrs.reserve(self.edge_count);
        self.mem_csr_off.push(0);
        for adj in &self.mem_adj {
            self.mem_csr_nbrs.extend_from_slice(adj);
            self.mem_csr_off.push(self.mem_csr_nbrs.len() as u32);
        }

        self.csr_valid = true;
    }

    #[inline]
    fn entity_neighbors(&self, e_id: usize) -> &[u32] {
        if self.csr_valid {
            let s = self.entity_csr_off[e_id] as usize;
            let e = self.entity_csr_off[e_id + 1] as usize;
            self.entity_csr_nbrs.get(s..e).unwrap()
        } else {
            self.entity_adj.get(e_id).unwrap()
        }
    }

    #[inline]
    fn mem_neighbors(&self, m_slot: usize) -> &[u32] {
        if self.csr_valid {
            let s = self.mem_csr_off[m_slot] as usize;
            let e = self.mem_csr_off[m_slot + 1] as usize;
            self.mem_csr_nbrs.get(s..e).unwrap()
        } else {
            self.mem_adj.get(m_slot).unwrap()
        }
    }

    #[inline]
    fn lookup_entity(&self, name: &str) -> Option<u32> {
        let trimmed = name.trim();
        if trimmed.is_ascii() {
            if !trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
                return self.entity_to_id.get(trimmed).copied();
            }
            if trimmed.len() <= 256 {
                let mut buf = [0u8; 256];
                for (dst, &src) in buf[..trimmed.len()].iter_mut().zip(trimmed.as_bytes()) {
                    *dst = src.to_ascii_lowercase();
                }
                let key = unsafe { std::str::from_utf8_unchecked(&buf[..trimmed.len()]) };
                return self.entity_to_id.get(key).copied();
            }
        }
        let key = trimmed.to_lowercase();
        self.entity_to_id.get(&key).copied()
    }

    #[inline]
    fn lookup_mem_slot(&self, memory_id: u64) -> Option<u32> {
        if self.sequential_ids {
            let s = memory_id as usize;
            if s < self.mem_ext_ids.len() {
                Some(s as u32)
            } else {
                None
            }
        } else {
            self.mem_id_to_slot.get(&memory_id).copied()
        }
    }

    #[inline]
    pub fn contains_entity(&self, name: &str) -> bool {
        self.lookup_entity(name).is_some()
    }

    /// Returns `true` if `name` exists in the graph and is linked to at least one live,
    /// visible memory according to `is_visible`.
    pub fn contains_visible_entity<F>(&self, name: &str, mut is_visible: F) -> bool
    where
        F: FnMut(u64) -> bool,
    {
        let Some(e_id) = self.lookup_entity(name) else {
            return false;
        };
        self.entity_neighbors(e_id as usize).iter().any(|&m_slot| {
            self.mem_live[m_slot as usize] != 0 && is_visible(self.mem_ext_ids[m_slot as usize])
        })
    }

    fn materialize_mem_map(&mut self) {
        if !self.sequential_ids {
            return;
        }
        self.sequential_ids = false;
        self.mem_id_to_slot.reserve(self.mem_ext_ids.len());
        for (slot, &ext_id) in self.mem_ext_ids.iter().enumerate() {
            self.mem_id_to_slot.insert(ext_id, slot as u32);
        }
    }

    #[inline]
    fn intern_entity_normalized(&mut self, norm: &str) -> u32 {
        if let Some(&id) = self.entity_to_id.get(norm) {
            return id;
        }
        let id = self.entity_adj.len() as u32;
        self.entity_to_id.insert(norm.to_string(), id);
        self.entity_adj.push(Vec::new());
        self.entity_degree.push(0.0);
        id
    }

    /// Links `memory_id` to both auto-extracted entities from `text` and explicit `entities`.
    pub fn upsert_memory(&mut self, memory_id: u64, text: &str, explicit_entities: &[&str]) {
        self.csr_valid = false;
        let (m_slot, is_new) = if self.sequential_ids && memory_id == self.mem_ext_ids.len() as u64
        {
            let s = self.mem_ext_ids.len() as u32;
            self.mem_ext_ids.push(memory_id);
            self.mem_live.push(1);
            self.mem_adj.push(Vec::new());
            self.mem_degree.push(0.0);
            (s, true)
        } else {
            if self.sequential_ids {
                self.materialize_mem_map();
            }
            if let Some(&existing) = self.mem_id_to_slot.get(&memory_id) {
                if self.mem_live[existing as usize] == 0 {
                    self.mem_live[existing as usize] = 1;
                    self.dead_count -= 1;
                }
                (existing, false)
            } else {
                let s = self.mem_ext_ids.len() as u32;
                self.mem_ext_ids.push(memory_id);
                self.mem_live.push(1);
                self.mem_adj.push(Vec::new());
                self.mem_degree.push(0.0);
                self.mem_id_to_slot.insert(memory_id, s);
                (s, true)
            }
        };

        let mut scratch = std::mem::take(&mut self.upsert_scratch);
        scratch.clear();

        if !text.is_empty() {
            for_each_entity(text, |ent| {
                let e_id = self.intern_entity_normalized(ent);
                scratch.push(e_id);
            });
        }
        let mut norm_buf = [0u8; 256];
        for &e in explicit_entities {
            let trimmed = e.trim();
            if trimmed.len() < 2 {
                continue;
            }
            let e_id = if trimmed.is_ascii() {
                if !trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
                    self.intern_entity_normalized(trimmed)
                } else if trimmed.len() <= norm_buf.len() {
                    for (dst, &src) in norm_buf[..trimmed.len()].iter_mut().zip(trimmed.as_bytes())
                    {
                        *dst = src.to_ascii_lowercase();
                    }
                    let s = unsafe { std::str::from_utf8_unchecked(&norm_buf[..trimmed.len()]) };
                    self.intern_entity_normalized(s)
                } else {
                    let low = trimmed.to_lowercase();
                    self.intern_entity_normalized(&low)
                }
            } else {
                let low = trimmed.to_lowercase();
                if low.len() < 2 {
                    continue;
                }
                self.intern_entity_normalized(&low)
            };
            scratch.push(e_id);
        }

        if !scratch.is_empty() {
            scratch.sort_unstable();
            scratch.dedup();

            if is_new {
                let m_list = &mut self.mem_adj[m_slot as usize];
                m_list.extend_from_slice(&scratch);
                self.mem_degree[m_slot as usize] = m_list.len() as f32;
                for &e_id in &scratch {
                    let e_list = &mut self.entity_adj[e_id as usize];
                    e_list.push(m_slot);
                    self.entity_degree[e_id as usize] = e_list.len() as f32;
                }
                self.edge_count += scratch.len();
            } else {
                let m_list = &mut self.mem_adj[m_slot as usize];
                for &e_id in &scratch {
                    if !m_list.contains(&e_id) {
                        m_list.push(e_id);
                        let e_list = &mut self.entity_adj[e_id as usize];
                        e_list.push(m_slot);
                        self.entity_degree[e_id as usize] = e_list.len() as f32;
                        self.edge_count += 1;
                    }
                }
                if !m_list.is_empty() {
                    self.mem_degree[m_slot as usize] = m_list.len() as f32;
                }
            }
        }
        self.upsert_scratch = scratch;
    }

    /// Marks `memory_id` as deleted in `O(1)`.
    pub fn delete_memory(&mut self, memory_id: u64) -> bool {
        if let Some(slot) = self.lookup_mem_slot(memory_id)
            && self.mem_live[slot as usize] != 0
        {
            self.mem_live[slot as usize] = 0;
            self.dead_count += 1;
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
        self.ppr_str_seeds(seed_entities, &[], top_k, 10, 0.20, false, None, is_visible)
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
        let all_visible = self.dead_count == 0;
        let vis_slice = if all_visible {
            None
        } else {
            Some(self.mem_live.as_slice())
        };
        self.ppr_string_seeds(
            seed_entities,
            seed_memories,
            k,
            iterations,
            alpha,
            all_visible,
            vis_slice,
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
        is_visible: F,
    ) -> Vec<PprHit>
    where
        F: FnMut(u64) -> bool,
    {
        self.ppr_string_seeds(
            seed_entities,
            seed_memories,
            k,
            iterations,
            alpha,
            false,
            None,
            is_visible,
        )
    }

    // Without edges every step redistributes all mass to the visible seeds.
    // Avoid growing thread-local scratch to the size of the entire corpus.
    fn dangling_hits(
        &self,
        seeds: &[(u64, f32)],
        k: usize,
        all_visible: bool,
        vis_slice: Option<&[u8]>,
        mut visible: impl FnMut(u64) -> bool,
    ) -> Vec<PprHit> {
        let mut hits: Vec<PprHit> = Vec::with_capacity(seeds.len());
        let mut total = 0.0;
        for &(memory_id, weight) in seeds {
            if weight > 0.0 && let Some(slot) = self.lookup_mem_slot(memory_id) {
                let i = slot as usize;
                if !all_visible && !vis_slice.map_or_else(
                    || self.mem_live[i] != 0 && visible(memory_id),
                    |mask| mask[i] != 0,
                ) {
                    continue;
                }
                total += weight;
                hits.push(PprHit { memory_id, score: weight });
            }
        }
        let mut n = 0;
        for i in 0..hits.len() {
            let id = hits[i].memory_id;
            let score = hits[i].score * total.recip();
            if let Some(hit) = hits[..n].iter_mut().find(|hit| hit.memory_id == id) {
                hit.score += score;
            } else {
                hits[n] = PprHit { memory_id: id, score };
                n += 1;
            }
        }
        hits.truncate(n);
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(k);
        hits
    }

    #[allow(clippy::too_many_arguments)]
    fn ppr_string_seeds<F>(
        &self,
        seed_entities: &[String],
        seed_memories: &[(u64, f32)],
        k: usize,
        iterations: usize,
        alpha: f32,
        all_visible: bool,
        vis_slice: Option<&[u8]>,
        mut is_visible: F,
    ) -> Vec<PprHit>
    where
        F: FnMut(u64) -> bool,
    {
        // Isolated memory seeds still receive dangling mass on every iteration.
        if k == 0
            || self.mem_ext_ids.is_empty()
            || (self.edge_count == 0 && seed_memories.is_empty())
        {
            return Vec::new();
        }
        let num_e = self.entity_adj.len();
        let num_m = self.mem_ext_ids.len();

        // Keep the linear duplicate search bounded for large public seed lists.
        if self.edge_count == 0 && seed_memories.len() <= 32 {
            return self.dangling_hits(seed_memories, k, all_visible, vis_slice, is_visible);
        }

        PPR_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let s = &mut *guard;
            let epoch = s.prepare(num_e, num_m);
            let mut seed_e = std::mem::take(&mut s.seed_e);
            let mut seed_m = std::mem::take(&mut s.seed_m);
            seed_e.clear();
            seed_m.clear();

            let mut total_seed = 0.0f32;
            for e in seed_entities {
                if let Some(e_id) = self.lookup_entity(e) {
                    let degree = self.compute_entity_visible_degree(
                        e_id,
                        all_visible,
                        vis_slice,
                        &mut is_visible,
                        s,
                        epoch,
                    );
                    if degree > 0.0 {
                        let w = 1.0 / degree.sqrt();
                        seed_e.push((e_id, w));
                        total_seed += w;
                    }
                }
            }
            for &(m_ext, w) in seed_memories {
                if w > 0.0
                    && let Some(m_slot) = self.lookup_mem_slot(m_ext)
                    && self.check_vis_cached(
                        m_slot,
                        all_visible,
                        vis_slice,
                        &mut is_visible,
                        s,
                        epoch,
                    )
                {
                    seed_m.push((m_slot, w));
                    total_seed += w;
                }
            }

            let hits = if total_seed <= 0.0 {
                Vec::new()
            } else {
                let inv_tot = 1.0 / total_seed;
                for (_, w) in &mut seed_e {
                    *w *= inv_tot;
                }
                for (_, w) in &mut seed_m {
                    *w *= inv_tot;
                }
                self.run_ppr_core(
                    &seed_e,
                    &seed_m,
                    k,
                    iterations,
                    alpha,
                    all_visible,
                    vis_slice,
                    &mut is_visible,
                    s,
                    epoch,
                )
            };

            s.seed_e = seed_e;
            s.seed_m = seed_m;
            hits
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ppr_str_seeds<F>(
        &self,
        seed_entities: &[&str],
        seed_memories: &[(u64, f32)],
        k: usize,
        iterations: usize,
        alpha: f32,
        all_visible: bool,
        vis_slice: Option<&[u8]>,
        mut is_visible: F,
    ) -> Vec<PprHit>
    where
        F: FnMut(u64) -> bool,
    {
        // Isolated memory seeds still receive dangling mass on every iteration.
        if k == 0
            || self.mem_ext_ids.is_empty()
            || (self.edge_count == 0 && seed_memories.is_empty())
        {
            return Vec::new();
        }
        let num_e = self.entity_adj.len();
        let num_m = self.mem_ext_ids.len();

        // Keep the linear duplicate search bounded for large public seed lists.
        if self.edge_count == 0 && seed_memories.len() <= 32 {
            return self.dangling_hits(seed_memories, k, all_visible, vis_slice, is_visible);
        }

        PPR_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let s = &mut *guard;
            let epoch = s.prepare(num_e, num_m);
            let mut seed_e = std::mem::take(&mut s.seed_e);
            let mut seed_m = std::mem::take(&mut s.seed_m);
            seed_e.clear();
            seed_m.clear();

            let mut total_seed = 0.0f32;
            for &e in seed_entities {
                if let Some(e_id) = self.lookup_entity(e) {
                    let degree = self.compute_entity_visible_degree(
                        e_id,
                        all_visible,
                        vis_slice,
                        &mut is_visible,
                        s,
                        epoch,
                    );
                    if degree > 0.0 {
                        let w = 1.0 / degree.sqrt();
                        seed_e.push((e_id, w));
                        total_seed += w;
                    }
                }
            }
            for &(m_ext, w) in seed_memories {
                if w > 0.0
                    && let Some(m_slot) = self.lookup_mem_slot(m_ext)
                    && self.check_vis_cached(
                        m_slot,
                        all_visible,
                        vis_slice,
                        &mut is_visible,
                        s,
                        epoch,
                    )
                {
                    seed_m.push((m_slot, w));
                    total_seed += w;
                }
            }

            let hits = if total_seed <= 0.0 {
                Vec::new()
            } else {
                let inv_tot = 1.0 / total_seed;
                for (_, w) in &mut seed_e {
                    *w *= inv_tot;
                }
                for (_, w) in &mut seed_m {
                    *w *= inv_tot;
                }
                self.run_ppr_core(
                    &seed_e,
                    &seed_m,
                    k,
                    iterations,
                    alpha,
                    all_visible,
                    vis_slice,
                    &mut is_visible,
                    s,
                    epoch,
                )
            };

            s.seed_e = seed_e;
            s.seed_m = seed_m;
            hits
        })
    }

    #[inline]
    fn check_vis_cached<F: FnMut(u64) -> bool>(
        &self,
        m_slot: u32,
        all_visible: bool,
        vis_slice: Option<&[u8]>,
        is_visible: &mut F,
        s: &mut PprScratch,
        epoch: u32,
    ) -> bool {
        if all_visible {
            return true;
        }
        let idx = m_slot as usize;
        if let Some(vs) = vis_slice {
            return vs[idx] != 0;
        }
        if self.mem_live[idx] == 0 {
            return false;
        }
        if s.vis_stamp[idx] == epoch {
            return s.vis_cache[idx] != 0;
        }
        let v = is_visible(self.mem_ext_ids[idx]);
        {
            s.vis_stamp[idx] = epoch;
            s.vis_cache[idx] = u8::from(v);
        }
        v
    }

    #[inline]
    fn compute_entity_visible_degree<F: FnMut(u64) -> bool>(
        &self,
        e_id: u32,
        all_visible: bool,
        vis_slice: Option<&[u8]>,
        is_visible: &mut F,
        s: &mut PprScratch,
        epoch: u32,
    ) -> f32 {
        let ei = e_id as usize;
        if all_visible {
            return self.entity_degree[ei];
        }
        if s.ent_deg_stamp[ei] == epoch {
            return s.ent_degree[ei];
        }
        let nbrs = self.entity_neighbors(ei);
        let mut vis_count = 0usize;
        if let Some(vs) = vis_slice {
            for &m_slot in nbrs {
                vis_count += usize::from(vs[m_slot as usize] != 0);
            }
        } else {
            for &m_slot in nbrs {
                if self.check_vis_cached(m_slot, false, None, is_visible, s, epoch) {
                    vis_count += 1;
                }
            }
        }
        s.ent_deg_stamp[ei] = epoch;
        s.ent_degree[ei] = vis_count as f32;
        vis_count as f32
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ppr_core<F: FnMut(u64) -> bool>(
        &self,
        seed_e: &[(u32, f32)],
        seed_m: &[(u32, f32)],
        k: usize,
        iterations: usize,
        alpha: f32,
        all_visible: bool,
        vis_slice: Option<&[u8]>,
        is_visible: &mut F,
        s: &mut PprScratch,
        epoch: u32,
    ) -> Vec<PprHit> {
        let num_e = self.entity_adj.len();
        let num_m = self.mem_ext_ids.len();

        for &(e_id, w) in seed_e {
            let slot = s.p_e.get_mut(e_id as usize).unwrap();
            if *slot == 0.0 {
                s.active_e.push(e_id);
            }
            *slot += w;
        }
        for &(m_slot, w) in seed_m {
            let slot = s.p_m.get_mut(m_slot as usize).unwrap();
            if *slot == 0.0 {
                s.active_m.push(m_slot);
            }
            *slot += w;
        }

        let stay = 1.0 - alpha;
        const EPS: f32 = 1e-5;
        let mut went_dense = false;
        let mut dense_first = true;

        for iter in 0..iterations {
            let is_last = iter + 1 == iterations;

            // Adaptive switch to branchless single-pass fused CSR kernel once frontier reaches ~16%.
            if !went_dense
                && num_e > 0
                && num_m > 0
                && (s.active_e.len() * 6 >= num_e || s.active_m.len() * 6 >= num_m)
            {
                went_dense = true;
            }

            if !went_dense {
                // SPARSE FRONTIER MODE: O(active_edges) with cached visible_degree.
                s.next_active_e.clear();
                s.next_active_m.clear();

                for &(e_id, w) in seed_e {
                    let slot = s.next_e.get_mut(e_id as usize).unwrap();
                    if *slot == 0.0 {
                        s.next_active_e.push(e_id);
                    }
                    *slot += alpha * w;
                }
                for &(m_slot, w) in seed_m {
                    let slot = s.next_m.get_mut(m_slot as usize).unwrap();
                    if *slot == 0.0 {
                        s.next_active_m.push(m_slot);
                    }
                    *slot += alpha * w;
                }

                let mut dangling_mass = 0.0f32;
                let n_ae = s.active_e.len();
                for ai in 0..n_ae {
                    let e_id = s.active_e[ai];
                    let ei = e_id as usize;
                    let mass = s.p_e[ei];
                    s.p_e[ei] = 0.0;
                    if mass < EPS {
                        continue;
                    }
                    let degree = self.compute_entity_visible_degree(
                        e_id,
                        all_visible,
                        vis_slice,
                        is_visible,
                        s,
                        epoch,
                    );
                    if degree == 0.0 {
                        dangling_mass += stay * mass;
                        continue;
                    }
                    let share = stay * mass / degree;
                    let nbrs = self.entity_neighbors(ei);
                    if all_visible {
                        for &m_slot in nbrs {
                            let dst = s.next_m.get_mut(m_slot as usize).unwrap();
                            if *dst == 0.0 {
                                s.next_active_m.push(m_slot);
                            }
                            *dst += share;
                        }
                    } else if let Some(vs) = vis_slice {
                        for &m_slot in nbrs {
                            let mi = m_slot as usize;
                            if vs[mi] != 0 {
                                let dst = s.next_m.get_mut(mi).unwrap();
                                if *dst == 0.0 {
                                    s.next_active_m.push(m_slot);
                                }
                                *dst += share;
                            }
                        }
                    } else {
                        for &m_slot in nbrs {
                            if self.check_vis_cached(m_slot, false, None, is_visible, s, epoch) {
                                let dst = s.next_m.get_mut(m_slot as usize).unwrap();
                                if *dst == 0.0 {
                                    s.next_active_m.push(m_slot);
                                }
                                *dst += share;
                            }
                        }
                    }
                }

                let n_am = s.active_m.len();
                for ai in 0..n_am {
                    let m_slot = s.active_m[ai];
                    let mi = m_slot as usize;
                    let mass = s.p_m[mi];
                    s.p_m[mi] = 0.0;
                    if mass < EPS {
                        continue;
                    }
                    let degree = self.mem_degree[mi];
                    if degree == 0.0 {
                        dangling_mass += stay * mass;
                        continue;
                    }
                    if is_last && seed_m.is_empty() {
                        // On the final iteration, next_e is discarded and dangling_mass only
                        // affects next_m if seed_m is non-empty.
                        continue;
                    }
                    if !is_last {
                        let share = stay * mass / degree;
                        let nbrs = self.mem_neighbors(mi);
                        for &e_id in nbrs {
                            let dst = s.next_e.get_mut(e_id as usize).unwrap();
                            if *dst == 0.0 {
                                s.next_active_e.push(e_id);
                            }
                            *dst += share;
                        }
                    }
                }

                if dangling_mass > 0.0 {
                    if !is_last {
                        for &(e_id, w) in seed_e {
                            let slot = s.next_e.get_mut(e_id as usize).unwrap();
                            if *slot == 0.0 {
                                s.next_active_e.push(e_id);
                            }
                            *slot += dangling_mass * w;
                        }
                    }
                    for &(m_slot, w) in seed_m {
                        let slot = s.next_m.get_mut(m_slot as usize).unwrap();
                        if *slot == 0.0 {
                            s.next_active_m.push(m_slot);
                        }
                        *slot += dangling_mass * w;
                    }
                }

                std::mem::swap(&mut s.p_e, &mut s.next_e);
                std::mem::swap(&mut s.p_m, &mut s.next_m);
                std::mem::swap(&mut s.active_e, &mut s.next_active_e);
                std::mem::swap(&mut s.active_m, &mut s.next_active_m);
            } else {
                // FUSED SINGLE-PASS DENSE CSR MODE:
                // Reads ONLY `entity_csr` / `entity_adj` once per iteration, zero branches in
                // inner loop, zero visibility checks in inner loop, zero `mem_adj` reads!
                if !dense_first {
                    s.next_m[..num_m].fill(0.0);
                }
                dense_first = false;

                for &(m_slot, w) in seed_m {
                    s.next_m[m_slot as usize] += alpha * w;
                }

                let mut dangling_mass = 0.0f32;
                let need_next_e = !is_last;

                // Preprocess `p_m` -> `scaled_m` (invisible memories get `0.0` so garbage mass
                // written into `next_m` for invisible slots is completely ignored!).
                if need_next_e || !seed_m.is_empty() {
                    if all_visible {
                        for m in 0..num_m {
                            let mass = s.p_m[m];
                            if mass >= EPS {
                                let degree = self.mem_degree[m];
                                if degree > 0.0 {
                                    s.scaled_m[m] = stay * mass / degree;
                                } else {
                                    dangling_mass += stay * mass;
                                    s.scaled_m[m] = 0.0;
                                }
                            } else {
                                s.scaled_m[m] = 0.0;
                            }
                        }
                    } else if let Some(vs) = vis_slice {
                        for m in 0..num_m {
                            if vs[m] == 0 {
                                s.scaled_m[m] = 0.0;
                                continue;
                            }
                            let mass = s.p_m[m];
                            if mass >= EPS {
                                let degree = self.mem_degree[m];
                                if degree > 0.0 {
                                    s.scaled_m[m] = stay * mass / degree;
                                } else {
                                    dangling_mass += stay * mass;
                                    s.scaled_m[m] = 0.0;
                                }
                            } else {
                                s.scaled_m[m] = 0.0;
                            }
                        }
                    } else {
                        for m in 0..num_m {
                            if !self.check_vis_cached(m as u32, false, None, is_visible, s, epoch) {
                                s.scaled_m[m] = 0.0;
                                continue;
                            }
                            let mass = s.p_m[m];
                            if mass >= EPS {
                                let degree = self.mem_degree[m];
                                if degree > 0.0 {
                                    s.scaled_m[m] = stay * mass / degree;
                                } else {
                                    dangling_mass += stay * mass;
                                    s.scaled_m[m] = 0.0;
                                }
                            } else {
                                s.scaled_m[m] = 0.0;
                            }
                        }
                    }
                }

                // Ensure all entity visible_degree are populated when not `all_visible` (done ONCE per query!).
                if !all_visible {
                    for e in 0..num_e {
                        if s.ent_deg_stamp[e] != epoch {
                            self.compute_entity_visible_degree(
                                e as u32, false, vis_slice, is_visible, s, epoch,
                            );
                        }
                    }
                }

                let degrees: &[f32] = if all_visible {
                    &self.entity_degree[..num_e]
                } else {
                    &s.ent_degree[..num_e]
                };

                if need_next_e {
                    for e in 0..num_e {
                        let mass_e = s.p_e[e];
                        let degree = degrees[e];
                        if degree == 0.0 {
                            if mass_e >= EPS {
                                dangling_mass += stay * mass_e;
                            }
                            s.next_e[e] = 0.0;
                            continue;
                        }
                        let nbrs = self.entity_neighbors(e);
                        let acc = if mass_e >= EPS {
                            let share_e = stay * mass_e / degree;
                            fused_pull_push(nbrs, &s.scaled_m, &mut s.next_m, share_e)
                        } else {
                            pull_only(nbrs, &s.scaled_m)
                        };
                        s.next_e[e] = acc;
                    }
                    for &(e_id, w) in seed_e {
                        s.next_e[e_id as usize] += alpha * w;
                    }
                } else {
                    // Final iteration: only push `entity -> mem` (no pull, no `next_e`!).
                    for e in 0..num_e {
                        let mass_e = s.p_e[e];
                        if mass_e < EPS {
                            continue;
                        }
                        let degree = degrees[e];
                        if degree == 0.0 {
                            dangling_mass += stay * mass_e;
                            continue;
                        }
                        let share_e = stay * mass_e / degree;
                        let nbrs = self.entity_neighbors(e);
                        push_only(nbrs, &mut s.next_m, share_e);
                    }
                }

                if dangling_mass > 0.0 {
                    if need_next_e {
                        for &(e_id, w) in seed_e {
                            s.next_e[e_id as usize] += dangling_mass * w;
                        }
                    }
                    for &(m_slot, w) in seed_m {
                        s.next_m[m_slot as usize] += dangling_mass * w;
                    }
                }

                std::mem::swap(&mut s.p_e, &mut s.next_e);
                std::mem::swap(&mut s.p_m, &mut s.next_m);
            }
        }

        // Extract top-k live visible memories with an O(N log k) binary min-heap.
        let mut heap: Vec<PprHit> = Vec::with_capacity(k);
        if !went_dense {
            let n_am = s.active_m.len();
            for ai in 0..n_am {
                let slot = s.active_m[ai];
                let mi = slot as usize;
                let score = s.p_m[mi];
                s.p_m[mi] = 0.0;
                if score > 0.0
                    && self.check_vis_cached(slot, all_visible, vis_slice, is_visible, s, epoch)
                {
                    ppr_heap_push(
                        &mut heap,
                        k,
                        PprHit {
                            memory_id: self.mem_ext_ids[mi],
                            score,
                        },
                    );
                }
            }
            for &e_id in &s.active_e {
                s.p_e[e_id as usize] = 0.0;
            }
        } else {
            if all_visible {
                for m in 0..num_m {
                    let score = s.p_m[m];
                    if score > 0.0 {
                        ppr_heap_push(
                            &mut heap,
                            k,
                            PprHit {
                                memory_id: self.mem_ext_ids[m],
                                score,
                            },
                        );
                    }
                }
            } else if let Some(vs) = vis_slice {
                for m in 0..num_m {
                    if vs[m] == 0 {
                        continue;
                    }
                    let score = s.p_m[m];
                    if score > 0.0 {
                        ppr_heap_push(
                            &mut heap,
                            k,
                            PprHit {
                                memory_id: self.mem_ext_ids[m],
                                score,
                            },
                        );
                    }
                }
            } else {
                for m in 0..num_m {
                    let score = s.p_m[m];
                    if score > 0.0
                        && self.check_vis_cached(m as u32, false, None, is_visible, s, epoch)
                    {
                        ppr_heap_push(
                            &mut heap,
                            k,
                            PprHit {
                                memory_id: self.mem_ext_ids[m],
                                score,
                            },
                        );
                    }
                }
            }
            // Restore zero-filled scratch invariant for the next query.
            s.p_e[..num_e].fill(0.0);
            s.next_e[..num_e].fill(0.0);
            s.p_m[..num_m].fill(0.0);
            s.next_m[..num_m].fill(0.0);
        }

        heap.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.memory_id.cmp(&b.memory_id))
        });
        heap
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

    #[test]
    fn edgeless_walk_combines_visible_seeds_before_truncation() {
        let mut graph = HippoRagGraph::new();
        for id in [10, 20, 30] {
            graph.upsert_memory(id, "", &[]);
        }
        graph.seal();
        let hits = graph.personalized_pagerank_with_visibility(
            &[], &[(10, 2.0), (20, 3.0), (10, 2.0), (30, 9.0), (99, 9.0)],
            1, 10, 0.2, |id| id != 30,
        );
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].memory_id, 10);
        assert!((hits[0].score - 4.0 / 7.0).abs() < 1e-6);
    }

    #[test]
    fn sealed_graph_accepts_an_isolated_memory() {
        let mut graph = HippoRagGraph::new();
        graph.upsert_memory(0, "", &["lake"]);
        graph.seal();
        graph.upsert_memory(1, "", &[]);
        assert!(graph.mem_neighbors(1).is_empty());
        graph.seal();
        assert!(graph.mem_neighbors(1).is_empty());
    }

    #[test]
    fn edgeless_walk_retains_visible_memory_seeds() {
        let mut graph = HippoRagGraph::new();
        for id in 0..3 {
            graph.upsert_memory(id, "", &[]);
        }
        graph.seal();
        let entities = ["absent".to_owned()];
        assert!(
            graph
                .personalized_pagerank(&entities, &[], 3, 10, 0.2)
                .is_empty()
        );
        let hits = graph.personalized_pagerank_with_visibility(
            &entities,
            &[(0, 1.0), (1, 7.0), (2, 2.0), (0, 1.0)],
            3,
            10,
            0.2,
            |id| id != 1,
        );
        assert_eq!(
            hits.iter()
                .map(|h| (h.memory_id, h.score))
                .collect::<Vec<_>>(),
            [(0, 0.5), (2, 0.5)]
        );
    }
}
