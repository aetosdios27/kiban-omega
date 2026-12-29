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
//! Uses parity-split bipartite Personalized PageRank (`p_{t+1} = alpha * s + (1 - alpha) * A^T p_t`)
//! with lone-entity collapsing and active-frontier pruning over flat `Entity <-> MemoryId`
//! adjacency lists and thread-local zero-allocation scratch.

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::HashMap;

use super::names::{Ids, Names};
use super::seismic::FxBuildHasher;
use crate::simd::pocket::prefetch_read;
use crate::simd::select::find_at_least;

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

/// Mass below this is not passed on, which keeps a walk near its seeds.
const EPS: f32 = 1e-5;

/// Set in `entity_at` for an entity that is in one memory only. The other bits are the slot of
/// that memory. Without it they are the number of the entity among the shared ones.
const LONE: u32 = 1 << 31;

/// How much shares may grow from one round to the next before a carried bound has to be raised.
const SLACK: f32 = 1.05;
/// How many memories an entity needs for a walk to try to do without going to all of them.
const HUB: u32 = if cfg!(test) { 4 } else { 256 };
/// Takes more off a bound than rounding can have.
const ROUNDING: f32 = 0.999;
/// The masses of at least this many memories or shared entities do not fit well in the L2 cache.
/// Fewer gain nothing from `push_large`, `pull_large` and `spread_large`.
const LARGE: usize = if cfg!(test) { 64 } else { 200_000 };
/// How many links ahead a node is prefetched.
const AHEAD: usize = 16;

/// Prefetches the node `AHEAD` links after `i`, if there is one.
///
/// # Safety
/// Every link is below the length `base` points into.
#[inline(always)]
unsafe fn prefetch_ahead(base: *const f32, links: &[u32], i: usize) {
    if i + AHEAD < links.len() {
        // SAFETY: the caller's promise, and a prefetch does not fault.
        unsafe { prefetch_read(base.add(links[i + AHEAD] as usize)) };
    }
}

/// Adds `share` to every node in `links`, for a small `at`.
///
/// # Safety
/// Every link is below `at.len()`.
#[inline(always)]
unsafe fn push_small(links: &[u32], share: f32, at: &mut [f32]) {
    debug_assert!(links.iter().all(|&l| (l as usize) < at.len()));
    let (fours, rest) = links.as_chunks::<4>();
    // SAFETY: the caller's promise.
    unsafe {
        for l in fours {
            *at.get_unchecked_mut(l[0] as usize) += share;
            *at.get_unchecked_mut(l[1] as usize) += share;
            *at.get_unchecked_mut(l[2] as usize) += share;
            *at.get_unchecked_mut(l[3] as usize) += share;
        }
        for &l in rest {
            *at.get_unchecked_mut(l as usize) += share;
        }
    }
}

/// Adds `share` to every node in `links`, for a large `at`, prefetching `AHEAD` links ahead.
///
/// # Safety
/// Every link is below `at.len()`.
unsafe fn push_large(links: &[u32], share: f32, at: &mut [f32]) {
    debug_assert!(links.iter().all(|&l| (l as usize) < at.len()));
    let base = at.as_mut_ptr();
    let (fours, rest) = links.as_chunks::<4>();
    let mut i = 0;
    // SAFETY: the caller's promise.
    unsafe {
        for l in fours {
            prefetch_ahead(base.cast_const(), links, i);
            prefetch_ahead(base.cast_const(), links, i + 1);
            prefetch_ahead(base.cast_const(), links, i + 2);
            prefetch_ahead(base.cast_const(), links, i + 3);
            *base.add(l[0] as usize) += share;
            *base.add(l[1] as usize) += share;
            *base.add(l[2] as usize) += share;
            *base.add(l[3] as usize) += share;
            i += 4;
        }
        for (k, &l) in rest.iter().enumerate() {
            prefetch_ahead(base.cast_const(), links, i + k);
            *base.add(l as usize) += share;
        }
    }
}

/// The sum over all nodes in `links`, for a small `at`.
///
/// # Safety
/// Every link is below `at.len()`.
#[inline(always)]
unsafe fn pull_small(links: &[u32], at: &[f32]) -> f32 {
    debug_assert!(links.iter().all(|&l| (l as usize) < at.len()));
    let (fours, rest) = links.as_chunks::<4>();
    // Two sums, so that an addition need not wait for the one before.
    let (mut a, mut b) = (0.0, 0.0);
    // SAFETY: the caller's promise.
    unsafe {
        for l in fours {
            a += *at.get_unchecked(l[0] as usize) + *at.get_unchecked(l[1] as usize);
            b += *at.get_unchecked(l[2] as usize) + *at.get_unchecked(l[3] as usize);
        }
        for &l in rest {
            a += *at.get_unchecked(l as usize);
        }
    }
    a + b
}

/// The sum over all nodes in `links`, for a large `at`, prefetching `AHEAD` links ahead.
///
/// # Safety
/// Every link is below `at.len()`.
unsafe fn pull_large(links: &[u32], at: &[f32]) -> f32 {
    debug_assert!(links.iter().all(|&l| (l as usize) < at.len()));
    let base = at.as_ptr();
    let (fours, rest) = links.as_chunks::<4>();
    // Two sums, so that an addition need not wait for the one before.
    let (mut a, mut b) = (0.0, 0.0);
    let mut i = 0;
    // SAFETY: the caller's promise.
    unsafe {
        for l in fours {
            prefetch_ahead(base, links, i);
            prefetch_ahead(base, links, i + 1);
            prefetch_ahead(base, links, i + 2);
            prefetch_ahead(base, links, i + 3);
            a += *base.add(l[0] as usize) + *base.add(l[1] as usize);
            b += *base.add(l[2] as usize) + *base.add(l[3] as usize);
            i += 4;
        }
        for (k, &l) in rest.iter().enumerate() {
            prefetch_ahead(base, links, i + k);
            a += *base.add(l as usize);
        }
    }
    a + b
}

/// Adds `share` to every node in `links`, noting in `touched` each node that had no mass before.
/// This is for large arrays: the loop has no branch, and it prefetches `AHEAD` links ahead.
///
/// # Safety
/// Every link is below `at.len()`.
unsafe fn spread_large(at: &mut [f32], touched: &mut Vec<u32>, links: &[u32], share: f32) {
    debug_assert!(links.iter().all(|&l| (l as usize) < at.len()));
    touched.reserve(links.len());
    let mut end = touched.len();
    let at_base = at.as_mut_ptr();
    let touched_base = touched.as_mut_ptr();
    // SAFETY: `reserve(links.len())` left room for `links.len()` elements beyond the old length
    // of `touched`. Each link writes one slot before `end` rises, and `end` rises by at most one
    // per link, so the write of every link, including the slot just past the kept elements that
    // the next link may overwrite, is below that room. Every link is a node by the caller's
    // promise, so its offset into `at` is in bounds.
    unsafe {
        for (i, &l) in links.iter().enumerate() {
            if i + AHEAD < links.len() {
                prefetch_read(at_base.add(links[i + AHEAD] as usize));
            }
            let slot = at_base.add(l as usize);
            touched_base.add(end).write(l);
            end += usize::from(*slot == 0.0);
            *slot += share;
        }
        touched.set_len(end);
    }
}

/// The mass on one side of the graph. All zero between walks, and as long as the largest graph
/// this thread has seen needs it.
#[derive(Default)]
struct Mass {
    at: Vec<f32>,
    nodes: usize,
    /// The nodes with mass, unless `everywhere`.
    touched: Vec<u32>,
    /// Too many nodes were about to be touched to note each one: they are searched for instead.
    everywhere: bool,
}

impl Mass {
    /// Empties it, for a graph with this many nodes and about this many additions to come.
    fn start(&mut self, nodes: usize, additions: usize) {
        self.clear();
        if self.at.len() < nodes {
            self.at.resize(nodes, 0.0);
        }
        self.nodes = nodes;
        self.everywhere = additions * 8 >= nodes;
    }

    fn clear(&mut self) {
        if self.everywhere {
            self.at[..self.nodes].fill(0.0);
        } else {
            for &node in &self.touched {
                self.at[node as usize] = 0.0;
            }
        }
        self.touched.clear();
        self.everywhere = false;
    }

    #[inline(always)]
    fn add(&mut self, node: u32, mass: f32) {
        let at = &mut self.at[node as usize];
        if !self.everywhere && *at == 0.0 {
            self.touched.push(node);
        }
        *at += mass;
    }

    /// Adds `share` to every node in `links`. `FAR` is for [`LARGE`] graphs, and gives the same.
    ///
    /// # Safety
    /// Every link is a node.
    #[inline(always)]
    unsafe fn spread<const FAR: bool>(&mut self, links: &[u32], share: f32) {
        if self.everywhere {
            // SAFETY: the caller's promise.
            unsafe {
                if FAR { push_large(links, share, &mut self.at) } else { push_small(links, share, &mut self.at) }
            }
        } else if FAR {
            // SAFETY: the caller's promise.
            unsafe { spread_large(&mut self.at, &mut self.touched, links, share) }
        } else {
            for &l in links {
                self.add(l, share);
            }
        }
    }

    /// Finds the nodes with at least `min`, among those in `seen` if there is one.
    fn at_least(&self, min: f32, seen: Option<&[bool]>, found: &mut Vec<u32>) {
        found.clear();
        if self.everywhere {
            find_at_least(&self.at[..self.nodes], min, seen, found);
        } else {
            let sees = |node: usize| seen.is_none_or(|s| s[node]);
            let over = |node: &u32| self.at[*node as usize] >= min && sees(*node as usize);
            found.extend(self.touched.iter().copied().filter(over));
        }
    }
}

/// A memory the walk starts from, or one with a lone entity the walk starts from. Its mass is
/// added up in every round.
struct Seed {
    memory: u32,
    weight: f32,
    /// How many lone entities it has that the walk does not start from.
    own: f32,
    /// What each of its entities gets from it.
    gives: f32,
    /// What its lone entities return.
    back: f32,
}

/// Reused between walks, so that they allocate nothing.
#[derive(Default)]
struct Walk {
    entities: Mass,
    /// The entities that pass mass on in this round and did in the last one, and what each of
    /// their memories gets.
    active: Vec<u32>,
    before: Vec<u32>,
    share: Vec<f32>,
    /// The entities whose share grew by more than `SLACK`, and by how much more.
    risen: Vec<(u32, f32)>,
    /// The mass on each memory, or something above it: see `walk_from`.
    memories: Mass,
    order: Vec<u32>,
    /// What the lone entities of a memory return to it in this round and in the next.
    back: Mass,
    next_back: Mass,
    /// Which memories take part and how many of them each entity is in (0 if not counted yet), for
    /// a walk that does not see what a normal one sees.
    seen: Vec<bool>,
    degree: Vec<u32>,
}

thread_local! {
    static WALK: Cell<Walk> = Cell::default();
}

/// The memories that take part in a walk, and how many of them each shared entity is in.
enum View<'a> {
    Normal { seen: &'a [bool], degree: &'a [u32] },
    /// Counted when the walk gets to an entity: most walks do not get to all of them.
    Own { seen: &'a [bool], degree: &'a mut [u32] },
}

impl View<'_> {
    fn seen(&self) -> &[bool] {
        let (Self::Normal { seen, .. } | Self::Own { seen, .. }) = self;
        seen
    }

    fn degree(&self) -> &[u32] {
        match self {
            Self::Normal { degree, .. } => degree,
            Self::Own { degree, .. } => degree,
        }
    }
}

/// Where in `mem_links` the shared entities of a memory are. Behind them is room for its lone ones
/// to become shared.
#[derive(Clone, Copy, Debug, Default)]
struct Span {
    start: u32,
    shared: u32,
    lone: u32,
}

/// Schemaless bipartite `Entity <-> MemoryId` graph with Personalized PageRank.
///
/// Three things keep a walk short, and none changes its result:
///
/// - Mass only ever moves from entities to memories and back, so a walk is two independent ones
///   taking turns: the mass on memories after ten steps comes from the entities after nine, those
///   from the memories after eight, and so on. Only that half is walked.
/// - Most entities are in one memory only. What goes there comes back in the next step, so they
///   are just a number on that memory.
/// - After a few steps most masses hardly change. Then it is enough to know which memories may
///   have enough mass to pass on, and to add up only those: see `walk_from`.
#[derive(Clone, Debug)]
pub struct HippoRagGraph {
    entities: Names,
    /// For every one of them its number among the shared ones, or [`LONE`] and its memory.
    entity_at: Vec<u32>,
    /// The memories each shared entity is in.
    entity_links: Vec<Vec<u32>>,
    /// How many of those a normal walk sees.
    entity_degree: Vec<u32>,
    mem_ext_ids: Ids,
    mem_span: Vec<Span>,
    mem_links: Vec<u32>,
    mem_live: Vec<bool>,
    /// Which memories a normal walk sees: the live ones that are not hidden.
    mem_seen: Vec<bool>,
    mem_id_to_slot: HashMap<u64, u32, FxBuildHasher>,
    /// True while `mem_ext_ids[slot] == slot as u64` for every inserted slot.
    sequential_ids: bool,
    edge_count: usize,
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
            entities: Names::default(),
            entity_at: Vec::new(),
            entity_links: Vec::new(),
            entity_degree: Vec::new(),
            mem_ext_ids: Ids::default(),
            mem_span: Vec::new(),
            mem_links: Vec::new(),
            mem_live: Vec::new(),
            mem_seen: Vec::new(),
            mem_id_to_slot: HashMap::with_hasher(FxBuildHasher),
            sequential_ids: true,
            edge_count: 0,
            upsert_scratch: Vec::new(),
        }
    }

    #[inline]
    pub fn num_entities(&self) -> usize {
        self.entities.len()
    }

    #[inline]
    pub fn num_memories(&self) -> usize {
        self.mem_ext_ids.len()
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_count
    }

    /// The shared entities of a memory.
    #[inline(always)]
    fn links_of(&self, slot: u32) -> &[u32] {
        let Span { start, shared, .. } = self.mem_span[slot as usize];
        &self.mem_links[start as usize..][..shared as usize]
    }

    /// The number of an entity, in the one place where it is written down.
    #[inline]
    fn lookup_entity(&self, name: &str) -> Option<&u32> {
        let get = |name: &str| self.entities.find(name).map(|n| &self.entity_at[n as usize]);
        let trimmed = name.trim();
        if trimmed.is_ascii() {
            if !trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
                return get(trimmed);
            }
            if trimmed.len() <= 256 {
                let mut buf = [0u8; 256];
                for (dst, &src) in buf[..trimmed.len()].iter_mut().zip(trimmed.as_bytes()) {
                    *dst = src.to_ascii_lowercase();
                }
                let key = unsafe { std::str::from_utf8_unchecked(&buf[..trimmed.len()]) };
                return get(key);
            }
        }
        get(&trimmed.to_lowercase())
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

    /// Whether a normal walk sees a memory with the entity `name`.
    pub fn contains_seen_entity(&self, name: &str) -> bool {
        self.lookup_entity(name).is_some_and(|&e| match e & LONE {
            0 => self.entity_degree[e as usize] != 0,
            _ => self.mem_seen[(e ^ LONE) as usize],
        })
    }

    /// The memories with the entity `name` that a normal walk sees.
    pub(crate) fn memories_with(&self, name: &str) -> impl Iterator<Item = u64> {
        let (lone, shared) = match self.lookup_entity(name) {
            Some(&e) if e & LONE != 0 => (Some(e ^ LONE), &[][..]),
            Some(&e) => (None, &self.entity_links[e as usize][..]),
            None => (None, &[][..]),
        };
        let all = lone.into_iter().chain(shared.iter().copied()).map(|m| m as usize);
        all.filter(|&m| self.mem_seen[m]).map(|m| self.mem_ext_ids.at(m))
    }

    /// Returns `true` if `name` exists in the graph and is linked to at least one live,
    /// visible memory according to `is_visible`.
    pub fn contains_visible_entity<F>(&self, name: &str, mut is_visible: F) -> bool
    where
        F: FnMut(u64) -> bool,
    {
        let mut sees =
            |m: u32| self.mem_live[m as usize] && is_visible(self.mem_ext_ids.at(m as usize));
        match self.lookup_entity(name) {
            Some(&e) if e & LONE != 0 => sees(e ^ LONE),
            Some(&e) => self.entity_links[e as usize].iter().any(|&m| sees(m)),
            None => false,
        }
    }

    fn materialize_mem_map(&mut self) {
        if !self.sequential_ids {
            return;
        }
        self.sequential_ids = false;
        self.mem_id_to_slot.reserve(self.mem_ext_ids.len());
        for (slot, ext_id) in self.mem_ext_ids.iter().enumerate() {
            self.mem_id_to_slot.insert(ext_id, slot as u32);
        }
    }

    fn new_slot(&mut self, memory_id: u64) -> u32 {
        let slot = self.mem_ext_ids.len() as u32;
        assert!(slot < LONE, "too many memories in one graph");
        self.mem_ext_ids.push(memory_id);
        self.mem_live.push(true);
        self.mem_seen.push(true);
        self.mem_span.push(Span::default());
        slot
    }

    /// Links `memory_id` to both auto-extracted entities from `text` and explicit `entities`.
    pub fn upsert_memory(&mut self, memory_id: u64, text: &str, explicit_entities: &[&str]) {
        let m_slot = if self.sequential_ids && memory_id == self.mem_ext_ids.len() as u64 {
            self.new_slot(memory_id)
        } else {
            if self.sequential_ids {
                self.materialize_mem_map();
            }
            if let Some(&existing) = self.mem_id_to_slot.get(&memory_id) {
                if !self.mem_live[existing as usize] {
                    self.mem_live[existing as usize] = true;
                    self.see(existing, true);
                }
                existing
            } else {
                let slot = self.new_slot(memory_id);
                self.mem_id_to_slot.insert(memory_id, slot);
                slot
            }
        };

        let mut shared = std::mem::take(&mut self.upsert_scratch);
        shared.clear();
        let mut lone = 0;
        let mut link = |graph: &mut Self, name: &str| match graph.entities.find(name).map(|n| &mut graph.entity_at[n as usize]) {
            None => {
                graph.entities.add(name);
                graph.entity_at.push(LONE | m_slot);
                lone += 1;
            }
            Some(&mut at) if at == LONE | m_slot => {}
            Some(at) => {
                if *at & LONE != 0 {
                    let host = *at ^ LONE;
                    *at = graph.entity_links.len() as u32;
                    graph.entity_links.push(vec![host]);
                    graph.entity_degree.push(u32::from(graph.mem_seen[host as usize]));
                    let span = &mut graph.mem_span[host as usize];
                    graph.mem_links[(span.start + span.shared) as usize] = *at;
                    span.shared += 1;
                    span.lone -= 1;
                }
                shared.push(*at);
            }
        };

        if !text.is_empty() {
            for_each_entity(text, |ent| link(self, ent));
        }
        let mut norm_buf = [0u8; 256];
        for &e in explicit_entities {
            let trimmed = e.trim();
            if trimmed.len() < 2 {
                continue;
            }
            if !trimmed.is_ascii() || trimmed.len() > norm_buf.len() {
                let low = trimmed.to_lowercase();
                if low.len() >= 2 {
                    link(self, &low);
                }
            } else if !trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
                link(self, trimmed);
            } else {
                for (dst, &src) in norm_buf[..trimmed.len()].iter_mut().zip(trimmed.as_bytes()) {
                    *dst = src.to_ascii_lowercase();
                }
                link(self, unsafe { std::str::from_utf8_unchecked(&norm_buf[..trimmed.len()]) });
            }
        }

        shared.sort_unstable();
        shared.dedup();
        let old = self.mem_span[m_slot as usize];
        if old.shared > 0 {
            let links = self.links_of(m_slot);
            shared.retain(|e| !links.contains(e));
        }
        if lone > 0 || !shared.is_empty() {
            // The links of a memory are in one piece, so more of them means a new place.
            let start = self.mem_links.len();
            let from = old.start as usize;
            let span = Span {
                start: start as u32,
                shared: old.shared + shared.len() as u32,
                lone: old.lone + lone,
            };
            self.mem_links.extend_from_within(from..from + old.shared as usize);
            self.mem_links.extend_from_slice(&shared);
            self.mem_links.resize(start + (span.shared + span.lone) as usize, 0);
            assert!(self.mem_links.len() <= u32::MAX as usize, "too many links in one graph");
            self.mem_span[m_slot as usize] = span;
            self.edge_count += shared.len() + lone as usize;
            let seen = u32::from(self.mem_seen[m_slot as usize]);
            for &e in &shared {
                self.entity_links[e as usize].push(m_slot);
                self.entity_degree[e as usize] += seen;
            }
        }
        self.upsert_scratch = shared;
    }

    fn see(&mut self, slot: u32, seen: bool) {
        if std::mem::replace(&mut self.mem_seen[slot as usize], seen) == seen {
            return;
        }
        let Span { start, shared, .. } = self.mem_span[slot as usize];
        for &e in &self.mem_links[start as usize..][..shared as usize] {
            let degree = &mut self.entity_degree[e as usize];
            *degree = if seen { *degree + 1 } else { *degree - 1 };
        }
    }

    /// Takes a live memory out of normal walks, or puts it back. Walks that bring their own idea
    /// of what is visible still reach it.
    pub fn set_hidden(&mut self, memory_id: u64, hidden: bool) {
        if let Some(slot) = self.lookup_mem_slot(memory_id)
            && self.mem_live[slot as usize]
        {
            self.see(slot, !hidden);
        }
    }

    /// Takes `memory_id` out of every walk.
    pub fn delete_memory(&mut self, memory_id: u64) -> bool {
        if let Some(slot) = self.lookup_mem_slot(memory_id)
            && std::mem::replace(&mut self.mem_live[slot as usize], false)
        {
            self.see(slot, false);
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
        self.walk(seed_entities, &[], top_k, 10, 0.20, Some(is_visible))
    }

    /// Runs `iterations` steps of sparse Personalized PageRank with teleport probability `alpha`
    /// over the bipartite `Entity <-> Memory` graph.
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
        self.walk(seed_entities, seed_memories, k, iterations, alpha, None::<fn(u64) -> bool>)
    }

    /// Visibility-gated sparse Personalized PageRank over the bipartite `Entity <-> Memory` graph.
    ///
    /// Any memory `doc_id` with `!is_visible(doc_id)` is completely excluded from the random walk:
    /// - It is never seeded and receives strictly `0.0` probability mass,
    /// - Entity -> Memory transitions are re-normalized strictly over visible neighbor memories,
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
        self.walk(seed_entities, seed_memories, k, iterations, alpha, Some(is_visible))
    }

    fn walk<S: AsRef<str>, F: FnMut(u64) -> bool>(
        &self,
        seed_entities: &[S],
        seed_memories: &[(u64, f32)],
        k: usize,
        iterations: usize,
        alpha: f32,
        is_visible: Option<F>,
    ) -> Vec<PprHit> {
        if k == 0 || (self.edge_count == 0 && seed_memories.is_empty()) {
            return Vec::new();
        }
        // Not borrowed but taken: `is_visible` may well run a walk of its own.
        let mut w = WALK.take();
        let (mut seen, mut degree) = (std::mem::take(&mut w.seen), std::mem::take(&mut w.degree));
        let view = match is_visible {
            None => View::Normal { seen: &self.mem_seen, degree: &self.entity_degree },
            Some(mut is_visible) => {
                let ids = self.mem_live.iter().zip(self.mem_ext_ids.iter());
                seen.clear();
                seen.extend(ids.map(|(&live, id)| live && is_visible(id)));
                degree.clear();
                degree.resize(self.entity_links.len(), 0);
                View::Own { seen: &seen, degree: &mut degree }
            }
        };
        let hits = self.walk_among(view, seed_entities, seed_memories, k, iterations, alpha, &mut w);
        (w.seen, w.degree) = (seen, degree);
        WALK.set(w);
        hits
    }

    /// Makes sure that the degrees of `entities` are counted.
    fn count_degrees(&self, view: &mut View, entities: &[u32]) {
        if let View::Own { seen, degree } = view {
            for &e in entities {
                let degree = &mut degree[e as usize];
                if *degree == 0 {
                    let links = &self.entity_links[e as usize];
                    *degree = links.iter().map(|&m| u32::from(seen[m as usize])).sum();
                }
            }
        }
    }

    /// Weighs the seeds, walks and names the best.
    #[allow(clippy::too_many_arguments)]
    fn walk_among<S: AsRef<str>>(
        &self,
        mut view: View,
        seed_entities: &[S],
        seed_memories: &[(u64, f32)],
        k: usize,
        iterations: usize,
        alpha: f32,
        w: &mut Walk,
    ) -> Vec<PprHit> {
        let seed = |memory, weight| Seed { memory, weight, own: 0.0, gives: 0.0, back: 0.0 };
        let mut seeds: Vec<Seed> = Vec::with_capacity(seed_memories.len());
        let mut entities: Vec<(&u32, f32)> = Vec::with_capacity(seed_entities.len());
        let mut total = 0.0f32;
        for name in seed_entities {
            if let Some(e) = self.lookup_entity(name.as_ref()) {
                let degree = if e & LONE != 0 {
                    u32::from(view.seen()[(e ^ LONE) as usize])
                } else {
                    self.count_degrees(&mut view, &[*e]);
                    view.degree()[*e as usize]
                };
                if degree > 0 {
                    let weight = 1.0 / (degree as f32).sqrt();
                    entities.push((e, weight));
                    total += weight;
                }
            }
        }
        for &(id, weight) in seed_memories {
            if weight > 0.0
                && let Some(slot) = self.lookup_mem_slot(id)
                && view.seen()[slot as usize]
            {
                seeds.push(seed(slot, weight));
                total += weight;
            }
        }
        if total <= 0.0 {
            return Vec::new();
        }

        // Every seed once. The place of an entity's number tells it from all others.
        let share = |weight: &mut f32| *weight /= total;
        entities.iter_mut().for_each(|(_, weight)| share(weight));
        entities.sort_unstable_by_key(|&(e, _)| std::ptr::from_ref(e));
        entities.dedup_by(|b, a| std::ptr::eq(a.0, b.0) && { a.1 += b.1; true });
        let (lone, shared): (Vec<_>, Vec<_>) =
            entities.into_iter().map(|(&e, weight)| (e, weight)).partition(|(e, _)| e & LONE != 0);
        seeds.iter_mut().for_each(|s| share(&mut s.weight));
        seeds.extend(lone.iter().map(|&(e, _)| seed(e ^ LONE, 0.0)));
        seeds.sort_unstable_by_key(|s| s.memory);
        seeds.dedup_by(|b, a| a.memory == b.memory && { a.weight += b.weight; true });
        for s in &mut seeds {
            s.own = self.mem_span[s.memory as usize].lone as f32;
        }
        let lone: Vec<(usize, f32)> = lone
            .into_iter()
            .map(|(e, weight)| {
                let host = seeds.binary_search_by_key(&(e ^ LONE), |s| s.memory).unwrap();
                seeds[host].own -= 1.0;
                (host, weight)
            })
            .collect();

        // Decided here and not at every memory, so that small graphs do no more work for it.
        let walk = match (self.mem_ext_ids.len() >= LARGE, self.entity_links.len() >= LARGE) {
            (false, false) => Self::walk_from::<false, false>,
            (false, true) => Self::walk_from::<false, true>,
            (true, false) => Self::walk_from::<true, false>,
            (true, true) => Self::walk_from::<true, true>,
        };
        walk(self, view, seeds, &lone, &shared, k, iterations, alpha, w)
            .into_iter()
            .map(|(m, score)| PprHit { memory_id: self.mem_ext_ids.at(m as usize), score })
            .collect()
    }

    /// The walk itself: `iterations` steps from `seeds`, from the lone entities in `lone` (which
    /// seed has it, and its weight) and from the shared ones in `shared`.
    ///
    /// Two steps are a round, first into the entities and then into the memories. In a round that
    /// starts from nothing, every entity gives its share to all its memories, and what they get is
    /// their mass. In one that carries on, `memories` keeps an upper bound from the last round:
    /// it may grow by `SLACK`, and only the entities whose share grew by more than that add the
    /// rest. The memories whose bound reaches `EPS` then ask all their entities what they really
    /// get. Seeds do that in every round, and count as nothing in `memories`.
    #[allow(clippy::too_many_arguments)]
    fn walk_from<const FAR_MEMORIES: bool, const FAR_ENTITIES: bool>(
        &self,
        mut view: View,
        mut seeds: Vec<Seed>,
        lone: &[(usize, f32)],
        shared: &[(u32, f32)],
        k: usize,
        iterations: usize,
        alpha: f32,
        w: &mut Walk,
    ) -> Vec<(u32, f32)> {
        let Walk { entities, active, before, share, risen, memories, order, back, next_back, .. } = w;
        let num_e = self.entity_links.len();
        // Without shared entities nothing leaves the seeds, and nothing else needs room.
        let num_m = if num_e == 0 { 0 } else { self.mem_ext_ids.len() };
        if share.len() < num_e {
            share.resize(num_e, 0.0);
        }
        let stay = 1.0 - alpha;
        let total = |m: u32| {
            let span = self.mem_span[m as usize];
            (span.shared + span.lone) as f32
        };
        // SAFETY (for all of `push`, `pull` and `spread` below): links are only ever made to
        // memories and shared entities that exist, and every array has room for all of them.
        let asked = |m: u32, share: &[f32]| unsafe {
            if FAR_ENTITIES { pull_large(self.links_of(m), share) } else { pull_small(self.links_of(m), share) }
        };
        // What a memory with mass `x` gives to each of its entities, and what lone ones return.
        let gives = |m: u32, x: f32| if x >= EPS { stay * x / total(m).max(1.0) } else { 0.0 };
        let returns = |lone: f32, x: f32| if x >= EPS { lone * (stay * x) } else { 0.0 };

        // What the seeds hold of their weight, apart from what the walk brings them. A memory
        // without entities returns its mass to the seeds, and only seeds ever reach one, so all
        // of that is known without walking.
        let idle: Vec<f32> =
            seeds.iter().filter(|s| total(s.memory) == 0.0).map(|s| s.weight).collect();
        let hold = |held: f32| {
            let left = idle.iter().map(|x| x * held).filter(|&x| x >= EPS).map(|x| stay * x);
            alpha + left.sum::<f32>()
        };
        let mut held = 1.0;

        let seed_links = seeds.iter().map(|s| self.links_of(s.memory).len()).sum::<usize>();
        let seed_links = seed_links + shared.len();
        entities.start(num_e, seed_links);
        if iterations.is_multiple_of(2) && iterations > 0 {
            for s in &mut seeds {
                s.gives = gives(s.memory, s.weight);
                if s.gives > 0.0 {
                    unsafe { entities.spread::<FAR_ENTITIES>(self.links_of(s.memory), s.gives) };
                }
            }
            held = hold(held);
        }
        memories.start(num_m, 0);
        back.start(num_m, 0);
        next_back.start(num_m, 0);
        let mut carried = false;
        // The entities left out of `memories`, and what a memory with all of them gets from them.
        let mut hubs: Vec<u32> = Vec::new();
        let mut from_hubs = 0.0f32;
        // How many links the memories have that passed mass on in the last round.
        let mut last_links = 0;
        for left in (0..iterations.div_ceil(2)).rev() {
            for s in &mut seeds {
                s.back = returns(s.own, s.gives);
            }
            for &(host, weight) in lone {
                seeds[host].back += returns(1.0, seeds[host].gives + held * weight);
            }
            for &(e, weight) in shared {
                entities.add(e, held * weight);
            }
            held = hold(held);

            std::mem::swap(active, before);
            entities.at_least(EPS, None, active);
            for &e in before.iter() {
                if entities.at[e as usize] < EPS {
                    share[e as usize] = 0.0;
                }
            }
            self.count_degrees(&mut view, active);
            let degree = view.degree();
            risen.clear();
            let (mut links, mut risen_links) = (0, 0);
            for &e in active.iter() {
                let degree = degree[e as usize];
                let now = stay * entities.at[e as usize] / degree as f32;
                let more = now - SLACK * std::mem::replace(&mut share[e as usize], now);
                links += degree as usize;
                if more > 0.0 {
                    risen.push((e, more));
                    risen_links += degree as usize;
                }
            }

            // `memories` is no bound after a round that left something out.
            let carries = memories.everywhere && hubs.is_empty() && risen_links + last_links < links;
            let most = if carries { risen_links + last_links } else { links };
            let left_out = self.leave_out(active, share, degree, left == 0, &mut hubs);
            from_hubs = hubs.iter().map(|&e| share[e as usize]).sum();
            if left_out * 2 <= links || links - left_out >= most {
                hubs.clear();
                from_hubs = 0.0;
            }
            carried = carries && hubs.is_empty();
            if carried {
                for x in &mut memories.at[..num_m] {
                    *x *= SLACK;
                }
                for (i, &(e, more)) in risen.iter().enumerate() {
                    if let Some(&(next, _)) = risen.get(i + 4) {
                        prefetch_read(self.entity_links[next as usize].as_ptr());
                    }
                    unsafe { memories.spread::<FAR_MEMORIES>(&self.entity_links[e as usize], more) };
                }
            } else {
                let links = if hubs.is_empty() { links } else { links - left_out };
                memories.start(num_m, links + back.touched.len());
                if back.everywhere {
                    for (x, b) in memories.at[..num_m].iter_mut().zip(&back.at) {
                        *x += b;
                    }
                }
                for &m in &back.touched {
                    memories.add(m, back.at[m as usize]);
                }
                for (i, &e) in active.iter().enumerate() {
                    if let Some(&next) = active.get(i + 4) {
                        prefetch_read(self.entity_links[next as usize].as_ptr());
                    }
                    if !hubs.contains(&e) {
                        unsafe { memories.spread::<FAR_MEMORIES>(&self.entity_links[e as usize], share[e as usize]) };
                    }
                }
            }
            // Whether `memories` has bounds, which `from_hubs` may have to be added to, or masses.
            let bounds = carried || !hubs.is_empty();
            for s in &seeds {
                if let Some(x) = memories.at.get_mut(s.memory as usize) {
                    *x = 0.0;
                }
            }
            if left == 0 {
                break;
            }

            // Whoever has nothing but hubs gets less than `EPS`.
            let least = if bounds { (EPS * ROUNDING - from_hubs).max(f32::MIN_POSITIVE) } else { EPS };
            memories.at_least(least, Some(view.seen()), order);
            entities.start(num_e, seed_links + self.sort_by_links(order, before));
            next_back.start(num_m, order.len());
            last_links = 0;
            for (i, &m) in order.iter().enumerate() {
                if let Some(&next) = order.get(i + 6) {
                    prefetch_read(&self.mem_links[self.mem_span[next as usize].start as usize]);
                }
                let returned = back.at[m as usize];
                let x = if bounds { returned + asked(m, share) } else { memories.at[m as usize] };
                let gives = gives(m, x);
                memories.at[m as usize] = x;
                if gives > 0.0 {
                    let links = self.links_of(m);
                    unsafe { entities.spread::<FAR_ENTITIES>(links, gives) };
                    last_links += links.len();
                    let returns = returns(self.mem_span[m as usize].lone as f32, gives);
                    if returns > 0.0 {
                        next_back.add(m, returns);
                        // The bound of the next round has to include it.
                        memories.at[m as usize] += (returns / SLACK - returned).max(0.0);
                    }
                }
            }
            for s in &mut seeds {
                s.gives = gives(s.memory, held * s.weight + s.back + asked(s.memory, share));
                if s.gives > 0.0 {
                    unsafe { entities.spread::<FAR_ENTITIES>(self.links_of(s.memory), s.gives) };
                }
            }
            held = hold(held);
            std::mem::swap(back, next_back);
        }

        let mut hits: Vec<(u32, f32)> = Vec::new();
        self.find_best(memories, view.seen(), k, &mut hits);
        if carried || !hubs.is_empty() {
            // There are `k` memories with at least the lowest of these masses. Others need a bound
            // of as much to be better.
            let mass = |m: u32| back.at[m as usize] + asked(m, share);
            let lowest = if hits.len() < k {
                0.0
            } else {
                hits.iter().map(|&(m, _)| mass(m)).fold(f32::INFINITY, f32::min)
            };
            let least = (lowest * ROUNDING - from_hubs).max(f32::MIN_POSITIVE);
            memories.at_least(least, Some(view.seen()), order);
            hits.clear();
            hits.extend(order.iter().map(|&m| (m, mass(m))));
            if let &[hub] = &hubs[..]
                && lowest <= from_hubs
            {
                let no_seed = |m: u32| seeds.binary_search_by_key(&m, |s| s.memory).is_err();
                let new = |m: u32| memories.at[m as usize] == 0.0 && view.seen()[m as usize] && no_seed(m);
                self.first_of(hub, k, new, |m| hits.push((m, from_hubs)));
            }
        }
        let mass = |s: &Seed| held * s.weight + s.back + asked(s.memory, share);
        hits.extend(seeds.iter().map(|s| (s.memory, mass(s))));
        hits.retain(|hit| hit.1 > 0.0);
        self.keep_best(&mut hits, k);
        hits.sort_unstable_by(|a, b| self.best_first(a, b));

        for e in active.drain(..) {
            share[e as usize] = 0.0;
        }
        for mass in [entities, memories, back, next_back] {
            mass.clear();
        }
        hits
    }

    /// Finds the entities with so many memories that it is not worth going to all of them. Those
    /// get so little from all `hubs` together that they pass nothing on, unless they get something
    /// from elsewhere too. In the last round there is at most one, because then the memories that
    /// get nothing else count as well, and with one hub they all get the same. Returns how many
    /// links the hubs have.
    fn leave_out(&self, active: &[u32], share: &[f32], degree: &[u32], last: bool, hubs: &mut Vec<u32>) -> usize {
        hubs.clear();
        hubs.extend(active.iter().copied().filter(|&e| degree[e as usize] >= HUB));
        hubs.sort_unstable_by_key(|&e| std::cmp::Reverse(degree[e as usize]));
        if last {
            hubs.truncate(1);
        } else {
            let mut sum = 0.0;
            let few = hubs.iter().take_while(|&&e| {
                sum += share[e as usize];
                sum < EPS * ROUNDING
            });
            let few = few.count();
            hubs.truncate(few);
        }
        hubs.iter().map(|&e| degree[e as usize] as usize).sum()
    }

    /// Goes through the `k` memories of `entity` with the lowest ids, of those that `counts`.
    fn first_of(&self, entity: u32, k: usize, counts: impl Fn(u32) -> bool, mut each: impl FnMut(u32)) {
        let mut first = std::collections::BinaryHeap::with_capacity(k + 1);
        for &m in &self.entity_links[entity as usize] {
            let id = self.mem_ext_ids.at(m as usize);
            let early = first.len() < k || first.peek().is_some_and(|&(most, _)| id < most);
            if early && counts(m) {
                first.push((id, m));
                if first.len() > k {
                    first.pop();
                }
            }
        }
        first.into_iter().for_each(|(_, m)| each(m));
    }

    /// Puts memories with the same number of links next to each other, so that the CPU can guess
    /// where each loop over them ends. Returns how many links they have.
    fn sort_by_links(&self, memories: &mut Vec<u32>, spare: &mut Vec<u32>) -> usize {
        let len = |m: u32| self.mem_span[m as usize].shared as usize;
        let mut ends = [0usize; 64];
        let mut links = 0;
        for &m in memories.iter() {
            ends[len(m).min(63)] += 1;
            links += len(m);
        }
        let mut end = 0;
        for x in &mut ends {
            end += *x;
            *x = end;
        }
        spare.clear();
        spare.resize(memories.len(), 0);
        for &m in memories.iter().rev() {
            let at = &mut ends[len(m).min(63)];
            *at -= 1;
            spare[*at] = m;
        }
        std::mem::swap(memories, spare);
        links
    }

    fn best_first(&self, a: &(u32, f32), b: &(u32, f32)) -> Ordering {
        let id = |m: u32| self.mem_ext_ids.at(m as usize);
        b.1.total_cmp(&a.1).then_with(|| id(a.0).cmp(&id(b.0)))
    }

    /// Keeps the `k` memories with the most mass, the last of them in the last place.
    fn keep_best(&self, hits: &mut Vec<(u32, f32)>, k: usize) {
        if hits.len() > k {
            hits.select_nth_unstable_by(k - 1, |a, b| self.best_first(a, b));
            hits.truncate(k);
        }
    }

    /// Finds the `k` memories in `seen` with the most mass.
    fn find_best(&self, mass: &Mass, seen: &[bool], k: usize, hits: &mut Vec<(u32, f32)>) {
        let enough = k.saturating_mul(2).saturating_add(64);
        // With less than this a memory is not among the best, and with as much not if its id is
        // higher than `last`.
        let mut min = f32::MIN_POSITIVE;
        let mut last = u64::MAX;
        let mut offer = |min: &mut f32, m: u32, x: f32| {
            if (x > *min || x == *min && self.mem_ext_ids.at(m as usize) <= last) && seen[m as usize] {
                hits.push((m, x));
                if hits.len() >= enough {
                    self.keep_best(hits, k);
                    *min = hits[k - 1].1;
                    last = self.mem_ext_ids.at(hits[k - 1].0 as usize);
                }
            }
        };
        if mass.everywhere {
            for (c, chunk) in mass.at[..mass.nodes].chunks(16).enumerate() {
                if chunk.iter().fold(false, |any, &x| any | (x >= min)) {
                    for (i, &x) in chunk.iter().enumerate() {
                        offer(&mut min, (c * 16 + i) as u32, x);
                    }
                }
            }
        } else {
            for &m in &mass.touched {
                offer(&mut min, m, mass.at[m as usize]);
            }
        }
        self.keep_best(hits, k);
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
        let hits = graph.personalized_pagerank_with_visibility(
            &[], &[(10, 2.0), (20, 3.0), (10, 2.0), (30, 9.0), (99, 9.0)],
            1, 10, 0.2, |id| id != 30,
        );
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].memory_id, 10);
        assert!((hits[0].score - 4.0 / 7.0).abs() < 1e-6);
    }

    /// The old loops, kept as a reference the fast ones have to match bit for bit.
    ///
    /// # Safety
    /// Every link is below `at.len()`.
    unsafe fn plain_push(links: &[u32], share: f32, at: &mut [f32]) {
        debug_assert!(links.iter().all(|&l| (l as usize) < at.len()));
        let (fours, rest) = links.as_chunks::<4>();
        // SAFETY: the caller's promise.
        unsafe {
            for l in fours {
                *at.get_unchecked_mut(l[0] as usize) += share;
                *at.get_unchecked_mut(l[1] as usize) += share;
                *at.get_unchecked_mut(l[2] as usize) += share;
                *at.get_unchecked_mut(l[3] as usize) += share;
            }
            for &l in rest {
                *at.get_unchecked_mut(l as usize) += share;
            }
        }
    }

    /// The old sum, kept as a reference the fast one has to match bit for bit.
    ///
    /// # Safety
    /// Every link is below `at.len()`.
    unsafe fn plain_pull(links: &[u32], at: &[f32]) -> f32 {
        debug_assert!(links.iter().all(|&l| (l as usize) < at.len()));
        let (fours, rest) = links.as_chunks::<4>();
        let (mut a, mut b) = (0.0, 0.0);
        // SAFETY: the caller's promise.
        unsafe {
            for l in fours {
                a += *at.get_unchecked(l[0] as usize) + *at.get_unchecked(l[1] as usize);
                b += *at.get_unchecked(l[2] as usize) + *at.get_unchecked(l[3] as usize);
            }
            for &l in rest {
                a += *at.get_unchecked(l as usize);
            }
        }
        a + b
    }

    /// The old spread, kept as a reference the fast one has to match bit for bit.
    ///
    /// # Safety
    /// Every link is a node in `mass`.
    unsafe fn plain_spread(mass: &mut Mass, links: &[u32], share: f32) {
        if mass.everywhere {
            // SAFETY: the caller's promise.
            unsafe { plain_push(links, share, &mut mass.at) }
        } else {
            for &l in links {
                let at = &mut mass.at[l as usize];
                if !mass.everywhere && *at == 0.0 {
                    mass.touched.push(l);
                }
                *at += share;
            }
        }
    }

    /// The walk spelled out: both sides at every step, nothing left out.
    fn plain_walk(
        links: &[Vec<usize>],
        entities: usize,
        seen: &[bool],
        seed_e: &[usize],
        seed_m: &[(usize, f32)],
        iterations: usize,
        alpha: f32,
    ) -> Vec<f32> {
        let mut degree = vec![0.0f32; entities];
        for (_, l) in links.iter().enumerate().filter(|(m, _)| seen[*m]) {
            l.iter().for_each(|&e| degree[e] += 1.0);
        }
        let (mut se, mut sm) = (vec![0.0f32; entities], vec![0.0f32; links.len()]);
        for &e in seed_e.iter().filter(|&&e| degree[e] > 0.0) {
            se[e] += 1.0 / degree[e].sqrt();
        }
        for &(m, w) in seed_m.iter().filter(|(m, _)| seen[*m]) {
            sm[m] += w;
        }
        let total = se.iter().chain(&sm).sum::<f32>();
        if total <= 0.0 {
            return vec![0.0; links.len()];
        }
        se.iter_mut().chain(&mut sm).for_each(|x| *x /= total);
        let (mut pe, mut pm) = (se.clone(), sm.clone());
        for _ in 0..iterations {
            let (mut ne, mut nm) = (vec![0.0f32; entities], vec![0.0f32; links.len()]);
            let mut lost = 0.0;
            for (m, l) in links.iter().enumerate().filter(|(m, _)| seen[*m]) {
                if pm[m] >= EPS && l.is_empty() {
                    lost += (1.0 - alpha) * pm[m];
                }
                for &e in l {
                    if pm[m] >= EPS {
                        ne[e] += (1.0 - alpha) * pm[m] / l.len() as f32;
                    }
                    if pe[e] >= EPS {
                        nm[m] += (1.0 - alpha) * pe[e] / degree[e];
                    }
                }
            }
            ne.iter_mut().zip(&se).for_each(|(x, s)| *x += (alpha + lost) * s);
            nm.iter_mut().zip(&sm).for_each(|(x, s)| *x += (alpha + lost) * s);
            (pe, pm) = (ne, nm);
        }
        pm
    }

    #[test]
    fn half_the_walk_gives_the_scores_of_all_of_it() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % n
        };
        for case in 0..400 {
            let (memories, entities) = (1 + below(120), 1 + below(60));
            let mut graph = HippoRagGraph::new();
            let mut links = vec![Vec::new(); memories];
            // Some memories get their entities in two goes, and ids are not always in order.
            let id = |m: usize| if case % 3 == 0 { m as u64 * 7 + 5 } else { m as u64 };
            for round in 0..2 {
                for (m, l) in links.iter_mut().enumerate() {
                    if round == 1 && below(4) != 0 {
                        continue;
                    }
                    let n = if below(8) == 0 { 0 } else { below(9) };
                    // Low numbers more often: some entities are in many memories.
                    let mut few = || {
                        let most = 1 + below(entities);
                        below(most)
                    };
                    let new: Vec<usize> = (0..n).map(|_| few()).collect();
                    let names: Vec<String> = new.iter().map(|e| format!("e_{e}")).collect();
                    graph.upsert_memory(id(m), "", &names.iter().map(String::as_str).collect::<Vec<_>>());
                    for e in new {
                        if !l.contains(&e) {
                            l.push(e);
                        }
                    }
                }
            }
            assert_eq!(graph.num_edges(), links.iter().map(Vec::len).sum::<usize>());
            let mut seen = vec![true; memories];
            let mut live = vec![true; memories];
            for _ in 0..below(memories) {
                let m = below(memories);
                match below(3) {
                    0 => {
                        assert_eq!(graph.delete_memory(id(m)), live[m]);
                        (live[m], seen[m]) = (false, false);
                    }
                    // Hiding or showing a deleted memory changes nothing.
                    1 => {
                        graph.set_hidden(id(m), true);
                        seen[m] = false;
                    }
                    _ => {
                        graph.set_hidden(id(m), false);
                        seen[m] = live[m];
                    }
                }
            }
            let seed_e: Vec<usize> = (0..below(4)).map(|_| below(entities)).collect();
            let seed_m: Vec<(usize, f32)> =
                (0..below(5)).map(|_| (below(memories), 0.05 + below(100) as f32 / 100.0)).collect();
            let names: Vec<String> = seed_e.iter().map(|e| format!("E_{e}")).collect();
            let known: Vec<usize> = seed_e
                .iter()
                .copied()
                .filter(|&e| links.iter().any(|l| l.contains(&e)))
                .collect();
            let seeds: Vec<(u64, f32)> = seed_m.iter().map(|&(m, w)| (id(m), w)).collect();
            let iterations = below(12);
            let alpha = [0.2, 0.25, 0.5][below(3)];
            let own: Vec<bool> = live.iter().map(|&l| l && below(3) != 0).collect();

            for (seen, hits) in [
                (&seen, graph.personalized_pagerank(&names, &seeds, memories, iterations, alpha)),
                (
                    &own,
                    graph.personalized_pagerank_with_visibility(
                        &names, &seeds, memories, iterations, alpha,
                        |i| own[(0..memories).find(|&m| id(m) == i).unwrap()],
                    ),
                ),
            ] {
                let want = plain_walk(&links, entities, seen, &known, &seed_m, iterations, alpha);
                for name in &names {
                    let e: usize = name[2..].parse().unwrap();
                    let visible = |s: &[bool]| (0..memories).any(|m| s[m] && links[m].contains(&e));
                    assert_eq!(graph.contains_visible_entity(name, |i| {
                        seen[(0..memories).find(|&m| id(m) == i).unwrap()]
                    }), visible(seen));
                }
                assert_eq!(hits.len(), want.iter().filter(|&&s| s > 0.0).count(), "case {case}");
                assert!(hits.is_sorted_by(|a, b| a.score >= b.score));
                for h in hits {
                    let m = (0..memories).find(|&m| id(m) == h.memory_id).unwrap();
                    assert!(
                        (h.score - want[m]).abs() <= 1e-6 + want[m] * 1e-5,
                        "case {case}, memory {m}: {} instead of {}", h.score, want[m],
                    );
                }
            }
            for e in 0..entities {
                let name = format!("e_{e}");
                let found = (0..memories).any(|m| seen[m] && links[m].contains(&e));
                assert_eq!(graph.contains_seen_entity(&name), found);
            }
        }
    }

    /// Entities that nearly all memories share are left out of a walk. That has to change neither
    /// which memories are the best nor their masses, for walks that see everything or not.
    #[test]
    fn leaving_out_hubs_changes_nothing() {
        const MEMORIES: usize = 20_000;
        const ENTITIES: usize = 400;
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut below = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % n
        };
        for hubs in 0..4 {
            let mut graph = HippoRagGraph::new();
            // Ids fall while slots rise, so that ties are not settled by slot.
            let id = |m: usize| (MEMORIES - m) as u64;
            let links: Vec<Vec<usize>> = (0..MEMORIES)
                .map(|m| {
                    let mut l: Vec<usize> = (0..hubs).filter(|&h| below(10) >= h).collect();
                    let more = below(4);
                    l.extend((0..more).map(|_| 10 + below(ENTITIES - 10)));
                    l.sort_unstable();
                    l.dedup();
                    let names: Vec<String> = l.iter().map(|e| format!("e_{e}")).collect();
                    graph.upsert_memory(id(m), "", &names.iter().map(String::as_str).collect::<Vec<_>>());
                    l
                })
                .collect();
            for case in 0..6 {
                let own: Vec<bool> = (0..MEMORIES).map(|m| case % 2 == 0 || m % 3 != 0).collect();
                let seed_e: Vec<usize> = [vec![], vec![0], vec![20, 1]][case % 3].clone();
                let seed_m: Vec<(usize, f32)> = (0..3).map(|i| (below(MEMORIES), 0.1 + i as f32 / 9.0)).collect();
                let names: Vec<String> = seed_e.iter().map(|e| format!("e_{e}")).collect();
                let seeds: Vec<(u64, f32)> = seed_m.iter().map(|&(m, w)| (id(m), w)).collect();
                let known: Vec<usize> =
                    seed_e.iter().copied().filter(|&e| links.iter().any(|l| l.contains(&e))).collect();
                let want = plain_walk(&links, ENTITIES, &own, &known, &seed_m, 10, 0.2);
                let mut best: Vec<f32> = want.iter().copied().filter(|&s| s > 0.0).collect();
                best.sort_unstable_by(|a, b| b.total_cmp(a));
                for k in [1, 60, 2000] {
                    let hits = if case % 2 == 0 {
                        graph.personalized_pagerank(&names, &seeds, k, 10, 0.2)
                    } else {
                        let sees = |i: u64| own[MEMORIES - i as usize];
                        graph.personalized_pagerank_with_visibility(&names, &seeds, k, 10, 0.2, sees)
                    };
                    assert_eq!(hits.len(), k.min(best.len()), "{hubs} hubs, case {case}, k = {k}");
                    let close = |a: f32, b: f32| (a - b).abs() <= 1e-6 + b * 1e-4;
                    for (h, &best) in hits.iter().zip(&best) {
                        let want = want[MEMORIES - h.memory_id as usize];
                        assert!(close(h.score, want), "{hubs} hubs, case {case}: {} for {want}", h.score);
                        assert!(close(h.score, best), "{hubs} hubs, case {case}: {} for {best}", h.score);
                    }
                    assert!(hits.is_sorted_by(|a, b| {
                        a.score > b.score || a.score == b.score && a.memory_id < b.memory_id
                    }));
                }
            }
        }
    }

    #[test]
    fn edgeless_walk_retains_visible_memory_seeds() {
        let mut graph = HippoRagGraph::new();
        for id in 0..3 {
            graph.upsert_memory(id, "", &[]);
        }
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

    #[test]
    fn spread_matches_plain_below_and_above_large() {
        let mut x = 0x243F_6A88_85A3_08D3u64;
        let mut below = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % n
        };
        for nodes in [LARGE - 16, LARGE, LARGE + 50] {
            for everywhere in [false, true] {
                let additions = if everywhere { nodes } else { 0 };
                let mut fast = Mass::default();
                let mut plain = Mass::default();
                fast.start(nodes, additions);
                plain.start(nodes, additions);
                assert_eq!(fast.everywhere, everywhere);
                for call in 0..300 {
                    let len = if call % 53 == 7 {
                        2_000 + below(3_000)
                    } else if call % 11 == 0 {
                        0
                    } else {
                        below(101)
                    };
                    let links: Vec<u32> = (0..len).map(|_| below(nodes) as u32).collect();
                    let share = match below(10) {
                        0 => 0.0,
                        1 => -0.0,
                        2 => f32::from_bits(1),
                        3 => f32::from_bits(0x007F_FFFF),
                        4 => f32::MIN_POSITIVE,
                        _ => {
                            let mag = (1 + below(1000)) as f32 / 1000.0;
                            if below(2) == 0 { mag } else { -mag }
                        }
                    };
                    // SAFETY: every link is below `nodes`, which is at most `at.len()`.
                    unsafe {
                        if nodes >= LARGE {
                            fast.spread::<true>(&links, share);
                        } else {
                            fast.spread::<false>(&links, share);
                        }
                        plain_spread(&mut plain, &links, share);
                    }
                    assert_eq!(fast.at.len(), plain.at.len());
                    for (i, (a, b)) in fast.at.iter().zip(&plain.at).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "nodes = {nodes}, everywhere = {everywhere}, call = {call}, node = {i}"
                        );
                    }
                    assert_eq!(
                        fast.touched, plain.touched,
                        "nodes = {nodes}, everywhere = {everywhere}, call = {call}"
                    );
                }
            }
        }
    }

    #[test]
    fn pull_matches_plain_below_and_above_large() {
        let mut x = 0x1319_8A2E_0370_7344u64;
        let mut below = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % n
        };
        for nodes in [LARGE - 16, LARGE, LARGE + 50] {
            let at: Vec<f32> = (0..nodes)
                .map(|i| match i % 13 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f32::from_bits(1),
                    3 => f32::from_bits(0x007F_FFFF),
                    4 => f32::MIN_POSITIVE,
                    5 => -1234.5,
                    _ => (below(2_000_000) as f32 - 1_000_000.0) / 7.0,
                })
                .collect();
            for call in 0..250 {
                let len = if call % 53 == 7 {
                    2_000 + below(3_000)
                } else if call % 11 == 0 {
                    0
                } else {
                    below(101)
                };
                let links: Vec<u32> = (0..len).map(|_| below(nodes) as u32).collect();
                // SAFETY: every link is below `nodes`, which is `at.len()`.
                let sums = unsafe { [pull_small(&links, &at), pull_large(&links, &at), plain_pull(&links, &at)] };
                assert_eq!(sums.map(f32::to_bits), [sums[2].to_bits(); 3], "nodes = {nodes}, call = {call}, len = {len}");
            }
        }
    }

    #[test]
    fn walk_matches_plain_walk_below_and_above_large() {
        let mut x = 0xA5A5_5A5A_1234_5678u64;
        let mut below = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % n
        };
        for (memories, entities) in [(20usize, 12usize), (LARGE + 24, LARGE + 16)] {
            let mut graph = HippoRagGraph::new();
            let mut links = Vec::with_capacity(memories);
            for m in 0..memories {
                let mut l = vec![m % entities, (m + 5) % entities];
                let more = below(4);
                l.extend((0..more).map(|_| below(entities)));
                l.sort_unstable();
                l.dedup();
                let names: Vec<String> = l.iter().map(|e| format!("e_{e}")).collect();
                graph.upsert_memory(m as u64, "", &names.iter().map(String::as_str).collect::<Vec<_>>());
                links.push(l);
            }
            if memories >= LARGE {
                assert!(graph.entity_links.len() >= LARGE);
            }
            let seed_e = [0usize, 3];
            let seed_m = vec![(memories / 2, 0.7f32), (memories - 1, 0.3)];
            let names: Vec<String> = seed_e.iter().map(|e| format!("e_{e}")).collect();
            let seeds: Vec<(u64, f32)> = seed_m.iter().map(|&(m, w)| (m as u64, w)).collect();
            let known: Vec<usize> =
                seed_e.iter().copied().filter(|&e| links.iter().any(|l| l.contains(&e))).collect();
            let iterations = 8;
            let alpha = 0.2;
            let want = plain_walk(
                &links,
                entities,
                &vec![true; memories],
                &known,
                &seed_m,
                iterations,
                alpha,
            );
            let hits = graph.personalized_pagerank(&names, &seeds, memories, iterations, alpha);
            let mut want_ids: Vec<u64> =
                (0..memories).filter(|&m| want[m] > 0.0).map(|m| m as u64).collect();
            let mut got_ids: Vec<u64> = hits.iter().map(|h| h.memory_id).collect();
            want_ids.sort_unstable();
            got_ids.sort_unstable();
            assert_eq!(got_ids, want_ids, "memories = {memories}, entities = {entities}");
            assert!(hits.is_sorted_by(|a, b| a.score >= b.score));
            for h in &hits {
                let m = h.memory_id as usize;
                assert!(
                    (h.score - want[m]).abs() <= 1e-6 + want[m] * 1e-5,
                    "memories = {memories}, entities = {entities}, memory {m}: {} instead of {}",
                    h.score,
                    want[m],
                );
            }
        }
    }
}
