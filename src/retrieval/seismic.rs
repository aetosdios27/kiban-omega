//! Seismic (SIGIR '24 Best Paper) Block-Summary Sparse Lexical Index over B5 Elias-Fano.
//!
//! Stores BM25/TF-IDF term posting lists partitioned into fixed-size blocks (`BLOCK_SIZE = 64`)
//! with:
//! - B5 [`EliasFano`] monotone compression for each posting list's sorted internal doc-IDs,
//! - Per-block maximum impact upper bound (`block_max_score`) for exact Block-Max WAND /
//!   Seismic early block skipping,
//! - Exact skip-rate telemetry (`blocks_evaluated`, `blocks_skipped`) on every query.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

use super::stem::{stem, stem_ascii_in_place};
use crate::index::EliasFano;

/// Number of postings per Seismic block.
pub const SEISMIC_BLOCK_SIZE: usize = 64;

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const BM25_K1_PLUS_1: f32 = BM25_K1 + 1.0;
const BM25_K1_ONE_MINUS_B: f32 = BM25_K1 * (1.0 - BM25_B);
const BM25_K1_B: f32 = BM25_K1 * BM25_B;

/// Fast non-cryptographic hasher for internal vocabulary / slot maps.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FxBuildHasher;

pub(crate) struct FxHasher {
    hash: u64,
}

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;
    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher { hash: 0 }
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        let mut h = self.hash;
        while bytes.len() >= 8 {
            let v = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            h = (h.rotate_left(5) ^ v).wrapping_mul(FX_K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let v = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            h = (h.rotate_left(5) ^ v).wrapping_mul(FX_K);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(FX_K);
        }
        self.hash = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_K);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

#[inline]
fn keep_term(term: &str) -> bool {
    (2..=48).contains(&term.len()) && !is_stopword(term)
}

/// Zero-allocation streaming tokenizer (ASCII fast path uses stack buffers only;
/// non-ASCII words fall back to Unicode-aware `to_lowercase`).
#[inline]
pub(crate) fn for_each_token<F: FnMut(&str)>(text: &str, mut emit: F) {
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        let mut wbuf = [0u8; 48];
        let mut pbuf = [0u8; 48];

        while i < n {
            while i < n
                && !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            let start = i;
            while i < n
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            if start == i {
                break;
            }
            // Trim leading/trailing joins (`_` and `-`)
            let mut ts = start;
            let mut te = i;
            while ts < te && (bytes[ts] == b'_' || bytes[ts] == b'-') {
                ts += 1;
            }
            while te > ts && (bytes[te - 1] == b'_' || bytes[te - 1] == b'-') {
                te -= 1;
            }
            let wlen = te - ts;
            if wlen < 2 {
                continue;
            }

            let slice = &bytes[ts..te];
            let has_join = slice.iter().any(|&b| b == b'_' || b == b'-');
            if !has_join {
                if wlen <= 48 {
                    for (dst, &src) in wbuf[..wlen].iter_mut().zip(slice) {
                        *dst = src.to_ascii_lowercase();
                    }
                    // SAFETY: all bytes are ASCII.
                    let w = unsafe { std::str::from_utf8_unchecked(&wbuf[..wlen]) };
                    if !is_stopword(w) {
                        let slen = stem_ascii_in_place(&mut wbuf[..wlen]);
                        let stemmed = unsafe { std::str::from_utf8_unchecked(&wbuf[..slen]) };
                        emit(stemmed);
                    }
                }
            } else {
                if wlen <= 48 {
                    for (dst, &src) in wbuf[..wlen].iter_mut().zip(slice) {
                        *dst = src.to_ascii_lowercase();
                    }
                    let w = unsafe { std::str::from_utf8_unchecked(&wbuf[..wlen]) };
                    if !is_stopword(w) {
                        emit(w);
                    }
                }
                let mut ps = 0usize;
                while ps < wlen {
                    let mut pe = ps;
                    while pe < wlen && slice[pe] != b'_' && slice[pe] != b'-' {
                        pe += 1;
                    }
                    let plen = pe - ps;
                    if (2..=48).contains(&plen) {
                        for (dst, &src) in pbuf[..plen].iter_mut().zip(&slice[ps..pe]) {
                            *dst = src.to_ascii_lowercase();
                        }
                        let p = unsafe { std::str::from_utf8_unchecked(&pbuf[..plen]) };
                        if !is_stopword(p) {
                            let slen = stem_ascii_in_place(&mut pbuf[..plen]);
                            let stemmed = unsafe { std::str::from_utf8_unchecked(&pbuf[..slen]) };
                            emit(stemmed);
                        }
                    }
                    ps = pe + 1;
                }
            }
        }
        return;
    }

    let joins = |c| c == '_' || c == '-';
    let mut part_buf = String::with_capacity(32);
    for word in text.split(|c: char| !c.is_alphanumeric() && !joins(c)) {
        let word = word.trim_matches(joins).to_lowercase();
        if word.contains(joins) && keep_term(&word) {
            emit(&word);
        }
        for part in word.split(joins).filter(|p| keep_term(p)) {
            part_buf.clear();
            part_buf.push_str(part);
            stem(&mut part_buf);
            emit(&part_buf);
        }
    }
}

/// Splits text into lowercase terms, reduced to their stems, so that a word is found in any
/// form. A compound like `force-push` or `fact_key` gives itself and its parts.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for_each_token(text, |tok| out.push(tok.to_string()));
    out
}

#[inline]
fn is_stopword(s: &str) -> bool {
    // Longest stopword is 5 bytes; reject longer words in 1 branch.
    if s.len() > 5 {
        return false;
    }
    matches!(
        s,
        "the"
            | "and"
            | "for"
            | "that"
            | "this"
            | "with"
            | "from"
            | "are"
            | "was"
            | "were"
            | "have"
            | "has"
            | "had"
            | "not"
            | "but"
            | "you"
            | "your"
            | "can"
            | "will"
            | "into"
            | "about"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "how"
            | "why"
            | "did"
            | "does"
            | "in"
            | "on"
            | "at"
            | "to"
            | "of"
            | "is"
            | "it"
            | "by"
            | "an"
            | "as"
            | "or"
            | "do"
            | "be"
            | "my"
            | "we"
            | "he"
            | "so"
            | "up"
            | "no"
            | "if"
    )
}

#[derive(Clone, Copy, Debug)]
struct PostingBlock {
    /// Start index into the posting list's `doc_ids` / `tfs` arrays.
    start: u32,
    len: u16,
    /// Maximum `tf` inside this block (for unconditionally valid dynamic BM25 upper bounds).
    max_tf: u16,
    /// Minimum `doc_len` inside this block (for unconditionally valid dynamic BM25 upper bounds).
    min_dl: u32,
    /// Maximum internal doc slot inside this block (monotone, enables O(1) BMW block skipping).
    max_doc: u32,
    /// Tightened maximum `tf_norm` inside this block (exact after `seal()`).
    max_tf_norm: f32,
}

#[derive(Clone, Debug)]
struct PostingList {
    /// Monotonically increasing internal doc slots (compact `u32`).
    doc_ids: Vec<u32>,
    /// Raw term frequencies aligned with `doc_ids`.
    tfs: Vec<u16>,
    /// Compressed Elias-Fano representation built on `seal()`.
    ef_doc_ids: Option<EliasFano>,
    /// Partitioned Seismic blocks with per-block max impact summary.
    blocks: Vec<PostingBlock>,
    /// Block indices pre-sorted by descending `max_tf_norm` (populated on `seal()`).
    block_order: Vec<u32>,
    /// Cached maximum `max_tf_norm` across all blocks.
    list_max_tf_norm: f32,
    /// Cached maximum `tf` across the list (for unsealed exact upper bound).
    list_max_tf: u16,
    /// Cached minimum `dl` across the list (for unsealed exact upper bound).
    list_min_dl: u32,
}

impl PostingList {
    fn new() -> Self {
        Self {
            doc_ids: Vec::new(),
            tfs: Vec::new(),
            ef_doc_ids: None,
            blocks: Vec::new(),
            block_order: Vec::new(),
            list_max_tf_norm: 0.0,
            list_max_tf: 0,
            list_min_dl: u32::MAX,
        }
    }

    #[inline]
    fn push(&mut self, internal_doc: u32, tf: u16, doc_len: u32, tf_norm_ub: f32) {
        let idx = self.doc_ids.len();
        self.doc_ids.push(internal_doc);
        self.tfs.push(tf);
        self.ef_doc_ids = None;
        self.block_order.clear();

        if tf > self.list_max_tf {
            self.list_max_tf = tf;
        }
        if doc_len < self.list_min_dl {
            self.list_min_dl = doc_len;
        }
        if tf_norm_ub > self.list_max_tf_norm {
            self.list_max_tf_norm = tf_norm_ub;
        }

        if idx.is_multiple_of(SEISMIC_BLOCK_SIZE) {
            self.blocks.push(PostingBlock {
                start: idx as u32,
                len: 1,
                max_tf: tf,
                min_dl: doc_len,
                max_doc: internal_doc,
                max_tf_norm: tf_norm_ub,
            });
        } else if let Some(last) = self.blocks.last_mut() {
            last.len += 1;
            last.max_doc = internal_doc;
            if tf > last.max_tf {
                last.max_tf = tf;
            }
            if doc_len < last.min_dl {
                last.min_dl = doc_len;
            }
            if tf_norm_ub > last.max_tf_norm {
                last.max_tf_norm = tf_norm_ub;
            }
        }
    }
}

/// Telemetry returned alongside Seismic sparse search results.
#[derive(Clone, Copy, Debug, Default)]
pub struct SeismicStats {
    pub blocks_evaluated: usize,
    pub blocks_skipped: usize,
}

impl SeismicStats {
    pub fn skip_rate(&self) -> f64 {
        let tot = self.blocks_evaluated + self.blocks_skipped;
        if tot == 0 {
            0.0
        } else {
            self.blocks_skipped as f64 / tot as f64
        }
    }
}

/// Search hit returned by [`SeismicIndex`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseHit {
    pub id: u64,
    pub score: f32,
}

/// Reusable thread-local scratch buffers to eliminate per-query heap allocations and HashMaps.
struct SeismicScratch {
    scores: Vec<f32>,
    stamps: Vec<u32>,
    touched: Vec<u32>,
    epoch: u32,
    q_terms: Vec<(u32, f32)>,
}

impl SeismicScratch {
    fn new() -> Self {
        Self {
            scores: Vec::new(),
            stamps: Vec::new(),
            touched: Vec::new(),
            epoch: 0,
            q_terms: Vec::with_capacity(32),
        }
    }

    #[inline]
    fn prepare(&mut self, num_slots: usize) -> u32 {
        if self.scores.len() < num_slots {
            self.scores.resize(num_slots, 0.0);
            self.stamps.resize(num_slots, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamps.fill(0);
            self.epoch = 1;
        }
        self.touched.clear();
        self.epoch
    }
}

thread_local! {
    static SEISMIC_SCRATCH: RefCell<SeismicScratch> = RefCell::new(SeismicScratch::new());
}

/// Binary min-heap of top-`k` hits ordered so `heap[0]` is the WORST kept hit
/// (smallest score, or largest `id` on tie).
#[inline]
fn hit_is_worse(a: SparseHit, b: SparseHit) -> bool {
    match a.score.total_cmp(&b.score) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => a.id > b.id,
    }
}

#[inline]
fn heap_push_topk(heap: &mut Vec<SparseHit>, k: usize, cand: SparseHit) {
    if heap.len() < k {
        let mut idx = heap.len();
        heap.push(cand);
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            if hit_is_worse(heap[idx], heap[parent]) {
                heap.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    } else if hit_is_worse(heap[0], cand) {
        heap[0] = cand;
        let len = heap.len();
        let mut idx = 0usize;
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let smallest = if right < len && hit_is_worse(heap[right], heap[left]) {
                right
            } else {
                left
            };
            if hit_is_worse(heap[smallest], heap[idx]) {
                heap.swap(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }
}

#[inline]
fn dynamic_tf_norm_ub(max_tf: u16, min_dl: u32, k1_b_inv_avgdl: f32) -> f32 {
    if max_tf == 0 || min_dl == u32::MAX {
        return 0.0;
    }
    let tf = max_tf as f32;
    let dl = min_dl as f32;
    (tf * BM25_K1_PLUS_1) / (tf + BM25_K1_ONE_MINUS_B + dl * k1_b_inv_avgdl)
}

#[inline]
fn block_ub(blk: &PostingBlock, w_idf: f32, k1_b_inv_avgdl: f32, use_sealed_bounds: bool) -> f32 {
    if use_sealed_bounds {
        w_idf * blk.max_tf_norm
    } else {
        w_idf * dynamic_tf_norm_ub(blk.max_tf, blk.min_dl, k1_b_inv_avgdl)
    }
}

/// Seismic block-summary sparse index backed by B5 Elias-Fano monotone posting lists.
#[derive(Clone, Debug)]
pub struct SeismicIndex {
    term_to_id: HashMap<String, u32, FxBuildHasher>,
    postings: Vec<PostingList>,
    ext_ids: Vec<u64>,
    /// `doc_len as f32` for live docs (`>= 1.0`), `0.0` for deleted docs.
    doc_lens: Vec<f32>,
    id_to_slot: HashMap<u64, u32, FxBuildHasher>,
    /// True while `ext_ids[slot] == slot as u64` for every inserted slot (avoids `id_to_slot` map).
    sequential_ids: bool,
    total_tokens: u64,
    live_count: usize,
    /// `avgdl` when `seal()` was last executed (0.0 if unsealed or dirtied).
    sealed_avgdl: f32,
    /// Reusable scratch buffer for `insert()` to avoid allocating a `HashMap` per document.
    insert_scratch: Vec<u32>,
}

impl Default for SeismicIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl SeismicIndex {
    pub fn new() -> Self {
        Self {
            term_to_id: HashMap::with_hasher(FxBuildHasher),
            postings: Vec::new(),
            ext_ids: Vec::new(),
            doc_lens: Vec::new(),
            id_to_slot: HashMap::with_hasher(FxBuildHasher),
            sequential_ids: true,
            total_tokens: 0,
            live_count: 0,
            sealed_avgdl: 0.0,
            insert_scratch: Vec::new(),
        }
    }

    pub fn reserve_docs(&mut self, additional: usize) {
        self.ext_ids.reserve(additional);
        self.doc_lens.reserve(additional);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    fn materialize_id_map(&mut self) {
        if !self.sequential_ids {
            return;
        }
        self.sequential_ids = false;
        self.id_to_slot.reserve(self.ext_ids.len());
        for (slot, &ext_id) in self.ext_ids.iter().enumerate() {
            self.id_to_slot.insert(ext_id, slot as u32);
        }
    }

    /// Indexes a document `id` with its text. Supports online incremental inserts.
    pub fn insert(&mut self, id: u64, text: &str) {
        let slot = self.ext_ids.len();
        if self.sequential_ids && id == slot as u64 {
            // Fast path: monotonically sequential IDs `0, 1, 2, ...` (e.g., AgentCognitiveIndex).
        } else {
            if self.sequential_ids {
                self.materialize_id_map();
            }
            if let Some(&old_slot) = self.id_to_slot.get(&id)
                && self.doc_lens[old_slot as usize] > 0.0
            {
                self.doc_lens[old_slot as usize] = 0.0;
                self.live_count -= 1;
            }
            self.id_to_slot.insert(id, slot as u32);
        }

        // Tokenize and intern terms with zero String allocations for existing vocabulary.
        let mut scratch = std::mem::take(&mut self.insert_scratch);
        scratch.clear();
        let term_to_id = &mut self.term_to_id;
        let postings = &mut self.postings;
        for_each_token(text, |tok| {
            let tid = if let Some(&existing) = term_to_id.get(tok) {
                existing
            } else {
                let new_id = postings.len() as u32;
                term_to_id.insert(tok.to_string(), new_id);
                postings.push(PostingList::new());
                new_id
            };
            scratch.push(tid);
        });

        let doc_len = scratch.len().max(1) as u32;
        self.ext_ids.push(id);
        self.doc_lens.push(doc_len as f32);
        self.total_tokens += doc_len as u64;
        self.live_count += 1;
        // Any post-seal insert invalidates precomputed sealed block_order / exact max_tf_norm.
        self.sealed_avgdl = 0.0;

        if !scratch.is_empty() {
            scratch.sort_unstable();
            let mut i = 0usize;
            let n = scratch.len();
            while i < n {
                let tid = scratch[i];
                let mut j = i + 1;
                while j < n && scratch[j] == tid {
                    j += 1;
                }
                let tf = (j - i).min(u16::MAX as usize) as u16;
                let tf_f = tf as f32;
                // Unconditionally valid upper bound (dl_ratio >= 0.0).
                let tf_norm_ub = (tf_f * BM25_K1_PLUS_1) / (tf_f + BM25_K1_ONE_MINUS_B);
                self.postings[tid as usize].push(slot as u32, tf, doc_len, tf_norm_ub);
                i = j;
            }
        }
        self.insert_scratch = scratch;
    }

    /// Marks `id` as deleted in `O(1)`.
    pub fn delete(&mut self, id: u64) -> bool {
        let slot_opt = if self.sequential_ids {
            let s = id as usize;
            (s < self.doc_lens.len()).then_some(s)
        } else {
            self.id_to_slot.get(&id).map(|&s| s as usize)
        };
        if let Some(slot) = slot_opt
            && self.doc_lens[slot] > 0.0
        {
            self.doc_lens[slot] = 0.0;
            self.live_count -= 1;
            return true;
        }
        false
    }

    /// Compresses all posting list doc-IDs into B5 [`EliasFano`] and tightens exact
    /// block-max upper bounds using the current corpus `avgdl`.
    pub fn seal(&mut self) {
        let avgdl = (self.total_tokens as f32 / self.ext_ids.len().max(1) as f32).max(1.0);
        let k1_b_inv_avgdl = BM25_K1_B / avgdl;
        let mut ef_buf: Vec<u64> = Vec::new();

        for plist in &mut self.postings {
            let mut list_mx = 0.0f32;
            for blk in &mut plist.blocks {
                let start = blk.start as usize;
                let end = start + blk.len as usize;
                let mut mx = 0.0f32;
                for i in start..end {
                    let slot = plist.doc_ids[i] as usize;
                    let dl = self.doc_lens[slot];
                    if dl == 0.0 {
                        continue;
                    }
                    let tf = plist.tfs[i] as f32;
                    let tf_norm =
                        (tf * BM25_K1_PLUS_1) / (tf + BM25_K1_ONE_MINUS_B + dl * k1_b_inv_avgdl);
                    if tf_norm > mx {
                        mx = tf_norm;
                    }
                }
                blk.max_tf_norm = mx;
                if mx > list_mx {
                    list_mx = mx;
                }
            }
            plist.list_max_tf_norm = list_mx;

            // Pre-sort block indices by descending `max_tf_norm` for zero-sort Seismic queries.
            let nb = plist.blocks.len();
            if nb > 1 {
                plist.block_order.clear();
                plist.block_order.extend(0..nb as u32);
                let blocks = &plist.blocks;
                plist.block_order.sort_unstable_by(|&a, &b| {
                    blocks[b as usize]
                        .max_tf_norm
                        .total_cmp(&blocks[a as usize].max_tf_norm)
                });
            } else {
                plist.block_order.clear();
                if nb == 1 {
                    plist.block_order.push(0);
                }
            }

            if plist.ef_doc_ids.is_none() && !plist.doc_ids.is_empty() {
                ef_buf.clear();
                ef_buf.extend(plist.doc_ids.iter().map(|&d| d as u64));
                plist.ef_doc_ids = Some(EliasFano::build(&ef_buf));
            }
        }
        self.sealed_avgdl = avgdl;
    }

    /// Collects deduplicated `(term_id, query_tf)` pairs directly into `out` with zero allocations.
    #[inline]
    fn collect_query_terms(&self, query: &str, out: &mut Vec<(u32, f32)>) {
        out.clear();
        for_each_token(query, |tok| {
            if let Some(&tid) = self.term_to_id.get(tok) {
                if let Some(entry) = out.iter_mut().find(|e| e.0 == tid) {
                    entry.1 += 1.0;
                } else {
                    out.push((tid, 1.0));
                }
            }
        });
    }

    /// Exact full-scan BM25 baseline (for property-test equivalence verification).
    pub fn search_exact_bm25(&self, query: &str, k: usize) -> Vec<SparseHit> {
        if k == 0 || self.live_count == 0 || query.is_empty() {
            return Vec::new();
        }
        let num_slots = self.ext_ids.len();
        let n_docs = num_slots.max(1) as f32;
        let avgdl = (self.total_tokens as f32 / n_docs).max(1.0);
        let k1_b_inv_avgdl = BM25_K1_B / avgdl;

        SEISMIC_SCRATCH.with(|cell| {
            let mut scratch_guard = cell.borrow_mut();
            let scratch = &mut *scratch_guard;
            let mut q_terms = std::mem::take(&mut scratch.q_terms);
            self.collect_query_terms(query, &mut q_terms);
            if q_terms.is_empty() {
                scratch.q_terms = q_terms;
                return Vec::new();
            }

            let epoch = scratch.prepare(num_slots);
            let scores = &mut scratch.scores;
            let stamps = &mut scratch.stamps;
            let touched = &mut scratch.touched;
            let doc_lens = &self.doc_lens;

            for &(tid, q_weight) in &q_terms {
                let plist = &self.postings[tid as usize];
                let df = plist.doc_ids.len() as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
                let w_idf_k1_1 = q_weight * idf * BM25_K1_PLUS_1;

                for (&slot_u32, &tf_u16) in plist.doc_ids.iter().zip(&plist.tfs) {
                    let slot = slot_u32 as usize;
                    let dl = doc_lens[slot];
                    if dl == 0.0 {
                        continue;
                    }
                    let tf = tf_u16 as f32;
                    let s = (w_idf_k1_1 * tf) / (tf + BM25_K1_ONE_MINUS_B + dl * k1_b_inv_avgdl);
                    let st = stamps.get_mut(slot).unwrap();
                    if *st != epoch {
                        *st = epoch;
                        scores[slot] = s;
                        touched.push(slot_u32);
                    } else {
                        scores[slot] += s;
                    }
                }
            }

            let mut heap: Vec<SparseHit> = Vec::with_capacity(k);
            for &slot_u32 in touched.iter() {
                let slot = slot_u32 as usize;
                let score = scores[slot];
                if heap.len() == k && score < heap[0].score {
                    continue;
                }
                let cand = SparseHit {
                    id: self.ext_ids[slot],
                    score,
                };
                heap_push_topk(&mut heap, k, cand);
            }
            heap.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
            scratch.q_terms = q_terms;
            heap
        })
    }

    /// Seismic Block-Max pruning search:
    /// - With `exact = true`, executes **100% score-exact** Block-Max WAND (DAAT) over monotone
    ///   block-max posting lists (or flat stamped TAAT for tiny posting sets), guaranteed to match
    ///   [`Self::search_exact_bm25`].
    /// - With `exact = false`, executes Seismic block-max early-exit pruning in pre-sorted
    ///   descending block-impact order.
    pub fn search(&self, query: &str, k: usize, exact: bool) -> (Vec<SparseHit>, SeismicStats) {
        let mut stats = SeismicStats::default();
        if k == 0 || self.live_count == 0 || query.is_empty() {
            return (Vec::new(), stats);
        }

        let num_slots = self.ext_ids.len();
        let n_docs = num_slots.max(1) as f32;
        let avgdl = (self.total_tokens as f32 / n_docs).max(1.0);
        let k1_b_inv_avgdl = BM25_K1_B / avgdl;
        let use_sealed_bounds =
            self.sealed_avgdl > 0.0 && avgdl <= self.sealed_avgdl * (1.0 + 1e-6);

        SEISMIC_SCRATCH.with(|cell| {
            let mut scratch_guard = cell.borrow_mut();
            let scratch = &mut *scratch_guard;
            let mut q_terms = std::mem::take(&mut scratch.q_terms);
            self.collect_query_terms(query, &mut q_terms);
            if q_terms.is_empty() {
                scratch.q_terms = q_terms;
                return (Vec::new(), stats);
            }

            if exact {
                let res = self.search_exact_bmw(
                    &q_terms,
                    k,
                    n_docs,
                    k1_b_inv_avgdl,
                    use_sealed_bounds,
                    scratch,
                    &mut stats,
                );
                scratch.q_terms = q_terms;
                (res, stats)
            } else {
                let res = self.search_approx_seismic(
                    &q_terms,
                    k,
                    n_docs,
                    k1_b_inv_avgdl,
                    use_sealed_bounds,
                    scratch,
                    &mut stats,
                );
                scratch.q_terms = q_terms;
                (res, stats)
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn search_exact_bmw(
        &self,
        q_terms: &[(u32, f32)],
        k: usize,
        n_docs: f32,
        k1_b_inv_avgdl: f32,
        use_sealed_bounds: bool,
        scratch: &mut SeismicScratch,
        stats: &mut SeismicStats,
    ) -> Vec<SparseHit> {
        // Single-term exact fast path: iterate blocks in descending max_tf_norm order and stop early!
        if q_terms.len() == 1 {
            let (tid, q_w) = q_terms[0];
            let plist = &self.postings[tid as usize];
            if plist.doc_ids.is_empty() {
                return Vec::new();
            }
            let df = plist.doc_ids.len() as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
            let w_idf = q_w * idf;
            let w_idf_k1_1 = w_idf * BM25_K1_PLUS_1;

            let mut heap: Vec<SparseHit> = Vec::with_capacity(k);
            let doc_lens = &self.doc_lens;
            let ext_ids = &self.ext_ids;

            if use_sealed_bounds && !plist.block_order.is_empty() {
                let nb = plist.block_order.len();
                for (pos, &bi) in plist.block_order.iter().enumerate() {
                    let blk = &plist.blocks[bi as usize];
                    let b_ub = w_idf * blk.max_tf_norm;
                    if heap.len() == k && b_ub * (1.0 + 1e-5) < heap[0].score {
                        stats.blocks_skipped += nb - pos;
                        break;
                    }
                    stats.blocks_evaluated += 1;
                    let start = blk.start as usize;
                    let end = start + blk.len as usize;
                    for i in start..end {
                        let slot = plist.doc_ids[i] as usize;
                        let dl = doc_lens[slot];
                        if dl == 0.0 {
                            continue;
                        }
                        let tf = plist.tfs[i] as f32;
                        let s =
                            (w_idf_k1_1 * tf) / (tf + BM25_K1_ONE_MINUS_B + dl * k1_b_inv_avgdl);
                        heap_push_topk(
                            &mut heap,
                            k,
                            SparseHit {
                                id: ext_ids[slot],
                                score: s,
                            },
                        );
                    }
                }
            } else {
                for blk in &plist.blocks {
                    let b_ub = block_ub(blk, w_idf, k1_b_inv_avgdl, use_sealed_bounds);
                    if heap.len() == k && b_ub * (1.0 + 1e-5) < heap[0].score {
                        stats.blocks_skipped += 1;
                        continue;
                    }
                    stats.blocks_evaluated += 1;
                    let start = blk.start as usize;
                    let end = start + blk.len as usize;
                    for i in start..end {
                        let slot = plist.doc_ids[i] as usize;
                        let dl = doc_lens[slot];
                        if dl == 0.0 {
                            continue;
                        }
                        let tf = plist.tfs[i] as f32;
                        let s =
                            (w_idf_k1_1 * tf) / (tf + BM25_K1_ONE_MINUS_B + dl * k1_b_inv_avgdl);
                        heap_push_topk(
                            &mut heap,
                            k,
                            SparseHit {
                                id: ext_ids[slot],
                                score: s,
                            },
                        );
                    }
                }
            }
            heap.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
            return heap;
        }

        // Multi-term exact MaxScore / Block-Max TAAT:
        // 1. Order terms by descending `list_ub` (rarest / highest-impact first).
        // 2. Accumulate essential terms with flat stamped TAAT (cache-linear, zero hashing).
        // 3. As soon as the k-th accumulated score exceeds `suffix_ub[ti + 1]`, prune `touched`
        //    to provably viable candidates and gallop-probe remaining huge posting lists by
        //    block `max_doc` (or skip unseen slots without touching `doc_lens`/division).
        let mut active: Vec<(&PostingList, f32, f32)> = Vec::with_capacity(q_terms.len());
        for &(tid, q_w) in q_terms {
            let plist = &self.postings[tid as usize];
            if plist.doc_ids.is_empty() {
                continue;
            }
            let df = plist.doc_ids.len() as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
            let w_idf = q_w * idf;
            let list_ub = if use_sealed_bounds {
                w_idf * plist.list_max_tf_norm
            } else {
                w_idf * dynamic_tf_norm_ub(plist.list_max_tf, plist.list_min_dl, k1_b_inv_avgdl)
            };
            if list_ub > 0.0 {
                active.push((plist, w_idf, list_ub));
            }
        }
        if active.is_empty() {
            return Vec::new();
        }
        active.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));

        let m = active.len();
        let mut suffix_stack = [0.0f32; 65];
        let mut suffix_vec = if m <= 64 {
            Vec::new()
        } else {
            vec![0.0f32; m + 1]
        };
        let suffix_ub: &mut [f32] = if m <= 64 {
            &mut suffix_stack[..=m]
        } else {
            &mut suffix_vec[..]
        };
        for ti in (0..m).rev() {
            suffix_ub[ti] = suffix_ub[ti + 1] + active[ti].2;
        }

        let num_slots = self.ext_ids.len();
        let epoch = scratch.prepare(num_slots);
        let scores = &mut scratch.scores;
        let stamps = &mut scratch.stamps;
        let touched = &mut scratch.touched;
        let doc_lens = &self.doc_lens;
        const EPS: f32 = 1.0 + 1e-5;

        let mut prefix_ub = 0.0f32;
        let mut top_thresh_heap: Vec<f32> = Vec::new();

        for (ti, &(plist, w_idf, list_ub)) in active.iter().enumerate() {
            prefix_ub += list_ub;
            let w_idf_k1_1 = w_idf * BM25_K1_PLUS_1;
            stats.blocks_evaluated += plist.blocks.len();

            for (&slot_u32, &tf_u16) in plist.doc_ids.iter().zip(&plist.tfs) {
                let slot = slot_u32 as usize;
                let dl = doc_lens[slot];
                if dl == 0.0 {
                    continue;
                }
                let tf = tf_u16 as f32;
                let s = (w_idf_k1_1 * tf) / (tf + BM25_K1_ONE_MINUS_B + dl * k1_b_inv_avgdl);
                let st = stamps.get_mut(slot).unwrap();
                if *st != epoch {
                    *st = epoch;
                    scores[slot] = s;
                    touched.push(slot_u32);
                } else {
                    scores[slot] += s;
                }
            }

            // Check if remaining terms are now strictly non-essential (cannot promote any unseen doc).
            let rem_ub = suffix_ub[ti + 1];
            if ti + 1 < m && touched.len() >= k && prefix_ub > rem_ub * EPS {
                top_thresh_heap.clear();
                top_thresh_heap.reserve(k);
                for &slot_u32 in touched.iter() {
                    let sc = scores[slot_u32 as usize];
                    if top_thresh_heap.len() < k {
                        let mut idx = top_thresh_heap.len();
                        top_thresh_heap.push(sc);
                        while idx > 0 {
                            let parent = (idx - 1) >> 1;
                            if top_thresh_heap[idx] < top_thresh_heap[parent] {
                                top_thresh_heap.swap(idx, parent);
                                idx = parent;
                            } else {
                                break;
                            }
                        }
                    } else if sc > top_thresh_heap[0] {
                        top_thresh_heap[0] = sc;
                        let mut idx = 0usize;
                        let len = top_thresh_heap.len();
                        loop {
                            let left = (idx << 1) + 1;
                            if left >= len {
                                break;
                            }
                            let right = left + 1;
                            let smallest =
                                if right < len && top_thresh_heap[right] < top_thresh_heap[left] {
                                    right
                                } else {
                                    left
                                };
                            if top_thresh_heap[smallest] < top_thresh_heap[idx] {
                                top_thresh_heap.swap(idx, smallest);
                                idx = smallest;
                            } else {
                                break;
                            }
                        }
                    }
                }
                let kth_score = top_thresh_heap[0];
                if kth_score > rem_ub * EPS {
                    // Prune `touched` to strictly viable candidates (`score + rem_ub * EPS >= kth_score`).
                    let min_keep = kth_score - rem_ub * EPS;
                    let mut write = 0usize;
                    for read in 0..touched.len() {
                        let slot_u32 = touched[read];
                        let sc = scores[slot_u32 as usize];
                        if sc >= min_keep {
                            touched[write] = slot_u32;
                            write += 1;
                        } else {
                            stamps[slot_u32 as usize] = 0;
                        }
                    }
                    touched.truncate(write);
                    touched.sort_unstable();

                    // Score all remaining non-essential terms ONLY on surviving candidates!
                    for &(rem_plist, rem_w_idf, _) in &active[ti + 1..] {
                        let rem_w_k1_1 = rem_w_idf * BM25_K1_PLUS_1;
                        let nblk = rem_plist.blocks.len();
                        if touched.len() * 8 < rem_plist.doc_ids.len() {
                            // Sequential block-gallop probe over sorted `touched` slots.
                            let mut b = 0usize;
                            let mut prev_blk = usize::MAX;
                            for &slot_u32 in touched.iter() {
                                while b < nblk
                                    && rem_plist.blocks.get(b).unwrap().max_doc < slot_u32
                                {
                                    if b != prev_blk {
                                        stats.blocks_skipped += 1;
                                    }
                                    b += 1;
                                }
                                if b >= nblk {
                                    break;
                                }
                                let blk = rem_plist.blocks.get(b).unwrap();
                                let start = blk.start as usize;
                                let end = start + blk.len as usize;
                                let slice = &rem_plist.doc_ids[start..end];
                                if slot_u32 >= slice[0] {
                                    let off = slice.partition_point(|&d| d < slot_u32);
                                    if off < slice.len() && slice[off] == slot_u32 {
                                        if b != prev_blk {
                                            prev_blk = b;
                                            stats.blocks_evaluated += 1;
                                        }
                                        let slot = slot_u32 as usize;
                                        let dl = doc_lens[slot];
                                        let tf = rem_plist.tfs[start + off] as f32;
                                        let s = (rem_w_k1_1 * tf)
                                            / (tf + BM25_K1_ONE_MINUS_B + dl * k1_b_inv_avgdl);
                                        scores[slot] += s;
                                    }
                                }
                            }
                            if b < nblk {
                                stats.blocks_skipped +=
                                    (nblk - b).saturating_sub(usize::from(b == prev_blk));
                            }
                        } else {
                            // Linear scan checking `stamps[slot] == epoch` before touching `doc_lens`/div.
                            stats.blocks_evaluated += nblk;
                            for (&slot_u32, &tf_u16) in rem_plist.doc_ids.iter().zip(&rem_plist.tfs)
                            {
                                let slot = slot_u32 as usize;
                                if stamps[slot] != epoch {
                                    continue;
                                }
                                let dl = doc_lens[slot];
                                let tf = tf_u16 as f32;
                                let s = (rem_w_k1_1 * tf)
                                    / (tf + BM25_K1_ONE_MINUS_B + dl * k1_b_inv_avgdl);
                                scores[slot] += s;
                            }
                        }
                    }
                    break;
                }
            }
        }

        let mut heap: Vec<SparseHit> = Vec::with_capacity(k);
        for &slot_u32 in touched.iter() {
            let slot = slot_u32 as usize;
            let score = scores[slot];
            if heap.len() == k && score < heap[0].score {
                continue;
            }
            heap_push_topk(
                &mut heap,
                k,
                SparseHit {
                    id: self.ext_ids[slot],
                    score,
                },
            );
        }
        heap.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        heap
    }

    #[allow(clippy::too_many_arguments)]
    fn search_approx_seismic(
        &self,
        q_terms: &[(u32, f32)],
        k: usize,
        n_docs: f32,
        k1_b_inv_avgdl: f32,
        use_sealed_bounds: bool,
        scratch: &mut SeismicScratch,
        stats: &mut SeismicStats,
    ) -> Vec<SparseHit> {
        let mut active: Vec<(&PostingList, f32, f32)> = Vec::with_capacity(q_terms.len());
        for &(tid, q_w) in q_terms {
            let plist = &self.postings[tid as usize];
            if plist.doc_ids.is_empty() {
                continue;
            }
            let df = plist.doc_ids.len() as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
            let w_idf = q_w * idf;
            let list_ub = if use_sealed_bounds {
                w_idf * plist.list_max_tf_norm
            } else {
                w_idf * dynamic_tf_norm_ub(plist.list_max_tf, plist.list_min_dl, k1_b_inv_avgdl)
            };
            active.push((plist, w_idf, list_ub));
        }
        if active.is_empty() {
            return Vec::new();
        }
        active.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));

        let mut suffix_ub = [0.0f32; 65];
        let use_stack = active.len() <= 64;
        let mut suffix_vec = if use_stack {
            Vec::new()
        } else {
            vec![0.0f32; active.len() + 1]
        };
        let suffix: &mut [f32] = if use_stack {
            &mut suffix_ub[..=active.len()]
        } else {
            &mut suffix_vec[..]
        };
        for ti in (0..active.len()).rev() {
            suffix[ti] = suffix[ti + 1] + active[ti].2;
        }

        let num_slots = self.ext_ids.len();
        let epoch = scratch.prepare(num_slots);
        let scores = &mut scratch.scores;
        let stamps = &mut scratch.stamps;
        let touched = &mut scratch.touched;
        let doc_lens = &self.doc_lens;

        // Track top-k threshold with an O(log k) binary min-heap of scores (approx bound).
        let mut kth_thresh = 0.0f32;
        let mut top_heap: Vec<f32> = Vec::with_capacity(k);
        let mut temp_order: Vec<u32> = Vec::new();

        for (ti, &(plist, w_idf, _)) in active.iter().enumerate() {
            let rem_ub_half = suffix[ti + 1] * 0.5;
            let w_idf_k1_1 = w_idf * BM25_K1_PLUS_1;

            let order: &[u32] = if use_sealed_bounds && !plist.block_order.is_empty() {
                &plist.block_order
            } else {
                temp_order.clear();
                temp_order.extend(0..plist.blocks.len() as u32);
                let blocks = &plist.blocks;
                temp_order.sort_unstable_by(|&a, &b| {
                    blocks[b as usize]
                        .max_tf_norm
                        .total_cmp(&blocks[a as usize].max_tf_norm)
                });
                &temp_order
            };

            let nb = order.len();
            for (pos, &bi) in order.iter().enumerate() {
                let blk = &plist.blocks[bi as usize];
                let b_ub = block_ub(blk, w_idf, k1_b_inv_avgdl, use_sealed_bounds);

                if touched.len() >= k && b_ub + rem_ub_half < kth_thresh {
                    // Since blocks are ordered by descending `max_tf_norm`, all remaining blocks
                    // in this list also satisfy the skip condition!
                    if use_sealed_bounds {
                        stats.blocks_skipped += nb - pos;
                        break;
                    }
                    stats.blocks_skipped += 1;
                    continue;
                }

                stats.blocks_evaluated += 1;
                let start = blk.start as usize;
                let end = start + blk.len as usize;
                for i in start..end {
                    let slot_u32 = plist.doc_ids[i];
                    let slot = slot_u32 as usize;
                    let dl = doc_lens[slot];
                    if dl == 0.0 {
                        continue;
                    }
                    let tf = plist.tfs[i] as f32;
                    let s = (w_idf_k1_1 * tf) / (tf + BM25_K1_ONE_MINUS_B + dl * k1_b_inv_avgdl);

                    let st = stamps.get_mut(slot).unwrap();
                    let new_s = if *st != epoch {
                        *st = epoch;
                        scores[slot] = s;
                        touched.push(slot_u32);
                        s
                    } else {
                        let sc = scores.get_mut(slot).unwrap();
                        *sc += s;
                        *sc
                    };

                    if top_heap.len() < k {
                        let mut idx = top_heap.len();
                        top_heap.push(new_s);
                        while idx > 0 {
                            let parent = (idx - 1) >> 1;
                            if top_heap[idx] < top_heap[parent] {
                                top_heap.swap(idx, parent);
                                idx = parent;
                            } else {
                                break;
                            }
                        }
                        if top_heap.len() == k {
                            kth_thresh = top_heap[0];
                        }
                    } else if new_s > kth_thresh {
                        top_heap[0] = new_s;
                        let mut idx = 0usize;
                        let len = top_heap.len();
                        loop {
                            let left = (idx << 1) + 1;
                            if left >= len {
                                break;
                            }
                            let right = left + 1;
                            let smallest = if right < len && top_heap[right] < top_heap[left] {
                                right
                            } else {
                                left
                            };
                            if top_heap[smallest] < top_heap[idx] {
                                top_heap.swap(idx, smallest);
                                idx = smallest;
                            } else {
                                break;
                            }
                        }
                        kth_thresh = top_heap[0];
                    }
                }
            }
        }

        let mut heap: Vec<SparseHit> = Vec::with_capacity(k);
        for &slot_u32 in touched.iter() {
            let slot = slot_u32 as usize;
            let score = scores[slot];
            if heap.len() == k && score < heap[0].score {
                continue;
            }
            heap_push_topk(
                &mut heap,
                k,
                SparseHit {
                    id: self.ext_ids[slot],
                    score,
                },
            );
        }
        heap.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        heap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_is_found_in_any_form_and_compounds_by_their_parts() {
        assert_eq!(
            tokenize("Never force-push; use fact_key, --release and my-_-x."),
            [
                "never",
                "force-push",
                "forc",
                "push",
                "us",
                "fact_key",
                "fact",
                "key",
                "releas",
                "my-_-x"
            ]
        );
        let mut idx = SeismicIndex::new();
        idx.insert(0, "keep the laptop usable during benchmarks");
        idx.insert(1, "never force-push to master");
        idx.insert(2, "deploys happen on Friday");
        for (query, want) in [
            ("benchmark", 0),
            ("benchmarking", 0),
            ("force push", 1),
            ("force-push", 1),
            ("forced pushes", 1),
            ("deployment", 2),
        ] {
            let hits = idx.search(query, 3, true).0;
            assert_eq!(hits.first().map(|h| h.id), Some(want), "{query}");
        }
    }

    #[test]
    fn property_seismic_exact_matches_full_bm25_and_skips_blocks() {
        let mut idx = SeismicIndex::new();
        for i in 0..2_000u64 {
            let text = if i % 50 == 0 {
                format!("agent memory rust storage engine wal parity recovery frame {i}")
            } else if i % 7 == 0 {
                format!("rust memory allocator cache line prefetch latency {i}")
            } else {
                format!("general session note planning summary task {i}")
            };
            idx.insert(i, &text);
        }
        idx.seal();

        for q in &[
            "rust storage wal parity",
            "cache line prefetch",
            "agent memory recovery",
            "planning summary",
        ] {
            let exact = idx.search_exact_bm25(q, 10);
            let (seis_exact, _) = idx.search(q, 10, true);
            assert_eq!(exact.len(), seis_exact.len());
            for (e, s) in exact.iter().zip(seis_exact.iter()) {
                assert_eq!(e.id, s.id, "exact Seismic mismatch on query={q}");
                assert!((e.score - s.score).abs() < 1e-4);
            }

            let (seis_fast, stats) = idx.search(q, 10, false);
            assert!(!seis_fast.is_empty());
            // Verify high overlap with exact top-10
            let exact_ids: Vec<u64> = exact.iter().map(|h| h.id).collect();
            let overlap = seis_fast
                .iter()
                .filter(|h| exact_ids.contains(&h.id))
                .count();
            assert!(
                overlap >= 8,
                "Seismic fast overlap too low on query={q}: {overlap}/10 (skip_rate={:.1}%)",
                stats.skip_rate() * 100.0
            );
        }
    }

    #[test]
    fn exact_ranking_survives_updates_after_seal() {
        let mut idx = SeismicIndex::new();
        let terms = ["lake", "forest", "river", "cloud", "stone", "tide"];
        let mut seed = 17u64;
        for phase in 0..4 {
            for i in 0..700 {
                let mut doc = String::new();
                for _ in 0..(i % 19 + 1) {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    doc.push_str(terms[(seed >> 32) as usize % terms.len()]);
                    doc.push(' ');
                }
                idx.insert(i + phase * 500, &doc);
                if i % 13 == 0 {
                    idx.delete(i + phase * 500);
                }
            }
            for sealed in [false, true] {
                if sealed {
                    idx.seal();
                }
                for q in [
                    "lake",
                    "lake forest",
                    "river tide cloud stone",
                    "lake lake stone tide forest",
                ] {
                    for k in [1, 7, 53] {
                        let baseline = idx.search_exact_bm25(q, k);
                        let (hits, _) = idx.search(q, k, true);
                        assert_eq!(
                            hits.iter().map(|h| h.id).collect::<Vec<_>>(),
                            baseline.iter().map(|h| h.id).collect::<Vec<_>>(),
                            "phase={phase} sealed={sealed} q={q} k={k}"
                        );
                    }
                }
            }
        }
    }
}
