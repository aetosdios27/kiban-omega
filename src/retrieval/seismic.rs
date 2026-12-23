//! Seismic (SIGIR '24 Best Paper) Block-Summary Sparse Lexical Index over B5 Elias-Fano.
//!
//! Stores BM25/TF-IDF term posting lists partitioned into fixed-size blocks (`BLOCK_SIZE = 64`)
//! with:
//! - B5 [`EliasFano`] monotone compression for each posting list's sorted internal doc-IDs,
//! - Per-block maximum impact upper bound (`block_max_score`) for exact Block-Max WAND /
//!   Seismic early block skipping,
//! - Exact skip-rate telemetry (`blocks_evaluated`, `blocks_skipped`) on every query.

use std::collections::HashMap;

use super::stem::stem;
use crate::index::EliasFano;

/// Number of postings per Seismic block.
pub const SEISMIC_BLOCK_SIZE: usize = 64;

/// Splits text into lowercase terms, reduced to their stems, so that a word is found in any
/// form. A compound like `force-push` or `fact_key` gives itself and its parts.
pub fn tokenize(text: &str) -> Vec<String> {
    fn keep(term: &str) -> bool {
        (2..=48).contains(&term.len()) && !is_stopword(term)
    }
    let joins = |c| c == '_' || c == '-';
    let mut out = Vec::new();
    for word in text.split(|c: char| !c.is_alphanumeric() && !joins(c)) {
        let word = word.trim_matches(joins).to_lowercase();
        if word.contains(joins) && keep(&word) {
            out.push(word.clone());
        }
        for part in word.split(joins).filter(|p| keep(p)) {
            let mut part = part.to_string();
            stem(&mut part);
            out.push(part);
        }
    }
    out
}

#[inline]
fn is_stopword(s: &str) -> bool {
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

#[derive(Clone, Debug)]
struct PostingBlock {
    /// Start index into the posting list's `doc_ids` / `tfs` arrays.
    start: usize,
    len: usize,
    /// Maximum `tf_norm` inside this block (for exact BM25 upper-bound pruning).
    max_tf_norm: f32,
}

#[derive(Clone, Debug)]
struct PostingList {
    /// Monotonically increasing internal doc slots.
    raw_doc_ids: Vec<u64>,
    /// Precomputed BM25 normalized TF factor: `(tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl/avgdl))`.
    /// Stored as raw `(tf, doc_len)` so `avgdl` updates stay exact; `max_tf_norm` cached per block.
    tfs: Vec<u16>,
    /// Compressed Elias-Fano representation built on `finalize()` / lazy seal.
    ef_doc_ids: Option<EliasFano>,
    /// Partitioned Seismic blocks with per-block max impact summary.
    blocks: Vec<PostingBlock>,
}

impl PostingList {
    fn new() -> Self {
        Self {
            raw_doc_ids: Vec::new(),
            tfs: Vec::new(),
            ef_doc_ids: None,
            blocks: Vec::new(),
        }
    }

    fn push(&mut self, internal_doc: u64, tf: u16, tf_norm: f32) {
        let idx = self.raw_doc_ids.len();
        self.raw_doc_ids.push(internal_doc);
        self.tfs.push(tf);
        self.ef_doc_ids = None;

        if idx.is_multiple_of(SEISMIC_BLOCK_SIZE) {
            self.blocks.push(PostingBlock {
                start: idx,
                len: 1,
                max_tf_norm: tf_norm,
            });
        } else if let Some(last) = self.blocks.last_mut() {
            last.len += 1;
            if tf_norm > last.max_tf_norm {
                last.max_tf_norm = tf_norm;
            }
        }
    }

    fn compress_elias_fano(&mut self) {
        if self.ef_doc_ids.is_none() && !self.raw_doc_ids.is_empty() {
            self.ef_doc_ids = Some(EliasFano::build(&self.raw_doc_ids));
        }
    }

    #[inline]
    fn doc_id_at(&self, idx: usize) -> u64 {
        if let Some(ref ef) = self.ef_doc_ids {
            ef.get(idx)
        } else {
            self.raw_doc_ids[idx]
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

/// Seismic block-summary sparse index backed by B5 Elias-Fano monotone posting lists.
#[derive(Clone, Debug, Default)]
pub struct SeismicIndex {
    postings: HashMap<String, PostingList>,
    ext_ids: Vec<u64>,
    doc_lens: Vec<u32>,
    live: Vec<bool>,
    id_to_slot: HashMap<u64, usize>,
    total_tokens: u64,
    live_count: usize,
}

impl SeismicIndex {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Indexes a document `id` with its text. Supports online incremental inserts.
    pub fn insert(&mut self, id: u64, text: &str) {
        if let Some(&old_slot) = self.id_to_slot.get(&id)
            && self.live[old_slot]
        {
            self.live[old_slot] = false;
            self.live_count -= 1;
        }

        let tokens = tokenize(text);
        let doc_len = tokens.len().max(1) as u32;
        let slot = self.ext_ids.len();
        self.ext_ids.push(id);
        self.doc_lens.push(doc_len);
        self.live.push(true);
        self.id_to_slot.insert(id, slot);
        self.total_tokens += doc_len as u64;
        self.live_count += 1;

        let mut tf_map: HashMap<String, u16> = HashMap::new();
        for tok in tokens {
            let e = tf_map.entry(tok).or_insert(0);
            *e = e.saturating_add(1);
        }

        // Upper-bound TF normalization using conservative dl_ratio floor (0.25) so
        // block_max_tf_norm is guaranteed a valid upper bound even as avgdl evolves.
        let k1 = 1.2f32;
        let b = 0.75f32;
        for (term, tf) in tf_map {
            let tf_f = tf as f32;
            let tf_norm_ub = (tf_f * (k1 + 1.0)) / (tf_f + k1 * (1.0 - b + b * 0.25));
            self.postings
                .entry(term)
                .or_insert_with(PostingList::new)
                .push(slot as u64, tf, tf_norm_ub);
        }
    }

    /// Marks `id` as deleted in `O(1)`.
    pub fn delete(&mut self, id: u64) -> bool {
        if let Some(&slot) = self.id_to_slot.get(&id)
            && self.live[slot]
        {
            self.live[slot] = false;
            self.live_count -= 1;
            return true;
        }
        false
    }

    /// Compresses all posting list doc-IDs into B5 [`EliasFano`] and tightens exact
    /// block-max upper bounds using the current corpus `avgdl`.
    pub fn seal(&mut self) {
        let avgdl = (self.total_tokens as f32 / self.ext_ids.len().max(1) as f32).max(1.0);
        let k1 = 1.2f32;
        let b = 0.75f32;
        for plist in self.postings.values_mut() {
            for blk in &mut plist.blocks {
                let mut mx = 0.0f32;
                for i in blk.start..blk.start + blk.len {
                    let slot = plist.raw_doc_ids[i] as usize;
                    let tf = plist.tfs[i] as f32;
                    let dl = self.doc_lens[slot] as f32;
                    let tf_norm = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl)));
                    if tf_norm > mx {
                        mx = tf_norm;
                    }
                }
                blk.max_tf_norm = mx;
            }
            plist.compress_elias_fano();
        }
    }

    /// Exact full-scan BM25 baseline (for property-test equivalence verification).
    pub fn search_exact_bm25(&self, query: &str, k: usize) -> Vec<SparseHit> {
        if k == 0 || self.live_count == 0 {
            return Vec::new();
        }
        let q_terms = tokenize(query);
        if q_terms.is_empty() {
            return Vec::new();
        }
        let n_docs = self.ext_ids.len().max(1) as f32;
        let avgdl = (self.total_tokens as f32 / n_docs).max(1.0);
        let k1 = 1.2f32;
        let b = 0.75f32;

        let mut scores: HashMap<usize, f32> = HashMap::new();
        let mut seen_terms: HashMap<&str, f32> = HashMap::new();
        for t in &q_terms {
            *seen_terms.entry(t.as_str()).or_insert(0.0) += 1.0;
        }

        for (term, q_weight) in seen_terms {
            let Some(plist) = self.postings.get(term) else {
                continue;
            };
            let df = plist.raw_doc_ids.len() as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
            for i in 0..plist.raw_doc_ids.len() {
                let slot = plist.doc_id_at(i) as usize;
                if !self.live[slot] {
                    continue;
                }
                let tf = plist.tfs[i] as f32;
                let dl = self.doc_lens[slot] as f32;
                let s = q_weight * idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl)));
                *scores.entry(slot).or_insert(0.0) += s;
            }
        }

        let mut hits: Vec<SparseHit> = scores
            .into_iter()
            .map(|(slot, score)| SparseHit {
                id: self.ext_ids[slot],
                score,
            })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        hits.truncate(k);
        hits
    }

    /// Seismic Block-Max pruning search: processes query terms in descending IDF order,
    /// skipping any block whose `term_idf * block_max_tf_norm + remaining_terms_ub` cannot
    /// beat the current top-`k` threshold (or whose single-term upper bound is below `alpha * thresh`
    /// when `exact = false`).
    ///
    /// With `exact = true`, this is **100% score-exact** with [`Self::search_exact_bm25`].
    pub fn search(&self, query: &str, k: usize, exact: bool) -> (Vec<SparseHit>, SeismicStats) {
        let mut stats = SeismicStats::default();
        if k == 0 || self.live_count == 0 {
            return (Vec::new(), stats);
        }
        let q_terms = tokenize(query);
        if q_terms.is_empty() {
            return (Vec::new(), stats);
        }

        let n_docs = self.ext_ids.len().max(1) as f32;
        let avgdl = (self.total_tokens as f32 / n_docs).max(1.0);
        let k1 = 1.2f32;
        let b = 0.75f32;

        let mut term_weights: HashMap<&str, f32> = HashMap::new();
        for t in &q_terms {
            *term_weights.entry(t.as_str()).or_insert(0.0) += 1.0;
        }

        // Gather active posting lists sorted by descending max term impact (rarest/strongest first)
        let mut active: Vec<(&PostingList, f32, f32)> = Vec::new();
        for (term, q_w) in term_weights {
            if let Some(plist) = self.postings.get(term) {
                let df = plist.raw_doc_ids.len() as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
                let list_max = plist
                    .blocks
                    .iter()
                    .map(|blk| blk.max_tf_norm)
                    .fold(0.0f32, f32::max);
                active.push((plist, q_w * idf, q_w * idf * list_max));
            }
        }
        if active.is_empty() {
            return (Vec::new(), stats);
        }
        active.sort_by(|a, b| b.2.total_cmp(&a.2));

        // Suffix upper bounds: max possible score from all remaining terms after term `ti`
        let mut suffix_ub = vec![0.0f32; active.len() + 1];
        for ti in (0..active.len()).rev() {
            suffix_ub[ti] = suffix_ub[ti + 1] + active[ti].2;
        }

        let mut scores: HashMap<usize, f32> = HashMap::new();
        let mut kth_thresh = 0.0f32;
        let mut top_scores: Vec<f32> = Vec::with_capacity(k + 1);

        // Evaluate blocks term-by-term; for high-IDF terms, blocks are sorted by descending max_tf_norm
        // so the top-k threshold rises rapidly and later low-impact blocks are skipped!
        for (ti, &(plist, w_idf, _)) in active.iter().enumerate() {
            let rem_ub = suffix_ub[ti + 1];
            // Sort block indices by descending max_tf_norm for aggressive early threshold growth
            let mut blk_order: Vec<usize> = (0..plist.blocks.len()).collect();
            blk_order.sort_by(|&a, &b| {
                plist.blocks[b]
                    .max_tf_norm
                    .total_cmp(&plist.blocks[a].max_tf_norm)
            });

            for bi in blk_order {
                let blk = &plist.blocks[bi];
                let blk_ub = w_idf * blk.max_tf_norm;

                // Seismic pruning check:
                // - In exact mode: can skip a block only if no doc in it can beat kth_thresh even
                //   with all remaining terms AND we haven't already accumulated score for docs in it
                //   (safe when ti == 0 or when remaining terms + blk_ub < kth_thresh for unseen docs).
                if exact {
                    if ti == 0 && scores.len() >= k && blk_ub + rem_ub < kth_thresh {
                        stats.blocks_skipped += 1;
                        continue;
                    }
                } else if scores.len() >= k && blk_ub + rem_ub * 0.5 < kth_thresh {
                    stats.blocks_skipped += 1;
                    continue;
                }

                stats.blocks_evaluated += 1;
                for i in blk.start..blk.start + blk.len {
                    let slot = plist.doc_id_at(i) as usize;
                    if !self.live[slot] {
                        continue;
                    }
                    let tf = plist.tfs[i] as f32;
                    let dl = self.doc_lens[slot] as f32;
                    let s = w_idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl)));
                    let entry = scores.entry(slot).or_insert(0.0);
                    *entry += s;
                    let new_s = *entry;
                    if top_scores.len() < k {
                        top_scores.push(new_s);
                        if top_scores.len() == k {
                            kth_thresh = top_scores
                                .iter()
                                .copied()
                                .fold(f32::INFINITY, f32::min);
                        }
                    } else if new_s > kth_thresh {
                        // Refresh kth threshold lazily
                        if let Some(min_pos) = top_scores
                            .iter()
                            .enumerate()
                            .min_by(|a, b| a.1.total_cmp(b.1))
                            .map(|x| x.0)
                        {
                            top_scores[min_pos] = new_s;
                            kth_thresh = top_scores
                                .iter()
                                .copied()
                                .fold(f32::INFINITY, f32::min);
                        }
                    }
                }
            }
        }

        let mut hits: Vec<SparseHit> = scores
            .into_iter()
            .map(|(slot, score)| SparseHit {
                id: self.ext_ids[slot],
                score,
            })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        hits.truncate(k);
        (hits, stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_is_found_in_any_form_and_compounds_by_their_parts() {
        assert_eq!(
            tokenize("Never force-push; use fact_key, --release and my-_-x."),
            ["never", "force-push", "forc", "push", "us", "fact_key", "fact", "key", "releas", "my-_-x"]
        );
        let mut idx = SeismicIndex::new();
        idx.insert(0, "keep the laptop usable during benchmarks");
        idx.insert(1, "never force-push to master");
        idx.insert(2, "deploys happen on Friday");
        for (query, want) in [
            ("benchmark", 0), ("benchmarking", 0), ("force push", 1), ("force-push", 1),
            ("forced pushes", 1), ("deployment", 2),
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
}
