//! Text search over the memories: BM25, always over all postings of the question's terms.
//!
//! A posting carries all a score needs, so scores are worked out eight at a time and added up in
//! one array over the memories. The best are then picked from that array.

use std::cell::Cell;
use super::names::{Ids, Names};
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

use super::stem::{stem, stem_ascii_in_place};
use crate::simd::select::{find_at_least, guess_least};


const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const BM25_K1_PLUS_1: f32 = BM25_K1 + 1.0;
const BM25_K1_ONE_MINUS_B: f32 = BM25_K1 * (1.0 - BM25_B);
const BM25_K1_B: f32 = BM25_K1 * BM25_B;

/// How many memories are scored at a time: few enough for their scores to stay in the L2 cache.
const STRETCH: usize = 1 << 15;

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

/// That a memory uses a term, and all else that its score depends on.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Posting {
    slot: u32,
    /// How often it uses the term.
    tf: u16,
    /// How long the memory is, or [`LONG`].
    len: u16,
}

/// The memories that use a term. For most terms that is one, and then it needs no allocation.
#[derive(Clone, Debug)]
enum Uses {
    One(Posting),
    Many(Vec<Posting>),
}

impl Uses {
    fn push(&mut self, posting: Posting) {
        match self {
            Self::Many(all) if all.is_empty() => *self = Self::One(posting),
            Self::Many(all) => all.push(posting),
            Self::One(first) => *self = Self::Many(vec![*first, posting]),
        }
    }
}

impl std::ops::Deref for Uses {
    type Target = [Posting];

    #[inline]
    fn deref(&self) -> &[Posting] {
        match self {
            Self::One(posting) => std::slice::from_ref(posting),
            Self::Many(all) => all,
        }
    }
}

/// Stands for all lengths that do not fit. Those are in `doc_lens`.
const LONG: u16 = u16::MAX;
/// Of how many memories at most one may be that long for AVX2 to be worth it around them.
#[cfg(target_arch = "x86_64")]
const LONG_ARE_FEW: usize = 32;

/// Search hit returned by [`SeismicIndex`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseHit {
    pub id: u64,
    pub score: f32,
}

/// Reused between searches, so that they allocate next to nothing.
#[derive(Default)]
struct Scratch {
    /// The scores of the memories in one stretch. All zero between searches.
    scores: Vec<f32>,
    /// The places with a score, if there are too few of them to look at all, and their scores.
    touched: Vec<u32>,
    packed: Vec<f32>,
    found: Vec<u32>,
    q_terms: Vec<(u32, f32)>,
}

thread_local! {
    /// Taken by a search and put back by it, so that one that panics leaves no scores behind.
    static SCRATCH: Cell<Scratch> = Cell::default();
}

/// A hit as a number: the higher its score and then the lower its id, the lower the number. That
/// way the best of many are found without a branch per comparison.
#[inline]
fn rank(id: u64, score: f32) -> u128 {
    u128::from(!score.to_bits()) << 64 | u128::from(id)
}

#[inline]
fn ranked_score(rank: u128) -> f32 {
    f32::from_bits(!((rank >> 64) as u32))
}

/// One term of a question, and how far the search is through its postings.
struct Term<'a> {
    postings: &'a [Posting],
    weight: f32,
    done: usize,
}

/// The first postings of `term` up to the one for slot `end`, eight at a time: see
/// [`SeismicIndex::add_term`].
///
/// # Safety
/// The slots are rising, those still to do are at least `start`, there are at least `end - start`
/// scores, no memory before `end` is too long for a posting, and `touched` has room for all
/// postings if `TOUCH`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_term_avx2<const TOUCH: bool, const AROUND_LONG: bool>(
    term: &mut Term,
    (start, end): (usize, usize),
    per_len: f32,
    scores: &mut [f32],
    touched: &mut Vec<u32>,
) {
    use std::arch::x86_64::*;
    let (weights, per_lens) = (_mm256_set1_ps(term.weight), _mm256_set1_ps(per_len));
    let (base, low) = (_mm256_set1_ps(BM25_K1_ONE_MINUS_B), _mm256_set1_epi32(0xFFFF));
    let mut touched_end = touched.len();
    let (eights, _) = term.postings[term.done..].as_chunks::<8>();
    for eight in eights {
        if eight[7].slot as usize >= end {
            break;
        }
        let mut adds = [0.0f32; 8];
        // SAFETY: eight are there, and for the rest see the caller's promise.
        unsafe {
            let (a, b) = (eight.as_ptr().cast(), eight.as_ptr().add(4).cast());
            // The upper halves of the postings. This swaps their middle pairs, the next line
            // swaps them back.
            let uses = _mm256_shuffle_ps::<0b11_01_11_01>(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
            let uses = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_castps_si256(uses));
            let tf = _mm256_cvtepi32_ps(_mm256_and_si256(uses, low));
            let len = _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(uses));
            let below = _mm256_add_ps(_mm256_add_ps(tf, base), _mm256_mul_ps(len, per_lens));
            let add = _mm256_div_ps(_mm256_mul_ps(weights, tf), below);
            _mm256_storeu_ps(adds.as_mut_ptr(), add);
            for (posting, add) in eight.iter().zip(adds) {
                let place = posting.slot as usize - start;
                let score = scores.get_unchecked_mut(place);
                if TOUCH {
                    touched.as_mut_ptr().add(touched_end).write(place as u32);
                    touched_end += usize::from(*score == 0.0);
                }
                *score += add;
            }
        }
        term.done += 8;
    }
    if TOUCH {
        // SAFETY: everything before `touched_end` was written.
        unsafe { touched.set_len(touched_end) };
    }
}

/// An index of all words in the memories' texts.
#[derive(Clone, Debug)]
pub struct SeismicIndex {
    terms: Names,
    /// For every term its postings, by rising slot.
    postings: Vec<Uses>,
    ext_ids: Ids,
    /// `doc_len as f32` for live docs (`>= 1.0`), `0.0` for deleted docs.
    doc_lens: Vec<f32>,
    id_to_slot: HashMap<u64, u32, FxBuildHasher>,
    /// True while `ext_ids[slot] == slot as u64` for every inserted slot (avoids `id_to_slot` map).
    sequential_ids: bool,
    total_tokens: u64,
    live_count: usize,
    /// Whether some memory is too long for a [`Posting`].
    any_long: bool,
    /// The slots of those memories, rising.
    long_slots: Vec<u32>,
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
            terms: Names::default(),
            postings: Vec::new(),
            ext_ids: Ids::default(),
            doc_lens: Vec::new(),
            id_to_slot: HashMap::with_hasher(FxBuildHasher),
            sequential_ids: true,
            total_tokens: 0,
            live_count: 0,
            any_long: false,
            long_slots: Vec::new(),
            insert_scratch: Vec::new(),
        }
    }

    pub fn reserve_docs(&mut self, additional: usize) {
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
        for (slot, ext_id) in self.ext_ids.iter().enumerate() {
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
        for_each_token(text, |tok| {
            scratch.push(self.terms.find(tok).unwrap_or_else(|| {
                self.postings.push(Uses::Many(Vec::new()));
                self.terms.add(tok)
            }));
        });

        let doc_len = scratch.len().max(1);
        self.ext_ids.push(id);
        self.doc_lens.push(doc_len as f32);
        self.total_tokens += doc_len as u64;
        self.live_count += 1;
        if doc_len >= LONG as usize {
            self.any_long = true;
            self.long_slots.push(slot as u32);
        }

        scratch.sort_unstable();
        for uses in scratch.chunk_by(|a, b| a == b) {
            self.postings[uses[0] as usize].push(Posting {
                slot: slot as u32,
                tf: uses.len().min(u16::MAX as usize) as u16,
                len: doc_len.min(LONG as usize) as u16,
            });
        }
        self.insert_scratch = scratch;
    }

    #[inline]
    fn slot_of(&self, id: u64) -> Option<usize> {
        if self.sequential_ids {
            Some(id as usize).filter(|&s| s < self.doc_lens.len())
        } else {
            self.id_to_slot.get(&id).map(|&s| s as usize)
        }
    }

    /// Marks `id` as deleted in `O(1)`.
    pub fn delete(&mut self, id: u64) -> bool {
        if let Some(slot) = self.slot_of(id)
            && self.doc_lens[slot] > 0.0
        {
            self.doc_lens[slot] = 0.0;
            self.live_count -= 1;
            return true;
        }
        false
    }

    /// Collects deduplicated `(term_id, query_tf)` pairs directly into `out` with zero allocations.
    #[inline]
    fn collect_query_terms(&self, query: &str, out: &mut Vec<(u32, f32)>) {
        out.clear();
        for_each_token(query, |tok| {
            if let Some(tid) = self.terms.find(tok) {
                if let Some(entry) = out.iter_mut().find(|e| e.0 == tid) {
                    entry.1 += 1.0;
                } else {
                    out.push((tid, 1.0));
                }
            }
        });
    }

    /// Finds the `k` memories with the highest BM25 score for `query`, the best one first.
    pub fn search(&self, query: &str, k: usize) -> Vec<SparseHit> {
        self.search_among(query, k, None)
    }

    /// Like [`Self::search`], but only among the memories whose id is in `among`, if it is given.
    pub fn search_among(
        &self,
        query: &str,
        k: usize,
        among: Option<&dyn Fn(u64) -> bool>,
    ) -> Vec<SparseHit> {
        self.search_and_score(query, k, among, &mut [])
    }

    /// Like [`Self::search_among`], and also scores the memories in `also`, whether or not they
    /// are among the best. One that has none of the words or is not here scores 0.
    pub(crate) fn search_and_score(
        &self,
        query: &str,
        k: usize,
        among: Option<&dyn Fn(u64) -> bool>,
        also: &mut [(u64, f32)],
    ) -> Vec<SparseHit> {
        also.iter_mut().for_each(|a| a.1 = 0.0);
        if k == 0 || self.live_count == 0 || query.is_empty() {
            return Vec::new();
        }
        let mut scratch = SCRATCH.take();
        self.collect_query_terms(query, &mut scratch.q_terms);
        let n_docs = self.ext_ids.len() as f32;
        let term = |&(tid, q_weight): &(u32, f32)| {
            let postings = &self.postings[tid as usize][..];
            let df = postings.len() as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
            Term { postings, weight: q_weight * idf * BM25_K1_PLUS_1, done: 0 }
        };
        let mut terms: Vec<Term> = scratch.q_terms.iter().map(term).collect();
        #[cfg(target_arch = "x86_64")]
        let around_long = self.goes_around_long();
        #[cfg(not(target_arch = "x86_64"))]
        let around_long = false;
        let hits = if around_long {
            self.best_around_long(&mut terms, k, among, &mut scratch, also)
        } else {
            self.best::<false>(&mut terms, k, among, &mut scratch, also)
        };
        SCRATCH.set(scratch);
        hits
    }

    /// [`Self::best`] for an index that [`Self::goes_around_long`]. Not inlined, because next to it
    /// the compiler makes the usual one worse, and searches for rare words take 4% longer.
    #[cold]
    #[inline(never)]
    fn best_around_long(
        &self,
        terms: &mut [Term],
        k: usize,
        among: Option<&dyn Fn(u64) -> bool>,
        scratch: &mut Scratch,
        also: &mut [(u64, f32)],
    ) -> Vec<SparseHit> {
        self.best::<true>(terms, k, among, scratch, also)
    }

    /// The search itself. `AROUND_LONG` is for an index that [`Self::goes_around_long`], and gives
    /// the same. It is decided once, so that other indexes do no work for it.
    fn best<const AROUND_LONG: bool>(
        &self,
        terms: &mut [Term],
        k: usize,
        among: Option<&dyn Fn(u64) -> bool>,
        scratch: &mut Scratch,
        also: &mut [(u64, f32)],
    ) -> Vec<SparseHit> {
        let slots = self.ext_ids.len();
        let per_len = BM25_K1_B / (self.total_tokens as f32 / slots as f32).max(1.0);
        let postings: usize = terms.iter().map(|t| t.postings.len()).sum();
        let few = postings * 8 < slots;
        let all_count = self.live_count == slots && among.is_none();
        let counts = |slot: usize| {
            self.doc_lens[slot] > 0.0 && among.is_none_or(|among| among(self.ext_ids.at(slot)))
        };

        let Scratch { scores, touched, packed, found, .. } = scratch;
        if scores.len() < slots.min(STRETCH) {
            scores.resize(slots.min(STRETCH), 0.0);
        }
        let mut best: Vec<u128> = Vec::new();
        for start in (0..slots).step_by(STRETCH) {
            let end = slots.min(start + STRETCH);
            let scores = &mut scores[..end - start];
            touched.clear();
            for term in &mut *terms {
                #[cfg(target_arch = "x86_64")]
                if AROUND_LONG {
                    if few {
                        self.add_term_around_long::<true>(term, (start, end), per_len, scores, touched);
                    } else {
                        self.add_term_around_long::<false>(term, (start, end), per_len, scores, touched);
                    }
                    continue;
                }
                if few {
                    self.add_term::<true, false>(term, (start, end), per_len, scores, touched);
                } else {
                    self.add_term::<false, false>(term, (start, end), per_len, scores, touched);
                }
            }
            for (id, score) in &mut *also {
                if let Some(slot) = self.slot_of(*id)
                    && (start..end).contains(&slot)
                    && self.doc_lens[slot] > 0.0
                {
                    *score = scores[slot - start];
                }
            }
            if few {
                // Their scores move next to each other.
                packed.clear();
                packed.extend(touched.iter().map(|&at| std::mem::take(&mut scores[at as usize])));
            }
            let seen: &[f32] = if few { packed } else { scores };
            let slot = |i: u32| start + if few { touched[i as usize] } else { i } as usize;

            // With `k` already found, only what is as good as the last of them can be among the
            // best. Without, how good that has to be is a guess until `k` are found.
            let enough = best.len() >= k;
            let mut want = k;
            loop {
                let least = if enough {
                    ranked_score(best[k - 1])
                } else {
                    guess_least(seen, want).max(f32::MIN_POSITIVE)
                };
                found.clear();
                find_at_least(seen, least, None, found);
                if !all_count {
                    found.retain(|&i| counts(slot(i)));
                }
                if enough || found.len() >= k || least == f32::MIN_POSITIVE {
                    break;
                }
                want = want.saturating_mul(8);
            }
            best.extend(found.iter().map(|&i| rank(self.ext_ids.at(slot(i)), seen[i as usize])));
            if best.len() >= k {
                best.select_nth_unstable(k - 1);
                best.truncate(k);
            }
            if !few {
                scores.fill(0.0);
            }
        }
        best.sort_unstable();
        best.into_iter().map(|r| SparseHit { id: r as u64, score: ranked_score(r) }).collect()
    }

    /// Adds what a term gives to the scores of the memories from `start` to `end` that use it.
    /// `scores` begins with the one at `start`. With `TOUCH`, the places that had no score before
    /// go into `touched`. `AROUND_LONG` changes nothing here. It gives [`Self::add_term_around_long`]
    /// its own copy, because the compiler makes the usual one worse if it has other callers.
    fn add_term<const TOUCH: bool, const AROUND_LONG: bool>(
        &self,
        term: &mut Term,
        (start, end): (usize, usize),
        per_len: f32,
        scores: &mut [f32],
        touched: &mut Vec<u32>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if !self.any_long && std::arch::is_x86_feature_detected!("avx2") {
            assert_eq!(scores.len(), end - start);
            if TOUCH {
                touched.reserve(term.postings.len());
            }
            // SAFETY: AVX2 is there. Slots are added in rising order, and those before `start`
            // are done. The rest was just made sure of.
            unsafe { add_term_avx2::<TOUCH, AROUND_LONG>(term, (start, end), per_len, scores, touched) };
        }
        for posting in &term.postings[term.done..] {
            let slot = posting.slot as usize;
            if slot >= end {
                break;
            }
            let len = if posting.len < LONG { f32::from(posting.len) } else { self.doc_lens[slot] };
            let tf = f32::from(posting.tf);
            let score = &mut scores[slot - start];
            if TOUCH && *score == 0.0 {
                touched.push((slot - start) as u32);
            }
            *score += (term.weight * tf) / (tf + BM25_K1_ONE_MINUS_B + len * per_len);
            term.done += 1;
        }
    }

    /// Whether so few memories are too long for a [`Posting`] that AVX2 is worth it around them.
    #[cfg(target_arch = "x86_64")]
    fn goes_around_long(&self) -> bool {
        self.any_long
            && self.long_slots.len() * LONG_ARE_FEW <= self.ext_ids.len()
            && std::arch::is_x86_feature_detected!("avx2")
    }

    /// [`Self::add_term`] for an index with a few memories too long for a [`Posting`]: AVX2 up to
    /// each of them, and one at a time for the eight that reach it. To look for them in the loop
    /// over the eights would make all searches a quarter slower.
    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    fn add_term_around_long<const TOUCH: bool>(
        &self,
        term: &mut Term,
        (start, end): (usize, usize),
        per_len: f32,
        scores: &mut [f32],
        touched: &mut Vec<u32>,
    ) {
        assert!(self.goes_around_long() && scores.len() == end - start);
        if TOUCH {
            touched.reserve(term.postings.len());
        }
        let from = self.long_slots.partition_point(|&slot| (slot as usize) < start);
        let mut long = self.long_slots[from..].iter().map(|&slot| slot as usize).peekable();
        while let Some(eighth) = term.postings.get(term.done + 7)
            && (eighth.slot as usize) < end
        {
            let first = term.postings[term.done].slot as usize;
            while long.next_if(|&slot| slot < first).is_some() {}
            let stop = long.peek().map_or(end, |&slot| slot.min(end));
            if (eighth.slot as usize) < stop {
                // SAFETY: AVX2 is there. Slots are added in rising order, and those before `start`
                // are done. No memory from `first` to `stop` is too long. There was room in
                // `touched` for all postings, and each has taken one place at most.
                unsafe { add_term_avx2::<TOUCH, true>(term, (start, stop), per_len, scores, touched) };
            } else {
                let upto = &term.postings[..term.done + 8];
                let mut eight = Term { postings: upto, weight: term.weight, done: term.done };
                self.add_term::<TOUCH, true>(&mut eight, (start, end), per_len, scores, touched);
                term.done = eight.done;
            }
        }
        self.add_term::<TOUCH, true>(term, (start, end), per_len, scores, touched);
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
            let hits = idx.search(query, 3);
            assert_eq!(hits.first().map(|h| h.id), Some(want), "{query}");
        }
    }

    /// The same search, written as plainly as possible.
    fn plain_search(idx: &SeismicIndex, query: &str, k: usize) -> Vec<SparseHit> {
        let n = idx.ext_ids.len();
        let per_len = BM25_K1_B / (idx.total_tokens as f32 / n as f32).max(1.0);
        let mut scores = vec![0.0f32; n];
        let mut q_terms = Vec::new();
        idx.collect_query_terms(query, &mut q_terms);
        for (tid, q_weight) in q_terms {
            let postings = &idx.postings[tid as usize];
            let (n, df) = (n as f32, postings.len() as f32);
            let weight = q_weight * ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01) * 2.2;
            for p in postings.iter() {
                let len = idx.doc_lens[p.slot as usize];
                if len > 0.0 {
                    let below = f32::from(p.tf) + BM25_K1_ONE_MINUS_B + len * per_len;
                    scores[p.slot as usize] += weight * f32::from(p.tf) / below;
                }
            }
        }
        let mut hits: Vec<SparseHit> = (0..n)
            .filter(|&slot| scores[slot] > 0.0)
            .map(|slot| SparseHit { id: idx.ext_ids.at(slot), score: scores[slot] })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        hits.truncate(k);
        hits
    }

    #[test]
    fn finds_what_a_plain_search_finds() {
        let mut seed = 17u64;
        let mut random = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as usize % n
        };
        // Words from very common to very rare ones, so that both few and most memories get a
        // score, over more memories than one stretch has.
        let words: Vec<String> = (0..200).map(|w| format!("w{w}")).collect();
        for (memories, sequential, longest) in
            [(1, true, 9), (40, true, 40), (900, false, 40), (3000, true, 70_000), (STRETCH + 9000, true, 9)]
        {
            let mut idx = SeismicIndex::new();
            for i in 0..memories {
                let len = if longest > 100 && i % 700 == 3 { longest } else { 1 + random(longest.min(40)) };
                let mut text = String::new();
                for _ in 0..len {
                    let below = 1 + random(200);
                    text.push_str(&words[random(below)]);
                    text.push(' ');
                }
                idx.insert(if sequential { i as u64 } else { random(2000) as u64 }, &text);
                if i % 13 == 5 {
                    idx.delete(random(i) as u64);
                }
            }
            for q in ["w0", "w199", "w3 w7 w3", "w0 w1 w2 w40 w90 w150", "w180 w190 w195", "nothing"] {
                for k in [1, 7, 60, 600] {
                    let (hits, plain) = (idx.search(q, k), plain_search(&idx, q, k));
                    assert_eq!(hits, plain, "{memories} memories, {q}, k = {k}");
                    let mut also: Vec<(u64, f32)> =
                        (0..memories as u64).step_by(97).map(|id| (id, 9.0)).collect();
                    assert_eq!(idx.search_and_score(q, k, None, &mut also), plain);
                    let all = plain_search(&idx, q, usize::MAX);
                    for (id, score) in also {
                        let want = all.iter().find(|h| h.id == id).map_or(0.0, |h| h.score);
                        assert_eq!(score, want, "{memories} memories, {q}, id {id}");
                    }
                }
            }
        }
    }

    fn check_against_plain(
        idx: &SeismicIndex,
        query: &str,
        ks: &[usize],
        also_ids: &[u64],
    ) {
        let all = plain_search(idx, query, usize::MAX);
        let want_of = |id: u64| all.iter().find(|h| h.id == id).map_or(0.0, |h| h.score);
        for &k in ks {
            let plain = plain_search(idx, query, k);
            assert_eq!(idx.search(query, k), plain, "{query}, k {k}");
            let mut also: Vec<(u64, f32)> = also_ids.iter().map(|&id| (id, 9.0)).collect();
            assert_eq!(
                idx.search_and_score(query, k, None, &mut also),
                plain,
                "{query}, k {k}"
            );
            for (id, score) in also {
                assert_eq!(score, want_of(id), "{query}, k {k}, also {id}");
            }
        }
    }

    #[test]
    fn long_documents_in_every_lane_match_the_plain_search() {
        for length in [65534, 65535, 65536, 70000] {
            let long = "ww ".repeat(length);
            for group in 0..3 {
                for lane in 0..8 {
                    let slot = group * 8 + lane;
                    let mut idx = SeismicIndex::new();
                    for i in 0..40 {
                        if i == slot {
                            idx.insert(i as u64, &long);
                        } else {
                            idx.insert(i as u64, "ww");
                        }
                    }
                    assert_eq!(idx.doc_lens[slot], length as f32);
                    assert!(idx.long_slots.len() * 32 <= 40, "AVX2 has to be used");
                    check_against_plain(&idx, "ww", &[1, 7, 40, 100], &[slot as u64, 0]);
                    check_against_plain(&idx, "ww ww", &[1, 24], &[slot as u64]);
                }
            }
        }
    }

    #[test]
    fn several_and_all_long_documents_in_one_group_match_the_plain_search() {
        let lengths = [
            65534usize, 70000, 65535, 65536, 70000, 70000, 70000, 65535,
            1, 70000, 1, 65535, 1, 1, 70000, 1,
            1, 1, 1, 1, 1, 1, 1, 1,
        ];
        let mut idx = SeismicIndex::new();
        for (i, &len) in lengths.iter().enumerate() {
            if len == 1 {
                idx.insert(i as u64, "ww");
            } else {
                idx.insert(i as u64, &"ww ".repeat(len));
            }
            assert_eq!(idx.doc_lens[i], len as f32);
        }
        // At first with so many long ones that all is scalar, then with AVX2 around them.
        for memories in [24, 32 * lengths.len()] {
            for i in idx.doc_lens.len()..memories {
                idx.insert(i as u64, "ww ww xx");
            }
            assert_eq!(idx.long_slots.len() * 32 <= memories, memories > 24);
            check_against_plain(&idx, "ww", &[1, 5, 16, 24], &[0, 3, 9, 15]);
            check_against_plain(&idx, "ww ww", &[1, 24], &[0, 7]);
        }
    }

    #[test]
    fn deleting_a_long_document_or_its_neighbour_matches_the_plain_search() {
        let mut idx = SeismicIndex::new();
        for i in 0..72 {
            if i == 3 {
                idx.insert(i as u64, &"ww ".repeat(70000));
            } else if i == 10 {
                idx.insert(i as u64, &"ww ".repeat(65535));
            } else {
                idx.insert(i as u64, "ww");
            }
        }
        assert!(idx.long_slots.len() * 32 <= 72);
        assert!(idx.delete(4));
        assert_eq!(idx.doc_lens[4], 0.0);
        check_against_plain(&idx, "ww", &[1, 7, 24], &[3, 4, 10]);
        assert!(idx.delete(3));
        assert_eq!(idx.doc_lens[3], 0.0);
        check_against_plain(&idx, "ww", &[1, 7, 24], &[3, 4, 10]);
    }

    #[test]
    fn long_documents_at_a_stretch_boundary_match_the_plain_search() {
        let slots = STRETCH + 16;
        let mut idx = SeismicIndex::new();
        let mut long_ids = Vec::new();
        for slot in 0..slots {
            let long_len = match slot {
                x if x == STRETCH - 1 => Some(70000),
                x if x == STRETCH => Some(65535),
                x if x == STRETCH + 1 => Some(65536),
                _ => None,
            };
            if let Some(len) = long_len {
                let mut text = "common ".repeat(len - 1);
                text.push_str("rare");
                idx.insert(slot as u64, &text);
                assert_eq!(idx.doc_lens[slot], len as f32);
                long_ids.push(slot as u64);
            } else if (STRETCH - 8..STRETCH + 8).contains(&slot) {
                idx.insert(slot as u64, "common rare");
            } else {
                idx.insert(slot as u64, "common");
            }
        }
        check_against_plain(&idx, "common", &[1, 10, 100], &long_ids);
        check_against_plain(&idx, "rare", &[1, 10, 100], &long_ids);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_goes_around_a_long_document() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // Few enough long ones for AVX2, at the start, the middle and the end of eight, two next
        // to each other, and one among the last postings.
        let long = [0, 13, 14, 31, 194];
        let mut idx = SeismicIndex::new();
        for slot in 0..195 {
            idx.insert(slot, &"ww ".repeat(if long.contains(&slot) { 65_535 + slot as usize } else { 1 + slot as usize % 5 }));
        }
        assert!(idx.long_slots.iter().map(|&slot| u64::from(slot)).eq(long));
        assert!(idx.goes_around_long());
        let postings = &idx.postings[idx.terms.find("ww").unwrap() as usize][..];
        for (start, end) in [(0, 195), (0, 190), (0, 14), (0, 7)] {
            let mut scores = vec![0.0f32; end - start];
            let mut touched = Vec::with_capacity(195);
            let mut term = Term { postings, weight: 2.3, done: 0 };
            idx.add_term_around_long::<true>(&mut term, (start, end), 0.17, &mut scores, &mut touched);
            assert_eq!(term.done, end);
            let (mut plain, mut plain_touched) = (vec![0.0f32; end - start], Vec::new());
            let mut term = Term { postings, weight: 2.3, done: 0 };
            idx.add_term::<true, false>(&mut term, (start, end), 0.17, &mut plain, &mut plain_touched);
            assert!(scores.iter().zip(&plain).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(touched, plain_touched);
        }
        check_against_plain(&idx, "ww", &[1, 7, 195], &[0, 1, 13, 14, 31, 194]);
    }
}
