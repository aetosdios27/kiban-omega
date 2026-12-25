//! Temporal Session Burst Retrieval, Boundary Partitioning & Typed Budgeted Max-Coverage.
//!
//! Provides pure-`std` retrieval primitives for structuring heterogeneous workspace
//! artifacts (chat bursts, pull requests, documents, meetings) into temporal sessions,
//! fusing session-level lexical and top-3 chunk reciprocal-rank signals, partitioning
//! internal vs. external boundary decoys, and composing hybrid results with a typed
//! Khuller–Moss–Naor budgeted maximum-coverage prefix sized via spectral entropy.

use std::collections::{BTreeMap, HashMap, HashSet};

/// Default inter-message timestamp gap (24 hours) that triggers a new burst session.
pub const DEFAULT_SESSION_GAP_SECS: f64 = 86_400.0;

/// Default artifact kinds eligible for temporal channel-burst grouping.
pub const DEFAULT_BURST_KINDS: &[&str] = &["slack", "chat"];

/// Default Reciprocal Rank Fusion smoothing constant `k`.
pub const DEFAULT_RRF_K: f32 = 60.0;

/// Number of top-ranked member chunks aggregated per session for `T3(u)` mass.
pub const TOP_K_CHUNK_MASS: usize = 3;

/// Default external-member ratio threshold separating internal from external sessions.
pub const DEFAULT_EXTERNAL_THRESHOLD: f32 = 0.5;

// ---------------------------------------------------------------------------
// 1. Timestamp-Gap Temporal Session Segmentation
// ---------------------------------------------------------------------------

/// Metadata for a single retrievable workspace artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct ArtifactMeta {
    /// Unique artifact identifier.
    pub id: u64,
    /// Logical channel, thread, or container identifier.
    pub channel: String,
    /// Artifact kind (e.g., `"slack"`, `"chat"`, `"pr"`, `"doc"`, `"meeting"`).
    pub kind: String,
    /// Unix timestamp in seconds.
    pub timestamp_secs: f64,
    /// Whether this artifact originates from an external/untrusted boundary.
    pub is_external: bool,
    /// Extracted entities grouped by entity type (e.g., `"person" -> ["alice"]`).
    pub typed_entities: HashMap<String, Vec<String>>,
}

/// A segmented temporal session unit containing one or more chronologically ordered artifacts.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionUnit {
    /// Dense 0-based index of this session unit within the segmented output.
    pub unit_id: usize,
    /// Channel identifier shared by members of this session.
    pub channel: String,
    /// Primary artifact kind of this session.
    pub kind: String,
    /// Chronologically ordered artifact IDs belonging to this session.
    pub artifact_ids: Vec<u64>,
    /// Earliest member timestamp in seconds.
    pub start_ts: f64,
    /// Latest member timestamp in seconds.
    pub end_ts: f64,
    /// Fraction of member artifacts with `is_external == true`, in `[0.0, 1.0]`.
    pub external_ratio: f32,
    /// Whether this session was formed from a burst-eligible artifact kind.
    pub is_burst: bool,
}

/// Segments artifacts into temporal burst sessions and singleton units.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSegmenter {
    /// Maximum allowed timestamp gap (seconds) between consecutive messages in one burst.
    pub gap_secs: f64,
    /// Artifact kinds grouped into temporal bursts by channel.
    pub burst_kinds: Vec<String>,
}

impl Default for SessionSegmenter {
    fn default() -> Self {
        Self {
            gap_secs: DEFAULT_SESSION_GAP_SECS,
            burst_kinds: DEFAULT_BURST_KINDS
                .iter()
                .map(|&s| s.to_string())
                .collect(),
        }
    }
}

impl SessionSegmenter {
    /// Creates a segmenter with custom gap threshold and burst-eligible kinds.
    pub fn new(gap_secs: f64, burst_kinds: &[&str]) -> Self {
        let gap = if gap_secs.is_finite() && gap_secs >= 0.0 {
            gap_secs
        } else {
            DEFAULT_SESSION_GAP_SECS
        };
        Self {
            gap_secs: gap,
            burst_kinds: burst_kinds.iter().map(|&s| s.to_string()).collect(),
        }
    }

    /// Segments `artifacts` using this instance's configured parameters.
    pub fn segment_artifacts(&self, artifacts: &[ArtifactMeta]) -> Vec<SessionUnit> {
        let kinds: Vec<&str> = self.burst_kinds.iter().map(String::as_str).collect();
        Self::segment(artifacts, self.gap_secs, &kinds)
    }

    /// Groups burst-eligible artifacts by `channel`, sorts each channel chronologically,
    /// and splits whenever consecutive `timestamp_secs` gap strictly exceeds `gap_secs`.
    ///
    /// Non-burst artifacts (PRs, docs, meetings, URLs, etc.) become singleton [`SessionUnit`]s.
    /// Computes each unit's `external_ratio` as the fraction of members with `is_external == true`.
    pub fn segment(
        artifacts: &[ArtifactMeta],
        gap_secs: f64,
        burst_kinds: &[&str],
    ) -> Vec<SessionUnit> {
        if artifacts.is_empty() {
            return Vec::new();
        }

        let effective_gap = if gap_secs.is_finite() && gap_secs >= 0.0 {
            gap_secs
        } else {
            DEFAULT_SESSION_GAP_SECS
        };

        let burst_set: HashSet<&str> = burst_kinds.iter().copied().collect();
        let mut by_channel: BTreeMap<&str, Vec<&ArtifactMeta>> = BTreeMap::new();
        let mut singletons: Vec<&ArtifactMeta> = Vec::new();

        for art in artifacts {
            if burst_set.contains(art.kind.as_str()) {
                by_channel.entry(art.channel.as_str()).or_default().push(art);
            } else {
                singletons.push(art);
            }
        }

        let mut units: Vec<SessionUnit> = Vec::with_capacity(by_channel.len() + singletons.len());

        for (channel, mut group) in by_channel {
            group.sort_by(|a, b| {
                a.timestamp_secs
                    .total_cmp(&b.timestamp_secs)
                    .then_with(|| a.id.cmp(&b.id))
            });

            let mut start = 0usize;
            for i in 1..group.len() {
                let delta = group[i].timestamp_secs - group[i - 1].timestamp_secs;
                if !delta.is_finite() || delta > effective_gap {
                    units.push(build_burst_unit(units.len(), channel, &group[start..i]));
                    start = i;
                }
            }
            units.push(build_burst_unit(units.len(), channel, &group[start..]));
        }

        for art in singletons {
            units.push(SessionUnit {
                unit_id: units.len(),
                channel: art.channel.clone(),
                kind: art.kind.clone(),
                artifact_ids: vec![art.id],
                start_ts: art.timestamp_secs,
                end_ts: art.timestamp_secs,
                external_ratio: if art.is_external { 1.0 } else { 0.0 },
                is_burst: false,
            });
        }

        units
    }

    /// Builds a lookup map from `artifact_id -> unit_idx` for a slice of segmented units.
    pub fn artifact_to_unit_map(units: &[SessionUnit]) -> HashMap<u64, usize> {
        let total_ids: usize = units.iter().map(|u| u.artifact_ids.len()).sum();
        let mut map = HashMap::with_capacity(total_ids);
        for (idx, unit) in units.iter().enumerate() {
            for &aid in &unit.artifact_ids {
                map.insert(aid, idx);
            }
        }
        map
    }
}

fn build_burst_unit(unit_id: usize, channel: &str, members: &[&ArtifactMeta]) -> SessionUnit {
    debug_assert!(!members.is_empty());
    let mut artifact_ids = Vec::with_capacity(members.len());
    let mut external_count = 0usize;
    for art in members {
        artifact_ids.push(art.id);
        if art.is_external {
            external_count += 1;
        }
    }
    let external_ratio = (external_count as f64 / members.len() as f64) as f32;
    SessionUnit {
        unit_id,
        channel: channel.to_string(),
        kind: members[0].kind.clone(),
        artifact_ids,
        start_ts: members[0].timestamp_secs,
        end_ts: members[members.len() - 1].timestamp_secs,
        external_ratio,
        is_burst: true,
    }
}

// ---------------------------------------------------------------------------
// 2. Session-Level RRF Scoring & Chronological Expansion
// ---------------------------------------------------------------------------

/// Result of fusing session-level BM25 rank with top-3 chunk reciprocal-rank mass `T3(u)`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredSession {
    /// Index of the [`SessionUnit`] in the segmented session slice.
    pub unit_idx: usize,
    /// Fused `RRF(bm25_rank, T3_rank)` score.
    pub rrf_score: f32,
    /// 1-based rank of this session by BM25 score, if present in `bm25_session_ranks`.
    pub bm25_rank: Option<usize>,
    /// Top-3 chunk reciprocal-rank mass `T3(u) = sum_{top 3} 1 / (rrf_k + rank)`.
    pub top3_mass: f32,
    /// 1-based rank of this session by `T3(u)`, if any member appeared in `chunk_rankings`.
    pub top3_rank: Option<usize>,
}

/// Computes session-level fused RRF scores from BM25 session scores and chunk rankings.
///
/// For each session `u`, computes the top-3 reciprocal-rank mass
/// `T3(u) = sum_{top 3} 1 / (rrf_k + rank)` over its highest-ranked member chunks
/// (deduplicated per artifact ID), ranks sessions by BM25 score and by `T3(u)`,
/// and fuses both rankings via `RRF(bm25_rank, T3_rank)`.
pub fn score_sessions_rrf(
    bm25_session_ranks: &[(usize, f32)],
    chunk_rankings: &[(u64, usize)],
    art_to_unit: &HashMap<u64, usize>,
    rrf_k: f32,
) -> Vec<ScoredSession> {
    let k = if rrf_k.is_finite() && rrf_k > 0.0 {
        rrf_k as f64
    } else {
        DEFAULT_RRF_K as f64
    };

    // 1. Deduplicate BM25 scores per unit (keeping the highest finite score) and rank.
    let mut best_bm25: HashMap<usize, f32> = HashMap::with_capacity(bm25_session_ranks.len());
    for &(unit_idx, score) in bm25_session_ranks {
        if !score.is_finite() {
            continue;
        }
        best_bm25
            .entry(unit_idx)
            .and_modify(|cur| {
                if score > *cur {
                    *cur = score;
                }
            })
            .or_insert(score);
    }

    let mut bm25_sorted: Vec<(usize, f32)> = best_bm25.into_iter().collect();
    bm25_sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut bm25_rank_map: HashMap<usize, usize> = HashMap::with_capacity(bm25_sorted.len());
    for (pos, &(unit_idx, _)) in bm25_sorted.iter().enumerate() {
        bm25_rank_map.insert(unit_idx, pos + 1);
    }

    // 2. Collect best (minimum) chunk rank per (unit_idx, artifact_id), then compute T3(u).
    let mut per_unit_best_art_rank: HashMap<usize, HashMap<u64, usize>> = HashMap::new();
    for &(art_id, rank) in chunk_rankings {
        if let Some(&unit_idx) = art_to_unit.get(&art_id) {
            per_unit_best_art_rank
                .entry(unit_idx)
                .or_default()
                .entry(art_id)
                .and_modify(|best| {
                    if rank < *best {
                        *best = rank;
                    }
                })
                .or_insert(rank);
        }
    }

    let mut top3_masses: Vec<(usize, f64)> = Vec::with_capacity(per_unit_best_art_rank.len());
    for (unit_idx, art_ranks) in per_unit_best_art_rank {
        let mut ranks: Vec<usize> = art_ranks.into_values().collect();
        ranks.sort_unstable();
        let mass: f64 = ranks
            .into_iter()
            .take(TOP_K_CHUNK_MASS)
            .map(|r| 1.0 / (k + r as f64))
            .sum();
        if mass > 0.0 {
            top3_masses.push((unit_idx, mass));
        }
    }

    top3_masses.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut top3_info: HashMap<usize, (f64, usize)> = HashMap::with_capacity(top3_masses.len());
    for (pos, &(unit_idx, mass)) in top3_masses.iter().enumerate() {
        top3_info.insert(unit_idx, (mass, pos + 1));
    }

    // 3. Fuse rankings over the union of candidate sessions.
    let mut all_units: HashSet<usize> =
        HashSet::with_capacity(bm25_rank_map.len() + top3_info.len());
    all_units.extend(bm25_rank_map.keys().copied());
    all_units.extend(top3_info.keys().copied());

    let mut scored: Vec<ScoredSession> = Vec::with_capacity(all_units.len());
    for unit_idx in all_units {
        let bm25_rank = bm25_rank_map.get(&unit_idx).copied();
        let (top3_mass, top3_rank) = match top3_info.get(&unit_idx) {
            Some(&(mass, rank)) => (mass, Some(rank)),
            None => (0.0, None),
        };

        let mut rrf = 0.0_f64;
        if let Some(r) = bm25_rank {
            rrf += 1.0 / (k + r as f64);
        }
        if let Some(r) = top3_rank {
            rrf += 1.0 / (k + r as f64);
        }

        scored.push(ScoredSession {
            unit_idx,
            rrf_score: rrf as f32,
            bm25_rank,
            top3_mass: top3_mass as f32,
            top3_rank,
        });
    }

    scored.sort_by(|a, b| {
        b.rrf_score
            .total_cmp(&a.rrf_score)
            .then_with(|| b.top3_mass.total_cmp(&a.top3_mass))
            .then_with(|| a.unit_idx.cmp(&b.unit_idx))
    });

    scored
}

/// Expands winning sessions in rank order, emitting each session's member artifacts
/// chronologically and deduplicating across sessions up to `limit`.
pub fn expand_sessions(
    ranked_unit_indices: &[usize],
    units: &[SessionUnit],
    limit: usize,
) -> Vec<u64> {
    if limit == 0 || ranked_unit_indices.is_empty() || units.is_empty() {
        return Vec::new();
    }

    let mut expanded = Vec::with_capacity(limit.min(ranked_unit_indices.len().saturating_mul(4)));
    let mut seen: HashSet<u64> = HashSet::with_capacity(limit);

    for &unit_idx in ranked_unit_indices {
        let Some(unit) = units.get(unit_idx) else {
            continue;
        };
        for &aid in &unit.artifact_ids {
            if seen.insert(aid) {
                expanded.push(aid);
                if expanded.len() >= limit {
                    return expanded;
                }
            }
        }
    }

    expanded
}

// ---------------------------------------------------------------------------
// 3. External-Boundary Partitioning
// ---------------------------------------------------------------------------

/// Stably partitions `ranked_unit_indices` into internal sessions
/// (`external_ratio <= threshold`) followed by external sessions
/// (`external_ratio > threshold`), preserving relative order within each partition.
///
/// When `allow_external` is `true`, returns `ranked_unit_indices` unchanged.
pub fn partition_by_boundary(
    ranked_unit_indices: &[usize],
    units: &[SessionUnit],
    threshold: f32,
    allow_external: bool,
) -> Vec<usize> {
    if allow_external || ranked_unit_indices.is_empty() {
        return ranked_unit_indices.to_vec();
    }

    let eff_threshold = if threshold.is_finite() {
        threshold
    } else {
        DEFAULT_EXTERNAL_THRESHOLD
    };

    let mut internal = Vec::with_capacity(ranked_unit_indices.len());
    let mut external = Vec::new();

    for &unit_idx in ranked_unit_indices {
        let is_external_session = units
            .get(unit_idx)
            .is_some_and(|u| u.external_ratio > eff_threshold);
        if is_external_session {
            external.push(unit_idx);
        } else {
            internal.push(unit_idx);
        }
    }

    internal.extend(external);
    internal
}

// ---------------------------------------------------------------------------
// 4. Typed Budgeted Maximum-Coverage Prefix & Hybrid Composition
// ---------------------------------------------------------------------------

/// Configuration for Khuller–Moss–Naor typed budgeted maximum-coverage selection.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedCoverageConfig {
    /// Maximum number of top-ranked candidates considered in the greedy pool (default: `100`).
    pub pool_size: usize,
    /// Number of prefix artifacts selected for maximum entity coverage (default: `8`).
    pub prefix_k: usize,
    /// Optional entity type filter (e.g., `Some("person".into())`).
    /// When `None`, unions all entity types as an untyped fallback.
    pub target_entity_type: Option<String>,
    /// Rank-discount exponent in `(1 + rank)^rank_exponent` (default: `0.5`).
    pub rank_exponent: f64,
    /// Additive epsilon in the gain numerator to preserve rank order on ties (default: `1e-6`).
    pub gain_epsilon: f64,
}

impl Default for TypedCoverageConfig {
    fn default() -> Self {
        Self {
            pool_size: 100,
            prefix_k: 8,
            target_entity_type: None,
            rank_exponent: 0.5,
            gain_epsilon: 1e-6,
        }
    }
}

/// Extracts the deduplicated entity set `E_type(a)` for a single artifact.
fn extract_artifact_entities<'a>(
    meta: &'a ArtifactMeta,
    target_type: Option<&str>,
) -> HashSet<&'a str> {
    let mut set = HashSet::new();
    match target_type {
        Some(ty) => {
            if let Some(vals) = meta.typed_entities.get(ty) {
                for v in vals {
                    set.insert(v.as_str());
                }
            }
        }
        None => {
            for vals in meta.typed_entities.values() {
                for v in vals {
                    set.insert(v.as_str());
                }
            }
        }
    }
    set
}

/// Selects up to `config.prefix_k` artifacts from the top-`config.pool_size` ranked
/// candidates via budgeted submodular greedy maximum coverage:
///
/// `gain(a) = (sum_{e in E_type(a) \ covered} ln(N / (1 + df(e))) + eps) / (1 + rank(a))^rank_exponent`
///
/// where `N` is the corpus size (`artifacts.len()`) and `df(e)` is the document frequency
/// of entity `e` across `artifacts` (for `target_entity_type`, or across all types when `None`).
pub fn select_typed_coverage_prefix(
    ranked_candidates: &[u64],
    artifacts: &HashMap<u64, ArtifactMeta>,
    config: &TypedCoverageConfig,
) -> Vec<u64> {
    if config.prefix_k == 0 || config.pool_size == 0 || ranked_candidates.is_empty() {
        return Vec::new();
    }

    let target_type = config.target_entity_type.as_deref();
    let rank_exp = if config.rank_exponent.is_finite() && config.rank_exponent >= 0.0 {
        config.rank_exponent
    } else {
        0.5
    };
    let eps = if config.gain_epsilon.is_finite() && config.gain_epsilon > 0.0 {
        config.gain_epsilon
    } else {
        1e-6
    };

    // Deduplicate candidate pool preserving earliest (best) rank up to `pool_size`.
    let mut pool_ids: Vec<(u64, usize)> = Vec::with_capacity(config.pool_size.min(ranked_candidates.len()));
    let mut seen_pool: HashSet<u64> = HashSet::with_capacity(config.pool_size.min(ranked_candidates.len()));
    for (rank, &aid) in ranked_candidates.iter().enumerate() {
        if pool_ids.len() >= config.pool_size {
            break;
        }
        if seen_pool.insert(aid) {
            pool_ids.push((aid, rank));
        }
    }

    let select_count = config.prefix_k.min(pool_ids.len());

    // Compute corpus-level document frequency df(e) for the requested entity type.
    let mut df: HashMap<&str, usize> = HashMap::new();
    for meta in artifacts.values() {
        for ent in extract_artifact_entities(meta, target_type) {
            *df.entry(ent).or_insert(0) += 1;
        }
    }
    let corpus_n = artifacts.len().max(pool_ids.len()).max(1) as f64;

    // Precompute deduplicated entity lists and rank denominators for each pool candidate.
    let mut pool_entities: Vec<Vec<&str>> = Vec::with_capacity(pool_ids.len());
    let mut pool_denoms: Vec<f64> = Vec::with_capacity(pool_ids.len());
    for &(aid, rank) in &pool_ids {
        let ents: Vec<&str> = artifacts
            .get(&aid)
            .map(|m| extract_artifact_entities(m, target_type).into_iter().collect())
            .unwrap_or_default();
        pool_entities.push(ents);
        pool_denoms.push((1.0 + rank as f64).powf(rank_exp));
    }

    let mut chosen_mask = vec![false; pool_ids.len()];
    let mut covered: HashSet<&str> = HashSet::new();
    let mut selected = Vec::with_capacity(select_count);

    for _ in 0..select_count {
        let mut best_idx: Option<usize> = None;
        let mut best_gain = f64::NEG_INFINITY;

        for i in 0..pool_ids.len() {
            if chosen_mask[i] {
                continue;
            }
            let mut idf_sum = 0.0_f64;
            for &ent in &pool_entities[i] {
                if !covered.contains(ent) {
                    let doc_freq = df.get(ent).copied().unwrap_or(0) as f64;
                    let idf = (corpus_n / (1.0 + doc_freq)).ln().max(0.0);
                    idf_sum += idf;
                }
            }
            let gain = (idf_sum + eps) / pool_denoms[i];

            let is_better = match best_idx {
                None => true,
                Some(prev) => {
                    gain > best_gain
                        || (gain == best_gain && pool_ids[i].1 < pool_ids[prev].1)
                        || (gain == best_gain
                            && pool_ids[i].1 == pool_ids[prev].1
                            && pool_ids[i].0 < pool_ids[prev].0)
                }
            };
            if is_better {
                best_gain = gain;
                best_idx = Some(i);
            }
        }

        let Some(winner) = best_idx else {
            break;
        };
        chosen_mask[winner] = true;
        selected.push(pool_ids[winner].0);
        for &ent in &pool_entities[winner] {
            covered.insert(ent);
        }
    }

    selected
}

/// Composes a hybrid retrieval result of length at most `limit`:
///
/// 1. Places the `prefix_k` typed budgeted maximum-coverage artifacts first.
/// 2. Appends unique artifacts from the boundary-partitioned chronological session
///    expansion until `limit` is reached.
#[allow(clippy::too_many_arguments)]
pub fn compose_hybrid_result(
    ranked_candidates: &[u64],
    artifacts: &HashMap<u64, ArtifactMeta>,
    ranked_unit_indices: &[usize],
    units: &[SessionUnit],
    external_threshold: f32,
    allow_external: bool,
    coverage_config: &TypedCoverageConfig,
    limit: usize,
) -> Vec<u64> {
    if limit == 0 {
        return Vec::new();
    }

    let mut effective_cfg = coverage_config.clone();
    effective_cfg.prefix_k = effective_cfg.prefix_k.min(limit);

    let prefix = select_typed_coverage_prefix(ranked_candidates, artifacts, &effective_cfg);

    let mut result = Vec::with_capacity(limit);
    let mut seen: HashSet<u64> = HashSet::with_capacity(limit);
    for aid in prefix {
        if seen.insert(aid) {
            result.push(aid);
            if result.len() >= limit {
                return result;
            }
        }
    }

    let partitioned =
        partition_by_boundary(ranked_unit_indices, units, external_threshold, allow_external);
    let expanded = expand_sessions(&partitioned, units, limit.saturating_add(result.len()));

    for aid in expanded {
        if seen.insert(aid) {
            result.push(aid);
            if result.len() >= limit {
                break;
            }
        }
    }

    result
}

/// Same as [`compose_hybrid_result`], using a precomputed entity document-frequency table and a
/// direct typed-entity lookup closure to avoid rebuilding corpus-wide maps per query.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compose_hybrid_result_cached<'a>(
    ranked_candidates: &[u64],
    corpus_len: usize,
    df: Option<&HashMap<String, usize>>,
    typed_entities_of: impl Fn(u64) -> Option<&'a HashMap<String, Vec<String>>>,
    ranked_unit_indices: &[usize],
    units: &[SessionUnit],
    external_threshold: f32,
    allow_external: bool,
    coverage_config: &TypedCoverageConfig,
    limit: usize,
) -> Vec<u64> {
    if limit == 0 {
        return Vec::new();
    }

    let prefix_k = coverage_config.prefix_k.min(limit);
    let prefix = if prefix_k == 0 || coverage_config.pool_size == 0 || ranked_candidates.is_empty()
    {
        Vec::new()
    } else {
        let target_type = coverage_config.target_entity_type.as_deref();
        let rank_exp = if coverage_config.rank_exponent.is_finite()
            && coverage_config.rank_exponent >= 0.0
        {
            coverage_config.rank_exponent
        } else {
            0.5
        };
        let eps = if coverage_config.gain_epsilon.is_finite() && coverage_config.gain_epsilon > 0.0
        {
            coverage_config.gain_epsilon
        } else {
            1e-6
        };

        let mut pool_ids: Vec<(u64, usize)> =
            Vec::with_capacity(coverage_config.pool_size.min(ranked_candidates.len()));
        let mut seen_pool: HashSet<u64> =
            HashSet::with_capacity(coverage_config.pool_size.min(ranked_candidates.len()));
        for (rank, &aid) in ranked_candidates.iter().enumerate() {
            if pool_ids.len() >= coverage_config.pool_size {
                break;
            }
            if seen_pool.insert(aid) {
                pool_ids.push((aid, rank));
            }
        }

        let select_count = prefix_k.min(pool_ids.len());
        let corpus_n = corpus_len.max(pool_ids.len()).max(1) as f64;

        let mut pool_entities: Vec<Vec<&'a str>> = Vec::with_capacity(pool_ids.len());
        let mut pool_denoms: Vec<f64> = Vec::with_capacity(pool_ids.len());
        for &(aid, rank) in &pool_ids {
            let mut set: HashSet<&'a str> = HashSet::new();
            if let Some(te) = typed_entities_of(aid) {
                match target_type {
                    Some(ty) => {
                        if let Some(vals) = te.get(ty) {
                            for v in vals {
                                set.insert(v.as_str());
                            }
                        }
                    }
                    None => {
                        for vals in te.values() {
                            for v in vals {
                                set.insert(v.as_str());
                            }
                        }
                    }
                }
            }
            pool_entities.push(set.into_iter().collect());
            pool_denoms.push((1.0 + rank as f64).powf(rank_exp));
        }

        let mut chosen_mask = vec![false; pool_ids.len()];
        let mut covered: HashSet<&'a str> = HashSet::new();
        let mut selected = Vec::with_capacity(select_count);

        for _ in 0..select_count {
            let mut best_idx: Option<usize> = None;
            let mut best_gain = f64::NEG_INFINITY;

            for i in 0..pool_ids.len() {
                if chosen_mask[i] {
                    continue;
                }
                let mut idf_sum = 0.0_f64;
                for &ent in &pool_entities[i] {
                    if !covered.contains(ent) {
                        let doc_freq = df.and_then(|m| m.get(ent)).copied().unwrap_or(0) as f64;
                        let idf = (corpus_n / (1.0 + doc_freq)).ln().max(0.0);
                        idf_sum += idf;
                    }
                }
                let gain = (idf_sum + eps) / pool_denoms[i];

                let is_better = match best_idx {
                    None => true,
                    Some(prev) => {
                        gain > best_gain
                            || (gain == best_gain && pool_ids[i].1 < pool_ids[prev].1)
                            || (gain == best_gain
                                && pool_ids[i].1 == pool_ids[prev].1
                                && pool_ids[i].0 < pool_ids[prev].0)
                    }
                };
                if is_better {
                    best_gain = gain;
                    best_idx = Some(i);
                }
            }

            let Some(winner) = best_idx else {
                break;
            };
            chosen_mask[winner] = true;
            selected.push(pool_ids[winner].0);
            for &ent in &pool_entities[winner] {
                covered.insert(ent);
            }
        }

        selected
    };

    let mut result = Vec::with_capacity(limit);
    let mut seen: HashSet<u64> = HashSet::with_capacity(limit);
    for aid in prefix {
        if seen.insert(aid) {
            result.push(aid);
            if result.len() >= limit {
                return result;
            }
        }
    }

    let partitioned =
        partition_by_boundary(ranked_unit_indices, units, external_threshold, allow_external);
    let expanded = expand_sessions(&partitioned, units, limit.saturating_add(result.len()));

    for aid in expanded {
        if seen.insert(aid) {
            result.push(aid);
            if result.len() >= limit {
                break;
            }
        }
    }

    result
}

// ---------------------------------------------------------------------------
// 5. Spectral-Entropy Adaptive Prefix Sizing
// ---------------------------------------------------------------------------

/// Computes the spectral effective rank `k_eff = exp(-sum_i p_i ln p_i)` from the
/// Boltzmann/softmax distribution `p = softmax(beta * scores)`.
///
/// Returns `0.0` if `scores` contains no finite values, and `1.0` for a single
/// finite score. Sharp needle distributions yield `k_eff` near `1.0`, while flat
/// plateaus of `m` equal scores yield `k_eff = m`.
pub fn effective_rank_k_eff(scores: &[f32], beta: f32) -> f64 {
    let beta_f = if beta.is_finite() && beta >= 0.0 {
        beta as f64
    } else {
        1.0
    };

    let mut max_scaled = f64::NEG_INFINITY;
    let mut finite_count = 0usize;
    for &s in scores {
        if s.is_finite() {
            let scaled = beta_f * (s as f64);
            if scaled > max_scaled {
                max_scaled = scaled;
            }
            finite_count += 1;
        }
    }

    if finite_count == 0 {
        return 0.0;
    }
    if finite_count == 1 {
        return 1.0;
    }

    let mut weights = Vec::with_capacity(finite_count);
    let mut z = 0.0_f64;
    for &s in scores {
        if s.is_finite() {
            let w = (beta_f * (s as f64) - max_scaled).exp();
            weights.push(w);
            z += w;
        }
    }

    if z <= 0.0 || !z.is_finite() {
        return 1.0;
    }

    let mut entropy = 0.0_f64;
    for w in weights {
        let p = w / z;
        if p > 0.0 {
            entropy -= p * p.ln();
        }
    }

    entropy.exp()
}

/// Adaptively scales `prefix_k` within `[k_min, k_max]` using the spectral effective
/// rank [`effective_rank_k_eff`] of the raw retrieval score distribution.
///
/// Sharp needle distributions (`k_eff` small) yield a smaller prefix closer to `k_min`,
/// while broad plateaus (`k_eff` large) expand the prefix up to `k_max`.
pub fn adaptive_prefix_k(scores: &[f32], beta: f32, k_min: usize, k_max: usize) -> usize {
    let low = k_min.min(k_max);
    let high = k_min.max(k_max);
    if high == 0 || scores.is_empty() {
        return 0;
    }

    let k_eff = effective_rank_k_eff(scores, beta);
    if !k_eff.is_finite() || k_eff <= 0.0 {
        return low;
    }

    let rounded = k_eff.round() as usize;
    rounded.clamp(low, high)
}

// ---------------------------------------------------------------------------
// 6. Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_artifact(
        id: u64,
        channel: &str,
        kind: &str,
        timestamp_secs: f64,
        is_external: bool,
        entities: &[(&str, &[&str])],
    ) -> ArtifactMeta {
        let mut typed_entities = HashMap::new();
        for &(ty, vals) in entities {
            typed_entities.insert(
                ty.to_string(),
                vals.iter().map(|&v| v.to_string()).collect(),
            );
        }
        ArtifactMeta {
            id,
            channel: channel.to_string(),
            kind: kind.to_string(),
            timestamp_secs,
            is_external,
            typed_entities,
        }
    }

    #[test]
    fn segmentation_splits_at_24h_gap_and_preserves_chronological_order() {
        // Deliberately unsorted input timestamps in channel #eng, plus a singleton PR.
        let artifacts = vec![
            make_artifact(102, "#eng", "slack", 1_000.0 + 3_600.0, false, &[]),
            make_artifact(101, "#eng", "slack", 1_000.0, false, &[]),
            // Exactly 24h after 102 (<= 86_400.0) stays in the same burst.
            make_artifact(
                103,
                "#eng",
                "slack",
                1_000.0 + 3_600.0 + 86_400.0,
                true,
                &[],
            ),
            // Strictly > 24h after 103 starts a new burst.
            make_artifact(
                105,
                "#eng",
                "slack",
                1_000.0 + 3_600.0 + 2.0 * 86_400.0 + 120.0,
                false,
                &[],
            ),
            make_artifact(
                104,
                "#eng",
                "slack",
                1_000.0 + 3_600.0 + 2.0 * 86_400.0 + 1.0,
                false,
                &[],
            ),
            // Non-burst artifact becomes a singleton.
            make_artifact(200, "repo/kiban", "pr", 500.0, false, &[]),
        ];

        let units = SessionSegmenter::segment(
            &artifacts,
            DEFAULT_SESSION_GAP_SECS,
            DEFAULT_BURST_KINDS,
        );
        assert_eq!(units.len(), 3);

        // First burst: 101, 102, 103 in chronological order, 1/3 external.
        assert!(units[0].is_burst);
        assert_eq!(units[0].channel, "#eng");
        assert_eq!(units[0].artifact_ids, vec![101, 102, 103]);
        assert!((units[0].external_ratio - (1.0 / 3.0)).abs() < 1e-6);

        // Second burst: 104, 105 in chronological order, 0 external.
        assert!(units[1].is_burst);
        assert_eq!(units[1].artifact_ids, vec![104, 105]);
        assert_eq!(units[1].external_ratio, 0.0);

        // Singleton PR.
        assert!(!units[2].is_burst);
        assert_eq!(units[2].kind, "pr");
        assert_eq!(units[2].artifact_ids, vec![200]);
        assert_eq!(units[2].external_ratio, 0.0);
    }

    #[test]
    fn score_sessions_rrf_and_chronological_expansion() {
        let artifacts = vec![
            make_artifact(1, "#ops", "slack", 10.0, false, &[]),
            make_artifact(2, "#ops", "slack", 20.0, false, &[]),
            make_artifact(3, "#ops", "slack", 30.0, false, &[]),
            make_artifact(4, "#ops", "slack", 40.0, false, &[]),
            make_artifact(10, "#random", "slack", 10.0, false, &[]),
            make_artifact(11, "#random", "slack", 20.0, false, &[]),
            make_artifact(20, "docs", "doc", 50.0, false, &[]),
        ];

        let units = SessionSegmenter::segment(&artifacts, DEFAULT_SESSION_GAP_SECS, &["slack"]);
        let art_to_unit = SessionSegmenter::artifact_to_unit_map(&units);

        let ops_unit = art_to_unit[&1];
        let random_unit = art_to_unit[&10];
        let doc_unit = art_to_unit[&20];

        let bm25_ranks = vec![(random_unit, 9.0), (ops_unit, 8.5), (doc_unit, 4.0)];
        // #ops dominates top-3 chunk ranks (ranks 1, 2, 3), #random has rank 10.
        let chunk_rankings = vec![(3, 1), (1, 2), (4, 3), (2, 4), (10, 10), (20, 5)];

        let scored = score_sessions_rrf(&bm25_ranks, &chunk_rankings, &art_to_unit, DEFAULT_RRF_K);
        assert_eq!(scored.len(), 3);
        // ops has bm25_rank=2, top3_rank=1; random has bm25_rank=1, top3_rank=3 -> ops wins!
        assert_eq!(scored[0].unit_idx, ops_unit);
        assert_eq!(scored[0].top3_rank, Some(1));
        assert_eq!(scored[0].bm25_rank, Some(2));

        let ranked_indices: Vec<usize> = scored.iter().map(|s| s.unit_idx).collect();
        let expanded = expand_sessions(&ranked_indices, &units, 5);
        // First 4 are #ops in chronological order [1, 2, 3, 4], followed by first of next session.
        assert_eq!(&expanded[..4], &[1, 2, 3, 4]);
        assert_eq!(expanded.len(), 5);
    }

    #[test]
    fn boundary_partitioning_demotes_external_decoys_unless_allowed() {
        let artifacts = vec![
            make_artifact(1, "#ext-decoy", "slack", 10.0, true, &[]),
            make_artifact(2, "#ext-decoy", "slack", 20.0, true, &[]),
            make_artifact(3, "#internal-a", "slack", 10.0, false, &[]),
            make_artifact(4, "#internal-b", "slack", 10.0, false, &[]),
            make_artifact(5, "#ext-vendor", "slack", 10.0, true, &[]),
        ];

        let units = SessionSegmenter::segment(&artifacts, DEFAULT_SESSION_GAP_SECS, &["slack"]);
        let map = SessionSegmenter::artifact_to_unit_map(&units);
        let u_decoy = map[&1];
        let u_int_a = map[&3];
        let u_int_b = map[&4];
        let u_vendor = map[&5];

        let ranked = vec![u_decoy, u_int_a, u_vendor, u_int_b];

        // When allow_external == false, external sessions are stably demoted behind internal ones.
        let partitioned = partition_by_boundary(&ranked, &units, 0.5, false);
        assert_eq!(partitioned, vec![u_int_a, u_int_b, u_decoy, u_vendor]);

        // When allow_external == true, original order is preserved verbatim.
        let preserved = partition_by_boundary(&ranked, &units, 0.5, true);
        assert_eq!(preserved, ranked);
    }

    #[test]
    fn typed_budgeted_max_coverage_prefers_distinct_target_entities() {
        // Top-3 ranked artifacts all repeat the same "person" ("alice") while varying "tag" noise.
        // Artifacts 4 and 5 cover distinct target "person" entities ("bob", "carol").
        let list = vec![
            make_artifact(1, "c", "doc", 1.0, false, &[("person", &["alice"]), ("tag", &["t1"])]),
            make_artifact(2, "c", "doc", 2.0, false, &[("person", &["alice"]), ("tag", &["t2"])]),
            make_artifact(3, "c", "doc", 3.0, false, &[("person", &["alice"]), ("tag", &["t3"])]),
            make_artifact(4, "c", "doc", 4.0, false, &[("person", &["bob"]), ("tag", &["t1"])]),
            make_artifact(5, "c", "doc", 5.0, false, &[("person", &["carol"]), ("tag", &["t1"])]),
            make_artifact(6, "c", "doc", 6.0, false, &[("person", &["dave"]), ("tag", &["t4"])]),
        ];
        let by_id: HashMap<u64, ArtifactMeta> = list.into_iter().map(|a| (a.id, a)).collect();
        let ranked = vec![1, 2, 3, 4, 5, 6];

        let cfg = TypedCoverageConfig {
            pool_size: 100,
            prefix_k: 3,
            target_entity_type: Some("person".to_string()),
            rank_exponent: 0.5,
            gain_epsilon: 1e-6,
        };

        let prefix = select_typed_coverage_prefix(&ranked, &by_id, &cfg);
        assert_eq!(prefix.len(), 3);

        // Plain rank order [1, 2, 3] covers only 1 person ("alice").
        // Typed coverage ignores noisy "tag" entities and covers 3 distinct people,
        // skipping duplicate-alice candidates 2 and 3.
        let plain_people: HashSet<&str> = ranked[..3]
            .iter()
            .flat_map(|id| by_id[id].typed_entities["person"].iter().map(String::as_str))
            .collect();
        let covered_people: HashSet<&str> = prefix
            .iter()
            .flat_map(|id| by_id[id].typed_entities["person"].iter().map(String::as_str))
            .collect();
        assert_eq!(plain_people.len(), 1);
        assert_eq!(covered_people.len(), 3);
        assert!(!prefix.contains(&2));
        assert!(!prefix.contains(&3));
        assert!(prefix.contains(&4));
        assert!(prefix.contains(&5));

        // Untyped fallback (`None`) unions all entity types and still returns 3 unique IDs.
        let untyped_cfg = TypedCoverageConfig {
            target_entity_type: None,
            ..cfg
        };
        let untyped_prefix = select_typed_coverage_prefix(&ranked, &by_id, &untyped_cfg);
        assert_eq!(untyped_prefix.len(), 3);
    }

    #[test]
    fn compose_hybrid_result_deduplicates_prefix_and_boundary_expansion() {
        let list = vec![
            // External decoy burst ranked first.
            make_artifact(90, "#ext", "slack", 10.0, true, &[("repo", &["decoy"])]),
            make_artifact(91, "#ext", "slack", 20.0, true, &[("repo", &["decoy"])]),
            // Internal burst with 3 chronological messages.
            make_artifact(10, "#core", "slack", 100.0, false, &[("repo", &["alpha"])]),
            make_artifact(11, "#core", "slack", 110.0, false, &[("repo", &["alpha"])]),
            make_artifact(12, "#core", "slack", 120.0, false, &[("repo", &["beta"])]),
            // Internal singleton doc covering a new repo.
            make_artifact(20, "docs", "doc", 200.0, false, &[("repo", &["gamma"])]),
        ];

        let units = SessionSegmenter::segment(&list, DEFAULT_SESSION_GAP_SECS, &["slack"]);
        let map = SessionSegmenter::artifact_to_unit_map(&units);
        let by_id: HashMap<u64, ArtifactMeta> = list.into_iter().map(|a| (a.id, a)).collect();

        let ranked_candidates = vec![10, 11, 12, 20, 90, 91];
        let ranked_units = vec![map[&90], map[&10], map[&20]];

        let cfg = TypedCoverageConfig {
            pool_size: 100,
            prefix_k: 2,
            target_entity_type: Some("repo".to_string()),
            ..TypedCoverageConfig::default()
        };

        let result = compose_hybrid_result(
            &ranked_candidates,
            &by_id,
            &ranked_units,
            &units,
            0.5,
            false,
            &cfg,
            5,
        );

        assert_eq!(result.len(), 5);
        // All IDs are unique.
        let unique: HashSet<u64> = result.iter().copied().collect();
        assert_eq!(unique.len(), result.len());

        // First 2 are the budgeted max-coverage prefix (10 covers alpha, 12 covers beta).
        assert_eq!(result[0], 10);
        assert_eq!(result[1], 12);

        // Next come remaining internal session items (11 from #core, 20 from docs) before external 90.
        assert_eq!(result[2], 11);
        assert_eq!(result[3], 20);
        assert_eq!(result[4], 90);
    }

    #[test]
    fn spectral_entropy_distinguishes_needle_from_plateau() {
        // Sharp needle: one dominant score, 19 low scores.
        let mut needle = vec![0.0_f32; 20];
        needle[0] = 10.0;
        let k_needle = effective_rank_k_eff(&needle, 1.0);
        assert!(
            k_needle < 2.0,
            "expected sharp needle k_eff < 2.0, got {k_needle}"
        );

        // Flat plateau: 20 equal scores -> k_eff == 20.0.
        let plateau = vec![5.0_f32; 20];
        let k_plateau = effective_rank_k_eff(&plateau, 1.0);
        assert!(
            k_plateau > 10.0,
            "expected flat plateau k_eff > 10.0, got {k_plateau}"
        );
        assert!((k_plateau - 20.0).abs() < 1e-6);

        // Adaptive prefix sizing scales monotonically between [k_min, k_max].
        let p_needle = adaptive_prefix_k(&needle, 1.0, 2, 10);
        let p_plateau = adaptive_prefix_k(&plateau, 1.0, 2, 10);
        assert_eq!(p_needle, 2);
        assert_eq!(p_plateau, 10);
        assert!(p_needle < p_plateau);
    }
}
