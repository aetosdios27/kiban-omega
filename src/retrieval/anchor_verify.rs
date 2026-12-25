//! Typed Anchor-Then-Verify Abstention (Zero-LLM In-Workspace Unanswerable Detection).
//!
//! Standard cosine-threshold abstention catches cross-workspace out-of-distribution
//! queries (`OOD-A`), where no indexed document is semantically close to the query.
//! However, in-workspace unanswerable queries (`OOD-B`) share vocabulary and entities
//! with real workspace sessions while asserting a false predicate or role constraint
//! (for example, asking what a QA Specialist said on a review thread that only an
//! Engineering Lead reviewed, or asking about a feature that was never reverted).
//!
//! This module implements a zero-LLM, deterministic two-stage cascade:
//! 1. **Stage 1 (`OOD-A`)**: Reject queries whose `max_cosine < cosine_threshold`.
//! 2. **Stage 2 (`OOD-B`)**: Extract typed constraints (predicates and role constraints)
//!    from the query using a pluggable [`ConstraintSchema`], retrieve the top-`k`
//!    IDF-weighted anchor sessions using the remaining content terms, and verify that
//!    the constraints hold conjunctively within the retrieved anchor sessions.

use std::collections::{HashMap, HashSet};

/// Default number of top IDF-ranked anchor sessions inspected during verification.
pub const DEFAULT_TOP_K_ANCHORS: usize = 3;

/// A pluggable predicate rule that binds query trigger phrases to conjunctive
/// verification groups inside an anchor session.
///
/// A rule is triggered for a query if *any* non-empty phrase in `query_triggers`
/// appears as a case-insensitive substring of the query. Once triggered, the rule
/// is satisfied by a session iff *every* group in `required_session_groups` has at
/// least one non-empty phrase present in the session's lowercased text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredicateRule {
    pub name: String,
    pub query_triggers: Vec<String>,
    pub required_session_groups: Vec<Vec<String>>,
}

impl PredicateRule {
    /// Creates a new [`PredicateRule`].
    pub fn new(
        name: impl Into<String>,
        query_triggers: Vec<String>,
        required_session_groups: Vec<Vec<String>>,
    ) -> Self {
        Self {
            name: name.into(),
            query_triggers,
            required_session_groups,
        }
    }

    /// Returns `true` if any non-empty trigger phrase matches `query_lower`.
    pub fn matches_query(&self, query_lower: &str) -> bool {
        self.query_triggers.iter().any(|trigger| {
            let t = trigger.to_lowercase();
            !t.is_empty() && query_lower.contains(&t)
        })
    }

    /// Returns `true` iff every required group has at least one matching phrase in
    /// `session_text_lower` (conjunctive multi-condition verification).
    pub fn satisfied_by_text(&self, session_text_lower: &str) -> bool {
        self.required_session_groups.iter().all(|group| {
            group.iter().any(|phrase| {
                let p = phrase.to_lowercase();
                !p.is_empty() && session_text_lower.contains(&p)
            })
        })
    }
}

/// Workspace-specific constraint schema for typed anchor-then-verify abstention.
#[derive(Debug, Clone, Default)]
pub struct ConstraintSchema {
    /// Domain predicates to detect in queries and verify in anchor sessions.
    pub predicates: Vec<PredicateRule>,
    /// Directory mapping `user_id` -> canonical role name (e.g., `"Engineering Lead"`).
    pub role_directory: HashMap<String, String>,
    /// Session kinds excluded from role-based speaker verification
    /// (e.g., `["meeting_transcript"]` so attendee lists do not cause false positives).
    pub excluded_role_kinds: Vec<String>,
    /// Stopwords excluded when extracting IDF anchor content terms from queries.
    pub stopwords: HashSet<String>,
}

impl ConstraintSchema {
    /// Returns a standard English stopword set suitable for anchor term extraction.
    pub fn default_stopwords() -> HashSet<String> {
        const WORDS: &[&str] = &[
            "a", "about", "after", "all", "an", "and", "any", "are", "as", "at", "be", "been",
            "before", "between", "both", "but", "by", "can", "could", "did", "do", "does", "for",
            "from", "had", "has", "have", "he", "her", "here", "him", "his", "how", "if", "in",
            "into", "is", "it", "its", "may", "me", "more", "most", "my", "no", "not", "of", "on",
            "or", "our", "out", "over", "she", "should", "so", "some", "such", "than", "that",
            "the", "their", "them", "then", "there", "these", "they", "this", "those", "to",
            "under", "up", "us", "was", "we", "were", "what", "when", "where", "which", "who",
            "whom", "why", "will", "with", "would", "you", "your",
        ];
        WORDS.iter().map(|&w| w.to_string()).collect()
    }

    /// Creates a schema initialized with [`ConstraintSchema::default_stopwords`].
    pub fn with_default_stopwords() -> Self {
        Self {
            stopwords: Self::default_stopwords(),
            ..Self::default()
        }
    }
}

/// A single workspace session (thread, document, transcript, etc.) indexed for
/// anchor retrieval and constraint verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorSession {
    pub id: String,
    pub kind: String,
    pub text: String,
    pub speakers: Vec<String>,
    pub doc_author: Option<String>,
}

/// Result of verifying a query's extracted constraints against IDF-ranked anchor sessions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationOutcome {
    /// `true` if all extracted constraints are satisfied (or if no constraints were triggered).
    pub supported: bool,
    /// `true` if at least one predicate or role constraint was extracted from the query.
    pub has_constraints: bool,
    /// Names of all [`PredicateRule`]s triggered by the query.
    pub matched_predicates: Vec<String>,
    /// Canonical role name detected in the query, if any.
    pub matched_role: Option<String>,
    /// IDs of the anchor sessions selected for verification, ordered by IDF overlap.
    pub anchor_session_ids: Vec<String>,
}

/// Reason why the two-stage abstention cascade declined to answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// Stage 1 (`OOD-A`): maximum semantic similarity fell below threshold.
    LowSemanticSimilarity,
    /// Stage 2 (`OOD-B`): query asserted workspace constraints unsupported by anchor sessions.
    UnsatisfiedConstraint,
}

/// Final decision emitted by [`cascade_abstain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbstentionDecision {
    Answer,
    Abstain(Reason),
}

impl AbstentionDecision {
    /// Returns `true` if the decision is to abstain.
    pub fn should_abstain(&self) -> bool {
        matches!(self, Self::Abstain(_))
    }

    /// Returns the abstention reason, or `None` when the decision is [`Self::Answer`].
    pub fn reason(&self) -> Option<Reason> {
        match self {
            Self::Answer => None,
            Self::Abstain(reason) => Some(*reason),
        }
    }
}

/// Two-stage abstention cascade combining cross-workspace similarity (`OOD-A`)
/// with in-workspace typed constraint verification (`OOD-B`).
///
/// - **Stage 1 (`OOD-A`)**: If `!max_cosine.is_finite()` or `max_cosine < cosine_threshold`,
///   returns `AbstentionDecision::Abstain(Reason::LowSemanticSimilarity)`.
/// - **Stage 2 (`OOD-B`)**: If `outcome.has_constraints && !outcome.supported`,
///   returns `AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint)`.
/// - Otherwise returns `AbstentionDecision::Answer`.
pub fn cascade_abstain(
    max_cosine: f32,
    cosine_threshold: f32,
    outcome: &VerificationOutcome,
) -> AbstentionDecision {
    if !max_cosine.is_finite() || max_cosine < cosine_threshold {
        return AbstentionDecision::Abstain(Reason::LowSemanticSimilarity);
    }
    if outcome.has_constraints && !outcome.supported {
        return AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint);
    }
    AbstentionDecision::Answer
}

/// Pre-indexed representation of an [`AnchorSession`].
#[derive(Debug, Clone)]
struct IndexedSession {
    session: AnchorSession,
    text_lower: String,
    kind_lower: String,
}

/// Pre-lowercased [`PredicateRule`] for zero-allocation query and session matching.
#[derive(Debug, Clone)]
struct CompiledPredicate {
    name: String,
    query_triggers_lower: Vec<(String, Vec<String>)>,
    required_session_groups_lower: Vec<Vec<String>>,
}

impl CompiledPredicate {
    fn from_rule(rule: &PredicateRule) -> Self {
        let query_triggers_lower = rule
            .query_triggers
            .iter()
            .map(|t| {
                let lower = t.to_lowercase();
                let toks = if lower.is_empty() {
                    Vec::new()
                } else {
                    tokenize(&lower)
                };
                (lower, toks)
            })
            .filter(|(lower, _)| !lower.is_empty())
            .collect();
        let required_session_groups_lower = rule
            .required_session_groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|p| p.to_lowercase())
                    .filter(|p| !p.is_empty())
                    .collect()
            })
            .collect();
        Self {
            name: rule.name.clone(),
            query_triggers_lower,
            required_session_groups_lower,
        }
    }

    fn matches_query(&self, query_lower: &str) -> bool {
        self.query_triggers_lower
            .iter()
            .any(|(t, _)| query_lower.contains(t.as_str()))
    }

    fn satisfied_by_text(&self, session_text_lower: &str) -> bool {
        self.required_session_groups_lower.iter().all(|group| {
            group
                .iter()
                .any(|p| session_text_lower.contains(p.as_str()))
        })
    }
}

/// IDF-indexed workspace verifier for typed anchor-then-verify abstention.
#[derive(Debug, Clone)]
pub struct AnchorVerifier {
    predicates: Vec<CompiledPredicate>,
    sessions: Vec<IndexedSession>,
    /// Inverted index mapping lowercased term -> sorted distinct session indices containing it.
    postings: HashMap<String, Vec<usize>>,
    stopwords_lower: HashSet<String>,
    excluded_role_kinds_lower: HashSet<String>,
    /// Lowercased `user_id` -> lowercased role name for case-insensitive lookup.
    role_directory_lower: HashMap<String, String>,
    /// Distinct `(role_lower, canonical_role, role_tokens)` tuples sorted by descending length then lexicographically.
    distinct_roles: Vec<(String, String, Vec<String>)>,
}

impl AnchorVerifier {
    /// Builds an [`AnchorVerifier`] over the provided `schema` and workspace `sessions`.
    pub fn new(schema: ConstraintSchema, sessions: Vec<AnchorSession>) -> Self {
        let mut postings: HashMap<String, Vec<usize>> = HashMap::new();
        let mut indexed = Vec::with_capacity(sessions.len());

        for (idx, session) in sessions.into_iter().enumerate() {
            let text_lower = session.text.to_lowercase();
            let kind_lower = session.kind.to_lowercase();
            let terms: HashSet<String> = tokenize(&text_lower).into_iter().collect();
            for term in terms {
                postings.entry(term).or_default().push(idx);
            }
            indexed.push(IndexedSession {
                session,
                text_lower,
                kind_lower,
            });
        }

        let predicates: Vec<CompiledPredicate> = schema
            .predicates
            .iter()
            .map(CompiledPredicate::from_rule)
            .collect();

        let stopwords_lower: HashSet<String> = schema
            .stopwords
            .iter()
            .map(|w| w.to_lowercase())
            .collect();

        let excluded_role_kinds_lower: HashSet<String> = schema
            .excluded_role_kinds
            .iter()
            .map(|k| k.to_lowercase())
            .collect();

        let role_directory_lower: HashMap<String, String> = schema
            .role_directory
            .iter()
            .map(|(user, role)| (user.to_lowercase(), role.to_lowercase()))
            .collect();

        let mut canonical_by_lower: HashMap<String, String> = HashMap::new();
        for role in schema.role_directory.values() {
            let lower = role.to_lowercase();
            if !lower.is_empty() {
                canonical_by_lower
                    .entry(lower)
                    .or_insert_with(|| role.clone());
            }
        }
        let mut distinct_roles: Vec<(String, String, Vec<String>)> = canonical_by_lower
            .into_iter()
            .map(|(lower, canon)| {
                let toks = tokenize(&lower);
                (lower, canon, toks)
            })
            .collect();
        distinct_roles.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        Self {
            predicates,
            sessions: indexed,
            postings,
            stopwords_lower,
            excluded_role_kinds_lower,
            role_directory_lower,
            distinct_roles,
        }
    }

    /// Returns the number of indexed workspace sessions.
    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Incrementally adds a new [`AnchorSession`] to the verifier and returns its index.
    pub(crate) fn push_session(&mut self, session: AnchorSession) -> usize {
        let idx = self.sessions.len();
        let text_lower = session.text.to_lowercase();
        let kind_lower = session.kind.to_lowercase();
        let terms: HashSet<String> = tokenize(&text_lower).into_iter().collect();
        for term in terms {
            self.postings.entry(term).or_default().push(idx);
        }
        self.sessions.push(IndexedSession {
            session,
            text_lower,
            kind_lower,
        });
        idx
    }

    /// Incrementally appends a new memory's text and speakers to an existing session.
    pub(crate) fn append_to_session(&mut self, idx: usize, text: &str, speakers: &[String]) {
        let entry = &mut self.sessions[idx];
        if !text.is_empty() {
            let lower = text.to_lowercase();
            if !entry.session.text.is_empty() {
                entry.session.text.push('\n');
                entry.text_lower.push('\n');
            }
            entry.session.text.push_str(text);
            entry.text_lower.push_str(&lower);
            let terms: HashSet<String> = tokenize(&lower).into_iter().collect();
            for term in terms {
                let p = self.postings.entry(term).or_default();
                if let Err(pos) = p.binary_search(&idx) {
                    p.insert(pos, idx);
                }
            }
        }
        entry.session.speakers.extend(speakers.iter().cloned());
    }

    /// Computes the smooth IDF weight for a term: `ln((N + 1) / (df + 1)) + 1.0`.
    /// Always returns a finite, strictly positive value.
    pub fn idf(&self, term: &str) -> f64 {
        let n = self.sessions.len() as f64;
        let df = self.postings.get(term).map_or(0, Vec::len) as f64;
        ((n + 1.0) / (df + 1.0)).ln() + 1.0
    }

    /// Verifies `query` using [`DEFAULT_TOP_K_ANCHORS`].
    pub fn verify_default(&self, query: &str) -> VerificationOutcome {
        self.verify(query, DEFAULT_TOP_K_ANCHORS)
    }

    /// Extracts predicate and role constraints from `query`, retrieves up to
    /// `top_k_anchors` (defaulting to [`DEFAULT_TOP_K_ANCHORS`] if `0`) anchor sessions
    /// ranked by IDF overlap with remaining content terms, and verifies all constraints.
    pub fn verify(&self, query: &str, top_k_anchors: usize) -> VerificationOutcome {
        let query_lower = query.to_lowercase();
        let k = if top_k_anchors == 0 {
            DEFAULT_TOP_K_ANCHORS
        } else {
            top_k_anchors
        };

        // 1. Extract triggered predicates and collect their trigger tokens so they do not
        //    pollute IDF anchor term retrieval.
        let mut matched_rules: Vec<&CompiledPredicate> = Vec::new();
        let mut matched_predicates: Vec<String> = Vec::new();
        let mut constraint_tokens: HashSet<&str> = HashSet::new();

        for rule in &self.predicates {
            if rule.matches_query(&query_lower) {
                matched_rules.push(rule);
                matched_predicates.push(rule.name.clone());
                for (trigger, toks) in &rule.query_triggers_lower {
                    if query_lower.contains(trigger.as_str()) {
                        for tok in toks {
                            constraint_tokens.insert(tok.as_str());
                        }
                    }
                }
            }
        }

        // 2. Extract optional queried role (longest match first for specificity).
        let matched_role_entry = self
            .distinct_roles
            .iter()
            .find(|(role_lower, _, _)| query_lower.contains(role_lower.as_str()));

        let matched_role: Option<String> = matched_role_entry.map(|(_, canon, toks)| {
            for tok in toks {
                constraint_tokens.insert(tok.as_str());
            }
            canon.clone()
        });

        let has_constraints = !matched_predicates.is_empty() || matched_role.is_some();

        // 3. Extract remaining anchor content terms (deduplicated, excluding stopwords & constraint tokens).
        let mut seen_terms: HashSet<String> = HashSet::new();
        let mut anchor_terms: Vec<String> = Vec::new();
        for tok in tokenize(&query_lower) {
            if !self.stopwords_lower.contains(&tok)
                && !constraint_tokens.contains(tok.as_str())
                && seen_terms.insert(tok.clone())
            {
                anchor_terms.push(tok);
            }
        }

        // 4. Select anchor sessions by IDF overlap (or all sessions if no anchor terms remain).
        //    Accumulate over `anchor_terms` in exact query order so floating-point sums match
        //    per-session scans identically.
        let anchor_indices: Vec<usize> = if self.sessions.is_empty() {
            Vec::new()
        } else if anchor_terms.is_empty() {
            (0..self.sessions.len()).collect()
        } else {
            let n = self.sessions.len() as f64;
            let mut acc: HashMap<usize, f64> = HashMap::new();
            for term in &anchor_terms {
                if let Some(posting) = self.postings.get(term.as_str()) {
                    let w = ((n + 1.0) / (posting.len() as f64 + 1.0)).ln() + 1.0;
                    for &idx in posting {
                        *acc.entry(idx).or_insert(0.0) += w;
                    }
                }
            }
            let mut scored: Vec<(usize, f64)> = acc
                .into_iter()
                .filter(|&(_, score)| score > 0.0 && score.is_finite())
                .collect();
            let cmp = |a: &(usize, f64), b: &(usize, f64)| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            };
            if scored.len() > k {
                scored.select_nth_unstable_by(k - 1, cmp);
                scored.truncate(k);
            }
            scored.sort_by(cmp);
            scored.into_iter().map(|(idx, _)| idx).collect()
        };

        let anchor_session_ids: Vec<String> = anchor_indices
            .iter()
            .map(|&idx| self.sessions[idx].session.id.clone())
            .collect();

        // 5. Verify constraints against the selected anchor sessions.
        let supported = if !has_constraints {
            true
        } else {
            let predicates_ok = if matched_rules.is_empty() {
                true
            } else {
                anchor_indices.iter().any(|&idx| {
                    let text_lower = &self.sessions[idx].text_lower;
                    matched_rules
                        .iter()
                        .all(|rule| rule.satisfied_by_text(text_lower))
                })
            };

            let role_ok = match matched_role_entry {
                None => true,
                Some((role_lower, _, _)) => anchor_indices
                    .iter()
                    .any(|&idx| self.session_supports_role(&self.sessions[idx], role_lower)),
            };

            predicates_ok && role_ok
        };

        VerificationOutcome {
            supported,
            has_constraints,
            matched_predicates,
            matched_role,
            anchor_session_ids,
        }
    }

    /// Returns `true` iff `indexed` is not an excluded session kind and contains a
    /// speaker whose role matches `role_lower`, excluding the thread opener (`speakers[0]`)
    /// and the document author (`doc_author`).
    fn session_supports_role(&self, indexed: &IndexedSession, role_lower: &str) -> bool {
        if self
            .excluded_role_kinds_lower
            .contains(&indexed.kind_lower)
        {
            return false;
        }

        let opener_lower: Option<String> = indexed
            .session
            .speakers
            .first()
            .map(|s| s.to_lowercase());

        let author_lower: Option<String> = indexed
            .session
            .doc_author
            .as_ref()
            .map(|a| a.to_lowercase());

        indexed.session.speakers.iter().skip(1).any(|speaker| {
            let speaker_lower = speaker.to_lowercase();
            if opener_lower.as_deref() == Some(speaker_lower.as_str()) {
                return false;
            }
            if author_lower.as_deref() == Some(speaker_lower.as_str()) {
                return false;
            }
            self.role_directory_lower
                .get(&speaker_lower)
                .is_some_and(|role| role == role_lower)
        })
    }
}

/// Splits text into lowercase alphanumeric tokens of length >= 2.
fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| tok.chars().count() >= 2)
        .map(|tok| tok.to_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn role_schema() -> ConstraintSchema {
        let mut schema = ConstraintSchema::with_default_stopwords();
        schema
            .role_directory
            .insert("alice".to_string(), "Staff Engineer".to_string());
        schema
            .role_directory
            .insert("bob".to_string(), "Engineering Lead".to_string());
        schema
            .role_directory
            .insert("carol".to_string(), "QA Specialist".to_string());
        schema
            .excluded_role_kinds
            .push("meeting_transcript".to_string());
        schema
    }

    #[test]
    fn role_swap_rejects_unseen_role_and_ignores_meeting_transcript() {
        let schema = role_schema();
        let sessions = vec![
            AnchorSession {
                id: "review-101".to_string(),
                kind: "code_review".to_string(),
                text: "RFC review for storage engine compaction scheduler and WAL durability."
                    .to_string(),
                speakers: vec!["alice".to_string(), "bob".to_string()],
                doc_author: Some("alice".to_string()),
            },
            AnchorSession {
                id: "meeting-202".to_string(),
                kind: "meeting_transcript".to_string(),
                text: "Weekly sync attendees: alice, bob, carol. Discussed storage engine compaction scheduler."
                    .to_string(),
                speakers: vec![
                    "alice".to_string(),
                    "bob".to_string(),
                    "carol".to_string(),
                ],
                doc_author: None,
            },
        ];

        let verifier = AnchorVerifier::new(schema, sessions);

        // Engineering Lead (bob) actually spoke on the review thread -> supported.
        let eng_lead = verifier.verify(
            "What feedback did the Engineering Lead give on the storage engine compaction scheduler?",
            3,
        );
        assert!(eng_lead.has_constraints);
        assert_eq!(eng_lead.matched_role.as_deref(), Some("Engineering Lead"));
        assert!(eng_lead.supported);
        assert!(eng_lead.anchor_session_ids.contains(&"review-101".to_string()));

        // QA Specialist (carol) only appeared in the excluded meeting_transcript -> NOT supported.
        let qa_spec = verifier.verify(
            "What feedback did the QA Specialist give on the storage engine compaction scheduler?",
            3,
        );
        assert!(qa_spec.has_constraints);
        assert_eq!(qa_spec.matched_role.as_deref(), Some("QA Specialist"));
        assert!(!qa_spec.supported);

        // Thread opener / doc_author (alice, Staff Engineer) must not satisfy reviewer role constraint.
        let opener_role = verifier.verify(
            "What did the Staff Engineer say in the storage engine compaction scheduler review?",
            3,
        );
        assert!(opener_role.has_constraints);
        assert_eq!(opener_role.matched_role.as_deref(), Some("Staff Engineer"));
        assert!(!opener_role.supported);
    }

    #[test]
    fn conjunctive_two_condition_requires_same_session() {
        let mut schema = ConstraintSchema::with_default_stopwords();
        schema.predicates.push(PredicateRule::new(
            "webrtc_reverted",
            vec!["webrtc".to_string(), "reverted".to_string()],
            vec![
                vec!["webrtc".to_string()],
                vec!["reverted".to_string(), "rolled back".to_string()],
            ],
        ));

        // Split across two sessions: "WebRTC" in session 1, "reverted" in session 2.
        let split_sessions = vec![
            AnchorSession {
                id: "sess-1".to_string(),
                kind: "design_doc".to_string(),
                text: "Proposed WebRTC signaling transport for low-latency media.".to_string(),
                speakers: vec!["alice".to_string()],
                doc_author: Some("alice".to_string()),
            },
            AnchorSession {
                id: "sess-2".to_string(),
                kind: "incident".to_string(),
                text: "Billing webhook migration was reverted after timeout spike.".to_string(),
                speakers: vec!["bob".to_string()],
                doc_author: Some("bob".to_string()),
            },
        ];

        let split_verifier = AnchorVerifier::new(schema.clone(), split_sessions);
        let split_outcome = split_verifier.verify("Was the WebRTC transport reverted?", 3);
        assert!(split_outcome.has_constraints);
        assert_eq!(split_outcome.matched_predicates, vec!["webrtc_reverted"]);
        assert!(!split_outcome.supported);

        // Both conditions present in session 1 -> supported.
        let joint_sessions = vec![
            AnchorSession {
                id: "sess-1".to_string(),
                kind: "incident".to_string(),
                text: "WebRTC signaling transport patch was reverted due to ICE negotiation regression."
                    .to_string(),
                speakers: vec!["alice".to_string()],
                doc_author: Some("alice".to_string()),
            },
            AnchorSession {
                id: "sess-2".to_string(),
                kind: "design_doc".to_string(),
                text: "Billing webhook migration notes.".to_string(),
                speakers: vec!["bob".to_string()],
                doc_author: Some("bob".to_string()),
            },
        ];

        let joint_verifier = AnchorVerifier::new(schema, joint_sessions);
        let joint_outcome = joint_verifier.verify("Was the WebRTC transport reverted?", 3);
        assert!(joint_outcome.has_constraints);
        assert!(joint_outcome.supported);
        assert_eq!(joint_outcome.anchor_session_ids, vec!["sess-1".to_string()]);
    }

    #[test]
    fn multiple_triggered_predicates_must_hold_in_same_anchor_session() {
        let mut schema = ConstraintSchema::with_default_stopwords();
        schema.predicates.push(PredicateRule::new(
            "mentions_webrtc",
            vec!["webrtc".to_string()],
            vec![vec!["webrtc".to_string()]],
        ));
        schema.predicates.push(PredicateRule::new(
            "mentions_revert",
            vec!["reverted".to_string()],
            vec![vec!["reverted".to_string(), "rollback".to_string()]],
        ));

        let split_sessions = vec![
            AnchorSession {
                id: "s1".to_string(),
                kind: "thread".to_string(),
                text: "WebRTC media pipeline benchmark results.".to_string(),
                speakers: vec![],
                doc_author: None,
            },
            AnchorSession {
                id: "s2".to_string(),
                kind: "thread".to_string(),
                text: "Cache eviction policy was reverted yesterday.".to_string(),
                speakers: vec![],
                doc_author: None,
            },
        ];

        let verifier = AnchorVerifier::new(schema, split_sessions);
        let outcome = verifier.verify("Was WebRTC reverted?", 3);
        assert!(outcome.has_constraints);
        assert_eq!(
            outcome.matched_predicates,
            vec!["mentions_webrtc", "mentions_revert"]
        );
        assert!(!outcome.supported);
    }

    #[test]
    fn two_stage_cascade_preserves_ood_a_and_catches_ood_b() {
        let supported_outcome = VerificationOutcome {
            supported: true,
            has_constraints: true,
            matched_predicates: vec!["reverted".to_string()],
            matched_role: None,
            anchor_session_ids: vec!["sess-1".to_string()],
        };
        let unsupported_outcome = VerificationOutcome {
            supported: false,
            has_constraints: true,
            matched_predicates: vec![],
            matched_role: Some("QA Specialist".to_string()),
            anchor_session_ids: vec!["review-101".to_string()],
        };
        let unconstrained_outcome = VerificationOutcome {
            supported: true,
            has_constraints: false,
            matched_predicates: vec![],
            matched_role: None,
            anchor_session_ids: vec!["sess-1".to_string()],
        };

        // Stage 1 (OOD-A): low cosine similarity abstains even when verification is supported.
        let ood_a = cascade_abstain(0.42, 0.55, &supported_outcome);
        assert_eq!(
            ood_a,
            AbstentionDecision::Abstain(Reason::LowSemanticSimilarity)
        );
        assert!(ood_a.should_abstain());
        assert_eq!(ood_a.reason(), Some(Reason::LowSemanticSimilarity));

        // NaN cosine is treated as OOD-A.
        assert_eq!(
            cascade_abstain(f32::NAN, 0.55, &unconstrained_outcome),
            AbstentionDecision::Abstain(Reason::LowSemanticSimilarity)
        );

        // Stage 2 (OOD-B): high cosine similarity but unsatisfied workspace constraint.
        let ood_b = cascade_abstain(0.88, 0.55, &unsupported_outcome);
        assert_eq!(
            ood_b,
            AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint)
        );
        assert!(ood_b.should_abstain());
        assert_eq!(ood_b.reason(), Some(Reason::UnsatisfiedConstraint));

        // Both stages pass -> Answer.
        let answer_constrained = cascade_abstain(0.88, 0.55, &supported_outcome);
        assert_eq!(answer_constrained, AbstentionDecision::Answer);
        assert!(!answer_constrained.should_abstain());
        assert_eq!(answer_constrained.reason(), None);

        let answer_unconstrained = cascade_abstain(0.70, 0.55, &unconstrained_outcome);
        assert_eq!(answer_unconstrained, AbstentionDecision::Answer);
    }

    #[test]
    fn empty_workspace_and_no_constraint_edge_cases() {
        let schema = role_schema();
        let empty_verifier = AnchorVerifier::new(schema.clone(), Vec::new());

        assert_eq!(empty_verifier.session_count(), 0);
        assert!(empty_verifier.idf("anything").is_finite());
        assert!(empty_verifier.idf("anything") > 0.0);

        // Unconstrained query against empty workspace -> supported, no panic.
        let unconstrained = empty_verifier.verify("How does the compaction scheduler work?", 3);
        assert!(!unconstrained.has_constraints);
        assert!(unconstrained.supported);
        assert!(unconstrained.anchor_session_ids.is_empty());

        // Constrained query against empty workspace -> unsupported, no panic.
        let constrained = empty_verifier.verify("What did the QA Specialist review?", 0);
        assert!(constrained.has_constraints);
        assert!(!constrained.supported);
        assert!(constrained.anchor_session_ids.is_empty());

        // Empty query string against non-empty workspace -> no constraints, all sessions inspected.
        let non_empty = AnchorVerifier::new(
            schema,
            vec![AnchorSession {
                id: "s1".to_string(),
                kind: "doc".to_string(),
                text: "Storage engine architecture overview.".to_string(),
                speakers: vec!["alice".to_string()],
                doc_author: Some("alice".to_string()),
            }],
        );
        let empty_query = non_empty.verify_default("");
        assert!(!empty_query.has_constraints);
        assert!(empty_query.supported);
        assert_eq!(empty_query.anchor_session_ids, vec!["s1".to_string()]);
    }

    #[test]
    fn idf_prefers_rare_anchor_terms() {
        let schema = ConstraintSchema::with_default_stopwords();
        let sessions = vec![
            AnchorSession {
                id: "s1".to_string(),
                kind: "doc".to_string(),
                text: "database latency tuning guide".to_string(),
                speakers: vec![],
                doc_author: None,
            },
            AnchorSession {
                id: "s2".to_string(),
                kind: "doc".to_string(),
                text: "database replication protocol".to_string(),
                speakers: vec![],
                doc_author: None,
            },
            AnchorSession {
                id: "s3".to_string(),
                kind: "doc".to_string(),
                text: "database compaction bloomfilter".to_string(),
                speakers: vec![],
                doc_author: None,
            },
        ];

        let verifier = AnchorVerifier::new(schema, sessions);
        assert!(verifier.idf("bloomfilter") > verifier.idf("database"));

        let outcome = verifier.verify("database bloomfilter", 1);
        assert_eq!(outcome.anchor_session_ids, vec!["s3".to_string()]);
    }
}
