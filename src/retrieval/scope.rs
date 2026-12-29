//! Which projects a search is about, when one agent keeps memories of several.
//!
//! Two signs count, and neither of them hides anything, they only shift scores a little:
//!
//! * A question names things. If one of them only occurs in the memories of some projects, it is
//!   about those. What occurs everywhere says nothing, so a question about everything stays as it is.
//! * The words of a question match some projects better than others.
//!
//! Memories of several projects also have many near copies of each other, which would fill the
//! results. [`Crowd`] knows which ones have such neighbours.

use std::collections::HashMap;

/// How much of the most that can be known about the project an entity has to tell.
const TELLING: f32 = 0.8;
/// A telling entity points to the projects it is at least so often in, compared with the first one.
const ALSO: f32 = 0.3;
/// How far a project falls behind if the question names something of others and nothing of it.
const NOT_NAMED: f32 = 0.2;
/// The same for every point by which its best BM25 score is lower than the best of all.
const WORSE_WORDS: f32 = 0.03;

const UNSCOPED: u32 = u32::MAX;

#[derive(Default)]
pub(crate) struct Scopes {
    ids: HashMap<String, u32>,
    /// Canonical lowercase scope name per scope id (parallel to `live`).
    names: Vec<String>,
    /// Memories in each scope that are not deleted.
    live: Vec<u32>,
    /// The scope of each slot. Shorter than the slots while the last ones have none.
    of_slot: Vec<u32>,
}

/// What to multiply the score of a memory with, by its scope.
pub(crate) struct Focus<'a> {
    scopes: &'a Scopes,
    factors: Vec<f32>,
}

impl Focus<'_> {
    /// 1 for a memory without a scope.
    #[inline]
    pub(crate) fn factor(&self, slot: usize) -> f32 {
        self.factors.get(self.scopes.of(slot) as usize).copied().unwrap_or(1.0)
    }
}

impl Scopes {
    #[inline]
    fn of(&self, slot: usize) -> u32 {
        self.of_slot.get(slot).copied().unwrap_or(UNSCOPED)
    }

    /// Returns the normalized scope name for `slot`, or `""` if unscoped.
    #[inline]
    pub(crate) fn name_of(&self, slot: usize) -> &str {
        let id = self.of(slot);
        if id == UNSCOPED {
            ""
        } else {
            self.names.get(id as usize).map_or("", String::as_str)
        }
    }

    #[cfg(test)]
    pub(crate) fn of_slots(&self) -> &[u32] {
        &self.of_slot
    }

    /// Whether any memory has ever been in a scope.
    #[inline]
    pub(crate) fn in_use(&self) -> bool {
        !self.live.is_empty()
    }

    /// Puts a memory in a scope. Names differing only in case or outer spaces are the same.
    pub(crate) fn set(&mut self, slot: usize, name: &str) {
        self.remove(slot);
        let key = name.trim().to_lowercase();
        if key.is_empty() {
            return;
        }
        let id = *self.ids.entry(key.clone()).or_insert(self.live.len() as u32);
        if id as usize == self.live.len() {
            self.live.push(0);
            self.names.push(key);
        }
        if self.of_slot.len() <= slot {
            self.of_slot.resize(slot + 1, UNSCOPED);
        }
        self.of_slot[slot] = id;
        self.live[id as usize] += 1;
    }

    pub(crate) fn remove(&mut self, slot: usize) {
        if let Some(scope) = self.of_slot.get_mut(slot)
            && *scope != UNSCOPED
        {
            self.live[*scope as usize] -= 1;
            *scope = UNSCOPED;
        }
    }

    /// Looks at the entities of a question, each given by the slots of all memories with it, and at
    /// the memories that match its words, best first. `total` is the number of all memories. `None`
    /// if there is nothing to choose between.
    pub(crate) fn focus<E, S>(&self, entities: E, words: &[(usize, f32)], total: usize) -> Option<Focus<'_>>
    where
        E: Iterator<Item = S>,
        S: Iterator<Item = u64>,
    {
        let scoped: u32 = self.live.iter().sum();
        // Memories without a scope are a group like the others, only that they are never moved.
        let rest = (total as u32).saturating_sub(scoped);
        let projects = self.live.iter().filter(|&&n| n > 0).count();
        if projects < 2 {
            return None;
        }
        let groups = projects + usize::from(rest > 0);
        let all = self.live.len();
        let group = |slot: usize| (self.of(slot) as usize).min(all);

        let mut named = vec![false; all + 1];
        let mut rates = vec![0.0f32; all + 1];
        for slots in entities {
            rates.fill(0.0);
            for slot in slots {
                rates[group(slot as usize)] += 1.0;
            }
            for (rate, &n) in rates.iter_mut().zip(self.live.iter().chain([&rest])) {
                *rate /= n.max(1) as f32;
            }
            let sum: f32 = rates.iter().sum();
            if sum <= 0.0 {
                continue;
            }
            // The entropy that is left once this entity is seen.
            let left: f32 = rates.iter().filter(|r| **r > 0.0).map(|r| -(r / sum) * (r / sum).ln()).sum();
            let most = (groups as f32).ln();
            if most - left >= TELLING * most {
                let first = rates.iter().copied().fold(0.0, f32::max);
                for (named, rate) in named.iter_mut().zip(&rates) {
                    *named |= *rate >= ALSO * first;
                }
            }
        }

        let mut factors = vec![0.0f32; all];
        if let (Some(&(_, best)), Some(&(_, last))) = (words.first(), words.last()) {
            factors.fill((last - best) * WORSE_WORDS);
            let mut seen = vec![false; all + 1];
            for &(slot, score) in words {
                let scope = group(slot);
                if scope < all && !std::mem::replace(&mut seen[scope], true) {
                    factors[scope] = (score - best) * WORSE_WORDS;
                }
            }
        }
        let any = named.contains(&true);
        for (factor, named) in factors.iter_mut().zip(named) {
            *factor = (*factor - if any && !named { NOT_NAMED } else { 0.0 }).exp();
        }
        Some(Focus { scopes: self, factors })
    }
}

/// How many near neighbours of a memory count.
const NEAR: usize = 3;
/// How much of its mean similarity to those is taken off its similarity to a question.
const CROWDED: f32 = 0.35;
const NOBODY: u32 = u32::MAX;

/// The nearest neighbours of every embedding, by its row. They are looked for among the embeddings
/// next to it in the quantized index when it comes in, which is where near copies end up.
#[derive(Default)]
pub(crate) struct Crowd {
    rows: Vec<Row>,
}

#[derive(Clone, Copy)]
struct Row {
    /// 0 once the embedding is gone.
    length: f32,
    near: [(u32, f32); NEAR],
}

impl Row {
    fn meet(&mut self, row: u32, cosine: f32) {
        if self.near.iter().any(|n| n.0 == row) {
            return;
        }
        let at = self.near.iter().position(|n| n.0 == NOBODY || cosine > n.1);
        if let Some(at) = at {
            self.near[at..].rotate_right(1);
            self.near[at] = (row, cosine);
        }
    }
}

impl Crowd {
    pub(crate) fn ram_bytes(&self) -> usize {
        self.rows.len() * size_of::<Row>()
    }

    /// Adds the embedding in `row`, whose products with those in `others` are known.
    pub(crate) fn add(&mut self, row: u32, length: f32, others: &[u32], products: &[f32]) {
        if self.rows.len() <= row as usize {
            self.rows.resize(row as usize + 1, Row { length: 0.0, near: [(NOBODY, 0.0); NEAR] });
        }
        self.rows[row as usize].length = length;
        for (&other, &product) in others.iter().zip(products) {
            let both = length * self.rows.get(other as usize).map_or(0.0, |r| r.length);
            if other != row && both > 0.0 && (product / both).is_finite() {
                let cosine = (product / both).clamp(-1.0, 1.0);
                self.rows[row as usize].meet(other, cosine);
                self.rows[other as usize].meet(row, cosine);
            }
        }
    }

    pub(crate) fn remove(&mut self, row: u32) {
        if let Some(row) = self.rows.get_mut(row as usize) {
            row.length = 0.0;
        }
    }

    fn mean(&self, row: u32) -> Option<f32> {
        let row = self.rows.get(row as usize)?;
        let here = row.near.iter().filter(|n| n.0 != NOBODY && self.rows[n.0 as usize].length > 0.0);
        let (n, sum) = here.fold((0, 0.0), |(n, sum), near| (n + 1, sum + near.1));
        if n > 0 { Some(row.length * sum / n as f32) } else { None }
    }

    /// Takes off what is due from `found`, slots with their products with a question of this length.
    /// What is left stays on the same scale.
    pub(crate) fn thin_out(&self, found: &mut [(usize, f32)], length: f32, row_of: impl Fn(usize) -> u32) {
        let means: Vec<Option<f32>> = found.iter().map(|&(slot, _)| self.mean(row_of(slot))).collect();
        let (n, sum) = means.iter().flatten().fold((0, 0.0), |(n, sum), mean| (n + 1, sum + mean));
        for ((_, score), mean) in found.iter_mut().zip(means) {
            if let Some(mean) = mean {
                *score -= CROWDED * length * (mean - sum / n as f32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ten memories in each of three projects, and ten in none.
    fn projects() -> Scopes {
        let mut scopes = Scopes::default();
        for slot in 0..30 {
            scopes.set(slot, ["Atlas", "Borealis", "Cygnus"][slot / 10]);
        }
        scopes
    }

    fn factors(scopes: &Scopes, entities: &[&[u64]], words: &[(usize, f32)]) -> [f32; 4] {
        let entities = entities.iter().map(|e| e.iter().copied());
        let focus = scopes.focus(entities, words, 40).unwrap();
        [0, 10, 20, 30].map(|slot| focus.factor(slot))
    }

    #[test]
    fn a_name_that_only_some_projects_have_points_to_those() {
        let (scopes, behind) = (projects(), (-NOT_NAMED).exp());
        assert_eq!(factors(&scopes, &[&[3, 4]], &[]), [1.0, behind, behind, 1.0]);
        assert_eq!(factors(&scopes, &[&[3], &[25]], &[]), [1.0, behind, 1.0, 1.0]);
        // Names that say little or nothing about the project, or that nobody knows.
        assert_eq!(factors(&scopes, &[&[3, 13, 23, 33]], &[]), [1.0; 4]);
        assert_eq!(factors(&scopes, &[&[3, 13]], &[]), [1.0; 4]);
        assert_eq!(factors(&scopes, &[&[]], &[]), [1.0; 4]);
        // Memories without a project count as evidence, and are not moved themselves.
        assert_eq!(factors(&scopes, &[&[33]], &[]), [behind, behind, behind, 1.0]);
    }

    #[test]
    fn the_words_count_by_the_best_match_of_each_project() {
        let off = |by: f32| (-by * WORSE_WORDS).exp();
        let words = [(12, 9.0), (3, 7.0), (13, 6.0), (4, 5.0)];
        assert_eq!(factors(&projects(), &[], &words), [off(2.0), 1.0, off(4.0), 1.0]);
    }

    #[test]
    fn there_is_a_choice_only_between_two_projects() {
        let mut scopes = Scopes::default();
        assert!(!scopes.in_use());
        let choice = |scopes: &Scopes| scopes.focus([[0u64].into_iter()].into_iter(), &[], 9).is_some();
        scopes.set(0, "Atlas");
        scopes.set(1, "  atlas ");
        scopes.set(2, " ");
        assert!(scopes.in_use() && !choice(&scopes));
        scopes.set(1, "Borealis");
        assert!(choice(&scopes));
        scopes.remove(1);
        scopes.remove(1);
        assert!(!choice(&scopes));
    }

    #[test]
    fn what_has_near_copies_falls_behind_until_they_are_gone() {
        let mut crowd = Crowd::default();
        crowd.add(0, 1.0, &[0], &[1.0]);
        crowd.add(1, 2.0, &[0, 1], &[2.0, 4.0]); // the same direction, twice as long
        crowd.add(2, 1.0, &[0, 1, 2], &[0.1, 0.2, 1.0]);
        let thinned = |crowd: &Crowd| {
            let mut found = [(0, 0.5), (2, 0.5)];
            crowd.thin_out(&mut found, 1.0, |slot| slot as u32);
            found.map(|(_, score)| score)
        };
        let [copy, other] = thinned(&crowd);
        assert!(copy < 0.5 && other > 0.5, "{copy} {other}");
        assert!((copy + other - 1.0).abs() < 1e-6);
        crowd.remove(1);
        assert_eq!(thinned(&crowd), [0.5; 2]);
    }

    #[test]
    fn a_memory_remembers_its_three_nearest() {
        let mut row = Row { length: 1.0, near: [(NOBODY, 0.0); NEAR] };
        for (id, cosine) in [(1, 0.2), (2, -0.5), (3, 0.9), (4, 0.5), (3, 0.9), (5, 0.1)] {
            row.meet(id, cosine);
        }
        assert_eq!(row.near, [(3, 0.9), (4, 0.5), (1, 0.2)]);
    }
}
