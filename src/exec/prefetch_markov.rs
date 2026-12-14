//! Part A (A7) — Precognitive Markov Prefetcher.
//!
//! Maintains a bounded per-agent first-order Markov transition table over
//! `(AccessClass, locality_bucket)` states (`16 × 16 × u16 = 512 B/agent`).
//! On `on_llm_wait_hint(agent_id)`, predicts the highest-probability next read
//! and warms its target address/pocket into CPU cache while the agent awaits an LLM.

use std::collections::HashMap;

use crate::simd::pocket::prefetch_read;

/// Number of Markov states per agent (4 access classes × 4 locality buckets).
pub const NUM_MARKOV_STATES: usize = 16;

/// Coarse access class observed by the precognitive prefetcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AccessClass {
    CrystalRead = 0,
    MemoryIdGet = 1,
    PrefixScan = 2,
    BatchGet = 3,
}

impl AccessClass {
    #[inline]
    pub const fn to_state(self, locality_bucket: u8) -> usize {
        ((self as usize) << 2) | ((locality_bucket & 0x03) as usize)
    }

    #[inline]
    pub const fn from_state(state: usize) -> (Self, u8) {
        let cls = match (state >> 2) & 0x03 {
            0 => Self::CrystalRead,
            1 => Self::MemoryIdGet,
            2 => Self::PrefixScan,
            _ => Self::BatchGet,
        };
        (cls, (state & 0x03) as u8)
    }
}

/// Bounded per-agent first-order Markov model (`~600 B/agent`).
#[derive(Clone, Debug)]
struct AgentMarkov {
    last_state: Option<usize>,
    /// Transition counts `transitions[from][to]`.
    transitions: [[u16; NUM_MARKOV_STATES]; NUM_MARKOV_STATES],
    /// Most recently accessed target index (e.g. pocket or record slot) for each state.
    last_target: [usize; NUM_MARKOV_STATES],
}

impl Default for AgentMarkov {
    fn default() -> Self {
        Self {
            last_state: None,
            transitions: [[0u16; NUM_MARKOV_STATES]; NUM_MARKOV_STATES],
            last_target: [0usize; NUM_MARKOV_STATES],
        }
    }
}

impl AgentMarkov {
    #[inline]
    fn observe(&mut self, state: usize, target_idx: usize) {
        let s = state & (NUM_MARKOV_STATES - 1);
        if let Some(prev) = self.last_state {
            if self.transitions[prev][s] == u16::MAX {
                for c in &mut self.transitions[prev] {
                    *c >>= 1;
                }
            }
            self.transitions[prev][s] += 1;
        }
        self.last_target[s] = target_idx;
        self.last_state = Some(s);
    }

    /// Predicts the highest-probability next `(state, target_idx)` with confidence `>= min_conf`.
    #[inline]
    fn predict(&self) -> Option<(usize, usize, f64)> {
        let prev = self.last_state?;
        let row = &self.transitions[prev];
        let mut total = 0u32;
        let mut best_s = 0usize;
        let mut best_c = 0u16;
        for (s, &c) in row.iter().enumerate() {
            total += c as u32;
            if c > best_c {
                best_c = c;
                best_s = s;
            }
        }
        if total == 0 || best_c == 0 {
            return None;
        }
        Some((best_s, self.last_target[best_s], best_c as f64 / total as f64))
    }
}

/// Per-agent precognitive Markov prefetcher with bounded agent capacity.
#[derive(Clone, Debug)]
pub struct MarkovPrefetcher {
    agents: HashMap<u32, AgentMarkov>,
    max_agents: usize,
    min_confidence: f64,
}

impl MarkovPrefetcher {
    pub fn new(max_agents: usize, min_confidence: f64) -> Self {
        Self {
            agents: HashMap::with_capacity(max_agents.min(1024)),
            max_agents: max_agents.max(1),
            min_confidence,
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.agents.len() * (std::mem::size_of::<AgentMarkov>() + 16)
    }

    /// Records an observed access for `agent_id`.
    #[inline]
    pub fn observe(&mut self, agent_id: u32, class: AccessClass, bucket: u8, target_idx: usize) {
        let state = class.to_state(bucket);
        if let Some(m) = self.agents.get_mut(&agent_id) {
            m.observe(state, target_idx);
        } else if self.agents.len() < self.max_agents {
            let mut m = AgentMarkov::default();
            m.observe(state, target_idx);
            self.agents.insert(agent_id, m);
        }
    }

    /// Predicts the next `(AccessClass, bucket, target_idx)` for `agent_id`.
    #[inline]
    pub fn predict_next(&self, agent_id: u32) -> Option<(AccessClass, u8, usize)> {
        let m = self.agents.get(&agent_id)?;
        let (state, target, conf) = m.predict()?;
        if conf >= self.min_confidence {
            let (cls, b) = AccessClass::from_state(state);
            Some((cls, b, target))
        } else {
            None
        }
    }

    /// Explicit idle / LLM-wait hook: prefetches the predicted next slice element
    /// into CPU L1/L2 cache while the agent awaits an outbound LLM call.
    #[inline]
    pub fn on_llm_wait_hint<T>(&self, agent_id: u32, backing_slice: &[T]) -> Option<usize> {
        let (_, _, target_idx) = self.predict_next(agent_id)?;
        if target_idx < backing_slice.len() {
            // SAFETY: `target_idx < backing_slice.len()`.
            prefetch_read(unsafe { backing_slice.as_ptr().add(target_idx) });
            Some(target_idx)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AccessClass, MarkovPrefetcher};

    #[test]
    fn a7_markov_learns_multi_turn_transitions_on_train_and_predicts_on_eval() {
        let mut pf = MarkovPrefetcher::new(64, 0.5);
        // Train agent 1 on a realistic turn loop: CrystalRead(0) -> MemoryIdGet(1) -> PrefixScan(2)
        for _ in 0..20 {
            pf.observe(1, AccessClass::CrystalRead, 0, 100);
            pf.observe(1, AccessClass::MemoryIdGet, 1, 200);
            pf.observe(1, AccessClass::PrefixScan, 2, 300);
        }

        // Held-out eval check: after CrystalRead(0), predicts MemoryIdGet(1) -> target 200.
        pf.observe(1, AccessClass::CrystalRead, 0, 100);
        let pred = pf.predict_next(1).expect("should predict next access");
        assert_eq!(pred, (AccessClass::MemoryIdGet, 1, 200));
    }
}
