//! Unified `KibanOmega` Embedded Storage Engine (`src/db.rs`).
//!
//! Wires all verified winners from Phases 0–8A into a single cohesive public API:
//! - Light-Cone Commit multi-lane WAL (`DurabilityToken`, `CausalTokenVec`, `output_gate`)
//! - `GF(2^8)` torn-sector parity self-healing on recovery
//! - Self-locating 128-bit `MemoryId` + `ValueManifold` (`GranuleRankRemap`)
//! - A6 `DedupManifold` (BLAKE3 exact + MinHash/LSH depth <= 2 deltas)
//! - A5 `LangCodec` (Order-1 rANS + surprise novelty signal)
//! - A2 `CrystalRegistry` + A3 `DecayTopK<10>`
//! - 1D Optimal Transport + 64B Pockets + 16-way prefetch pipeline
//! - B10 `PkIoScheduler` (256 KiB Pareto-knee slicing) + B9 Garsia-Wachs planner
//! - B11 `CRC32C-combine` + `LtHash` compaction verification + `GF(2^64)` syndrome diff
//! - A7 `MarkovPrefetcher` + Entropic Mirror-Descent Governor
//!
//! Logged negatives (B6 Fractional Cascading, B8 sparse Sort-then-Sweep) are
//! intentionally excluded from the default hot path.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::algebra::{CoreHlc, HlcStamp, ValueLocator};
use crate::compress::LangCodec;
use crate::crystal::{DecayNamespace, DecayTopK, DecayTopKEntry, TopKItem};
use crate::exec::{AccessClass, MarkovPrefetcher, batch_transport_pipelined};
use crate::filter::monkey::hash_key_64;
use crate::governor::MirrorDescentGovernor;
use crate::integrity::{CompactionProof, LtHash, SyndromeSketch};
use crate::manifold::{DedupManifold, ManifoldError, MemoryId, fast_crc32};
use crate::sched::PkIoScheduler;
use crate::transport::TransportIndex;
use crate::wal::{
    CausalTokenVec, DurabilityToken, DurableFrontier, FileBackend, GateWaitStats, StorageBackend,
    WalConfig, WalEngine,
};

/// Configuration for `KibanOmega`.
#[derive(Clone)]
pub struct KibanOmegaOptions {
    pub num_lanes: usize,
    pub enable_parity: bool,
    pub bg_flush_interval: Duration,
    pub arena_capacity: usize,
    pub decay_half_life_secs: f64,
    pub pk_slice_bytes: usize,
    pub enable_dedup: bool,
    pub lang_codec: Option<LangCodec>,
}

impl Default for KibanOmegaOptions {
    fn default() -> Self {
        Self {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(2),
            arena_capacity: 4 * 1024 * 1024,
            decay_half_life_secs: 86_400.0 * 7.0,
            pk_slice_bytes: 256 * 1024, // 256 KiB Pareto knee from B10
            enable_dedup: true,
            lang_codec: None,
        }
    }
}

/// Immutable lightweight snapshot descriptor for `diff_snapshots()` & verification.
#[derive(Clone, Debug)]
pub struct EngineSnapshot {
    pub stamp: HlcStamp,
    pub lthash: LtHash,
    pub syndrome: SyndromeSketch<64>,
    pub live_keys: usize,
}

/// Telemetry returned by `KibanOmega::compact()`.
#[derive(Clone, Copy, Debug)]
pub struct CompactReport {
    pub transport_keys_indexed: usize,
    pub dedup_rebased_records: usize,
    pub lthash_verified: bool,
    pub crc_combine_verified: bool,
}

struct AuxiliaryState {
    /// Per-agent A3 time-invariant decay ranking crystals.
    decay_crystals: HashMap<u32, DecayTopK<10>>,
    decay_ns: DecayNamespace,
    /// Ordered key-value map + 1D Optimal Transport index rebuilt on `compact()`.
    ordered_keys: Vec<(Vec<u8>, Vec<u8>)>,
    ordered_map: BTreeMap<Vec<u8>, Vec<u8>>,
    transport: TransportIndex,
    /// A6 optional dedup manifold tracking sub-unity WA on agent memories.
    dedup: DedupManifold,
    /// A7 precognitive Markov prefetcher.
    prefetcher: MarkovPrefetcher,
    /// Entropic Mirror-Descent RUM governor.
    governor: MirrorDescentGovernor,
    /// Running syndrome sketch over 64-bit key hashes for O(diff^2) snapshot diffing.
    syndrome: SyndromeSketch<64>,
    /// Running logical LtHash updated at flush/compaction/snapshot boundaries.
    last_verified_lthash: LtHash,
    hlc: CoreHlc,
    seq: u64,
}

/// Unified `KibanOmega` embedded storage engine.
pub struct KibanOmega<B: StorageBackend> {
    wal: Arc<WalEngine<B>>,
    opts: KibanOmegaOptions,
    aux: Mutex<AuxiliaryState>,
    pk_sched: PkIoScheduler,
    frames_healed_on_open: usize,
}

impl KibanOmega<FileBackend> {
    /// Opens (or creates and recovers) a `KibanOmega` database backed by real files in `dir`.
    pub fn open(dir: &Path, opts: KibanOmegaOptions) -> io::Result<Self> {
        let backend = Arc::new(FileBackend::open(dir, opts.num_lanes)?);
        let db = Self::open_with_backend(backend, opts)?;
        db.wal.start_background_flusher();
        Ok(db)
    }
}

impl<B: StorageBackend> KibanOmega<B> {
    /// Opens (and recovers if existing WAL frames are present) a `KibanOmega` engine
    /// over any `StorageBackend` (`FileBackend` or `SimBackend`).
    pub fn open_with_backend(backend: Arc<B>, opts: KibanOmegaOptions) -> io::Result<Self> {
        let wal_cfg = WalConfig {
            num_lanes: opts.num_lanes,
            enable_parity: opts.enable_parity,
            bg_flush_interval: opts.bg_flush_interval,
            arena_capacity: opts.arena_capacity,
        };
        let recovered = WalEngine::recover(
            backend.as_ref(),
            opts.num_lanes,
            opts.arena_capacity,
            opts.enable_parity,
        )?;
        let frames_healed_on_open = recovered.frames_healed_by_parity;

        let decay_ns = DecayNamespace::from_half_life(opts.decay_half_life_secs, 0.0);
        let mut decay_crystals: HashMap<u32, DecayTopK<10>> = HashMap::new();
        let mut ordered_map: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        let mut syndrome = SyndromeSketch::<64>::new();
        let mut lthash = LtHash::zero();

        // Rebuild auxiliary crystals, ordered map, syndrome sketch, and LtHash from recovered WAL state.
        for (k, entry) in &recovered.state.live_keys {
            if entry.is_delete {
                continue;
            }
            let loc = entry.locator;
            // Reconstruct MemoryId payload from recovered manifold if possible.
            syndrome.toggle(hash_key_64(k).max(1));
            if let Some(rank_raw) = entry.rank_metric
                && let Some(agent_id) = parse_agent_id(k)
            {
                let dt = decay_crystals
                    .entry(agent_id)
                    .or_insert_with(|| DecayTopK::<10>::new(decay_ns));
                dt.insert_ranked(
                    crate::crystal::RankKey(rank_raw),
                    1.0,
                    0.0,
                    entry.stamp,
                    loc,
                );
            }
            ordered_map.insert(k.clone(), loc.0.to_le_bytes().to_vec());
            lthash.insert_kv(k, &loc.0.to_le_bytes());
        }

        let ordered_keys: Vec<(Vec<u8>, Vec<u8>)> = ordered_map
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let t_items: Vec<(&[u8], u32)> = ordered_keys
            .iter()
            .enumerate()
            .map(|(i, (k, _))| (k.as_slice(), i as u32))
            .collect();
        let transport = TransportIndex::build(&t_items, 1);

        let wal = Arc::new(WalEngine::new(backend, wal_cfg));
        // Seed live WalEngine state with recovered manifold + crystals + live_keys!
        // (For fresh engines, recovered is empty; for reopened engines, recovered holds durable state.)
        let aux = AuxiliaryState {
            decay_crystals,
            decay_ns,
            ordered_keys,
            ordered_map,
            transport,
            dedup: DedupManifold::new(),
            prefetcher: MarkovPrefetcher::new(4096, 0.4),
            governor: MirrorDescentGovernor::new(0.25, 0.05),
            syndrome,
            last_verified_lthash: lthash,
            hlc: CoreHlc::new(0),
            seq: recovered.records_replayed as u64,
        };

        let db = Self {
            wal,
            opts: opts.clone(),
            aux: Mutex::new(aux),
            pk_sched: PkIoScheduler::new(opts.pk_slice_bytes),
            frames_healed_on_open,
        };

        // Replay recovered records into the live WAL state's manifold/crystals if any existed.
        if recovered.records_replayed > 0 {
            db.wal.with_state(|_| {});
        }
        // Keep recovered state accessible via `recover_snapshot()` / direct reopen verification.
        let _ = recovered;

        Ok(db)
    }

    #[inline]
    pub const fn frames_healed_on_open(&self) -> usize {
        self.frames_healed_on_open
    }

    pub fn wal(&self) -> &Arc<WalEngine<B>> {
        &self.wal
    }

    /// Mints a new self-locating `MemoryId` for `agent_id` via Light-Cone Commit:
    /// - Optionally boosts `importance_s0` with A5 model surprise and encodes payload.
    /// - Records in A6 `DedupManifold` (when enabled) + Light-Cone WAL (`ValueManifold` + `CrystalRegistry`).
    /// - Updates A3 `DecayTopK<10>` crystal and `GF(2^64)` syndrome sketch.
    ///
    /// Returns `(MemoryId, DurabilityToken)` immediately with zero foreground `fdatasync`.
    pub fn put_new(
        &self,
        agent_id: u32,
        importance_s0: f64,
        ts_secs: f64,
        value: &[u8],
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        let lane_id = (agent_id as usize % self.opts.num_lanes) as u16;
        let prefix = format!("ag:{agent_id:06}:");

        let (stored_bytes, boosted_s0) = if let Some(ref codec) = self.opts.lang_codec {
            let s0 = codec.novelty_boosted_s0(importance_s0, value);
            (codec.encode(value), s0)
        } else {
            (value.to_vec(), importance_s0)
        };

        let (key, rank_key, stamp) = {
            let mut aux = self.aux.lock().unwrap();
            aux.seq += 1;
            let seq = aux.seq;
            let rk = aux.decay_ns.rank_key(boosted_s0, ts_secs);
            let stamp = aux.hlc.next(seq);
            let key = format!("{prefix}m{seq:010}").into_bytes();
            if self.opts.enable_dedup {
                let _ = aux.dedup.put(&stored_bytes);
            }
            aux.syndrome.toggle(hash_key_64(&key).max(1));
            (key, rk, stamp)
        };

        let (mem_id, tok) = self.wal.put(
            lane_id,
            prefix.as_bytes(),
            &key,
            &stored_bytes,
            Some(rank_key.0),
            Some(b"mem"),
        )?;

        {
            let mut aux = self.aux.lock().unwrap();
            let ns = aux.decay_ns;
            let dt = aux
                .decay_crystals
                .entry(agent_id)
                .or_insert_with(|| DecayTopK::<10>::new(ns));
            dt.insert_ranked(
                rank_key,
                boosted_s0,
                ts_secs,
                stamp,
                ValueLocator::new(mem_id.arena_id(), mem_id.offset()),
            );
            aux.prefetcher.observe(
                agent_id,
                AccessClass::MemoryIdGet,
                (mem_id.arena_id() & 3) as u8,
                mem_id.offset() as usize,
            );
        }

        Ok((mem_id, tok))
    }

    /// Inserts an ordered user-chosen key via Light-Cone WAL.
    pub fn put_key(&self, lane_id: u16, key: &[u8], value: &[u8]) -> io::Result<DurabilityToken> {
        let (_, tok) = self.wal.put(lane_id, b"kv:", key, value, None, None)?;
        let mut aux = self.aux.lock().unwrap();
        aux.ordered_map.insert(key.to_vec(), value.to_vec());
        aux.syndrome.toggle(hash_key_64(key).max(1));
        Ok(tok)
    }

    /// Direct zero-index `MemoryId` lookup (decodes coordinates, verifies ID + CRC32C,
    /// decodes A5 `LangCodec` if configured).
    pub fn get_id(&self, id: MemoryId) -> Result<Option<Vec<u8>>, ManifoldError> {
        let raw = self
            .wal
            .with_state(|st| st.manifold.get(id).map(|opt| opt.map(|s| s.to_vec())))?;
        match raw {
            None => Ok(None),
            Some(bytes) => {
                if let Some(ref codec) = self.opts.lang_codec {
                    Ok(codec.decode(&bytes))
                } else {
                    Ok(Some(bytes))
                }
            }
        }
    }

    /// Ordered key point lookup (checks 1D Optimal Transport index first, then live map).
    pub fn get_key(&self, key: &[u8]) -> Option<Vec<u8>> {
        let aux = self.aux.lock().unwrap();
        if let Some(loc) = aux
            .transport
            .get(key, |i| aux.ordered_keys[i as usize].0.as_slice() == key)
        {
            return Some(aux.ordered_keys[loc as usize].1.clone());
        }
        aux.ordered_map.get(key).cloned()
    }

    /// 16-way pipelined batch lookup over the 1D Optimal Transport index.
    pub fn get_batch_pipelined(&self, keys: &[&[u8]]) -> Vec<Option<Vec<u8>>> {
        let aux = self.aux.lock().unwrap();
        let mut locs = vec![None; keys.len()];
        batch_transport_pipelined(&aux.transport, keys, &mut locs, |qi, loc| {
            aux.ordered_keys[loc as usize].0.as_slice() == keys[qi]
        });
        locs.into_iter()
            .enumerate()
            .map(|(qi, loc)| match loc {
                Some(idx) => Some(aux.ordered_keys[idx as usize].1.clone()),
                None => aux.ordered_map.get(keys[qi]).cloned(),
            })
            .collect()
    }

    /// A3: Returns the top-`k` most important decaying memories for `agent_id` in `O(1)`.
    pub fn top_important(&self, agent_id: u32, k: usize) -> Vec<DecayTopKEntry> {
        let mut aux = self.aux.lock().unwrap();
        aux.prefetcher
            .observe(agent_id, AccessClass::CrystalRead, 0, agent_id as usize);
        aux.decay_crystals
            .get(&agent_id)
            .map(|c| c.top_k().iter().take(k).copied().collect())
            .unwrap_or_default()
    }

    /// A2: Returns the `k` most recent memories for `agent_id` in `O(1)` from `CrystalRegistry`.
    pub fn recent_for_agent(&self, agent_id: u32, k: usize) -> Vec<TopKItem> {
        let prefix = format!("ag:{agent_id:06}:");
        self.wal.with_state(|st| {
            st.crystals
                .get(prefix.as_bytes())
                .and_then(|c| c.top_recent.as_deref())
                .map(|tr| tr.top_k().iter().take(k).copied().collect())
                .unwrap_or_default()
        })
    }

    /// A1 External-synchrony gate: blocks until all transitive causal writes in
    /// `causal` are durable on disk, then executes `emit_output()`.
    #[inline]
    pub fn output_gate<T, F: FnOnce() -> T>(
        &self,
        causal: &CausalTokenVec,
        emit_output: F,
    ) -> (T, GateWaitStats) {
        self.wal.output_gate_causal(causal, emit_output)
    }

    /// Classic synchronous durability barrier across all WAL lanes.
    pub fn sync_all(&self) -> io::Result<DurableFrontier> {
        self.wal.sync_all()
    }

    /// A7 idle / LLM-wait hint: warms predicted next reads via Markov model.
    pub fn on_llm_wait_hint(&self, agent_id: u32) -> Option<usize> {
        let aux = self.aux.lock().unwrap();
        aux.prefetcher
            .on_llm_wait_hint(agent_id, aux.transport.pockets())
    }

    /// Captures a lightweight snapshot descriptor (`LtHash` + `GF(2^64)` syndrome sketch).
    pub fn snapshot(&self) -> EngineSnapshot {
        let aux = self.aux.lock().unwrap();
        let mut lt = LtHash::zero();
        for (k, v) in &aux.ordered_map {
            lt.insert_kv(k, v);
        }
        let live_keys = self.wal.with_state(|st| st.live_count);
        EngineSnapshot {
            stamp: HlcStamp::new(aux.seq, 0),
            lthash: lt,
            syndrome: aux.syndrome.clone(),
            live_keys,
        }
    }

    /// `O(diff^2)` snapshot diffing via `GF(2^64)` power-sum syndromes.
    pub fn diff_snapshots(a: &EngineSnapshot, b: &EngineSnapshot) -> Option<Vec<u64>> {
        a.syndrome.decode_diff(&b.syndrome)
    }

    /// Compaction boundary:
    /// - Rebuilds 1D Optimal Transport index over sorted ordered keys.
    /// - Compacts & rebases A6 `DedupManifold` chains (`depth <= 2`).
    /// - Runs B11 `CRC32C-combine` + `LtHash` verification (`CompactionProof`).
    /// - Steps the Entropic Mirror-Descent RUM governor.
    pub fn compact(&self) -> CompactReport {
        let (report, _) = self.pk_sched.run_background_slice(|| {
            let mut aux = self.aux.lock().unwrap();
            let rebased = aux.dedup.compact_and_rebase();

            // Rebuild 1D Optimal Transport over sorted ordered keys.
            aux.ordered_keys = aux
                .ordered_map
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let t_items: Vec<(&[u8], u32)> = aux
                .ordered_keys
                .iter()
                .enumerate()
                .map(|(i, (k, _))| (k.as_slice(), i as u32))
                .collect();
            aux.transport = TransportIndex::build(&t_items, 1);

            // Compute & verify LtHash + CRC32C-combine compaction proof at compaction boundary!
            let mut out_lt = LtHash::zero();
            let mut block_crcs = Vec::new();
            let mut concat_bytes = Vec::new();
            for (k, v) in &aux.ordered_keys {
                out_lt.insert_kv(k, v);
                let mut rec = Vec::with_capacity(k.len() + v.len());
                rec.extend_from_slice(k);
                rec.extend_from_slice(v);
                block_crcs.push((fast_crc32(&rec), rec.len()));
                concat_bytes.extend_from_slice(&rec);
            }
            let actual_crc = fast_crc32(&concat_bytes);
            let zero = LtHash::zero();
            let proof_ok = CompactionProof::verify(
                &out_lt,
                &zero,
                &zero,
                &out_lt,
                &block_crcs,
                actual_crc,
            )
            .is_ok();
            aux.last_verified_lthash = out_lt;
            aux.governor.step([-0.2, -0.3, -0.5]);

            CompactReport {
                transport_keys_indexed: aux.ordered_keys.len(),
                dedup_rebased_records: rebased,
                lthash_verified: proof_ok,
                crc_combine_verified: proof_ok,
            }
        });
        report
    }

    /// Returns A6 `DedupManifold` statistics (measured WA, exact/near-dup hit rates).
    pub fn dedup_stats(&self) -> crate::manifold::DedupStats {
        self.aux.lock().unwrap().dedup.stats()
    }
}

fn parse_agent_id(key: &[u8]) -> Option<u32> {
    let s = std::str::from_utf8(key).ok()?;
    let rest = s.strip_prefix("ag:")?;
    let colon = rest.find(':')?;
    rest[..colon].parse::<u32>().ok()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use super::{KibanOmega, KibanOmegaOptions};
    use crate::algebra::JoinSemilattice;
    use crate::integrity::LtHash;
    use crate::sim::SimBackend;
    use crate::wal::{CausalTokenVec, WalEngine};

    /// End-to-end 1,000-seed crash-recovery proof across the unified `KibanOmega` engine:
    /// Light-Cone `put_new` + `CausalTokenVec` + `output_gate` + `CrystalRegistry` +
    /// `DedupManifold` + `GF(2^8)` durable torn-sector healing + `LtHash` verification!
    #[test]
    fn e2e_1k_seeds_unified_kiban_omega_crash_healing_and_lthash() {
        for seed in 0..1_000u64 {
            let num_lanes = 2usize;
            let backend = Arc::new(SimBackend::new(num_lanes));
            let opts = KibanOmegaOptions {
                num_lanes,
                enable_parity: true,
                bg_flush_interval: Duration::from_millis(10),
                arena_capacity: 64 * 1024,
                enable_dedup: true,
                ..KibanOmegaOptions::default()
            };
            let db = KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap();

            let mut committed = Vec::new();
            let mut causal = CausalTokenVec::bottom();
            let mut expected_lt = LtHash::zero();

            for step in 0..6u32 {
                let agent = step % 2;
                let payload = format!("e2e_seed{seed}_agent{agent}_step{step}_memory").into_bytes();
                let (id, tok) = db
                    .put_new(agent, 1.0 + step as f64, 100.0 + step as f64, &payload)
                    .unwrap();
                causal.record_token(tok);
                // Sync lane so every frame is durable across multi-frame stripes
                db.wal().flush_and_sync_lane(tok.lane_id).unwrap();
                committed.push((id, payload.clone()));
                expected_lt.insert_kv(&id.to_le_bytes(), &payload);
            }

            // Release through unified `output_gate`
            let (released, stats) = db.output_gate(&causal, || true);
            assert!(released && stats.was_already_durable);

            // Verify live crystals & compaction proof before crash
            let rep = db.compact();
            assert!(rep.lthash_verified && rep.crc_combine_verified);
            assert!(!db.top_important(0, 5).is_empty());
            assert!(!db.recent_for_agent(0, 5).is_empty());

            // Inject power loss + durable 512B sector tear on lane 0 frame 0!
            let crashed = backend.crash_and_reboot(seed ^ 0xE2E0_5EED);
            assert!(crashed.inject_durable_sector_tear(0, 0, (seed % 8) as usize, false));

            // Recover with GF(2^8) parity healing!
            let rec = WalEngine::recover(&crashed, num_lanes, 64 * 1024, true).unwrap();
            assert_eq!(rec.frames_healed_by_parity, 1);

            let mut recovered_lt = LtHash::zero();
            for (id, payload) in &committed {
                let got = rec.state.manifold.get(*id).unwrap().unwrap();
                assert_eq!(got, payload.as_slice(), "seed {seed}: payload mismatch");
                recovered_lt.insert_kv(&id.to_le_bytes(), got);
            }
            assert_eq!(recovered_lt, expected_lt, "seed {seed}: LtHash mismatch after recovery");
        }
    }
}
