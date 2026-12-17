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
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use crate::algebra::{AtomicSeqlock, CoreHlc, HlcStamp, ValueLocator};
use crate::cognitive::{
    AgentCognitiveIndex, Bitemporal, COGNITIVE_WAL_PREFIX, CognitiveHit, CognitiveHyperbolicHit,
    CognitiveRecord, CognitiveSearchOutcome, HybridWeights, TimeTravel,
};
use crate::compress::{LangCodec, SieveCache};
use crate::crystal::{DecayNamespace, DecayTopK, DecayTopKEntry, TopKItem};
use crate::exec::{MarkovPrefetcher, batch_transport_pipelined};
use crate::filter::monkey::hash_key_64;
use crate::governor::MirrorDescentGovernor;
use crate::integrity::{CompactionProof, LtHash, SyndromeSketch};
use crate::manifold::{DedupManifold, ManifoldError, MemoryId, fast_crc32};
use crate::retrieval::{AbstentionDecision, ConstraintSchema, Reason, TypedCoverageConfig};
use crate::sched::PkIoScheduler;
use crate::transport::TransportIndex;
use crate::wal::{
    CausalTokenVec, DurabilityToken, DurableFrontier, FileBackend, GateWaitStats, MAX_RECORD_BYTES,
    StorageBackend, WalConfig, WalEngine, WalRecord,
};

/// Controls when A5 `LangCodec` (Order-1 rANS) and A6 `DedupManifold` run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressionPolicy {
    /// Default: store hot foreground writes raw in `ValueManifold` for sub-microsecond
    /// `get_id()` and high-throughput `put_new()`; compress & deduplicate cold records
    /// asynchronously/explicitly during `compact()` while preserving immutable `MemoryId`s.
    HotRawColdRans,
    /// Space-first opt-in profile: run Order-1 rANS + MinHash/LSH dedup inline on every
    /// `put_new()` and decode inline on every `get_id()`.
    InlineRans,
}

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
    pub compression_policy: CompressionPolicy,
    /// Byte budget for the NSDI '24 SIEVE cold-read decompression cache (default: 32 MiB).
    pub sieve_cache_bytes: usize,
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
            compression_policy: CompressionPolicy::HotRawColdRans,
            sieve_cache_bytes: 32 * 1024 * 1024,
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
    pub cold_compressed_records: usize,
    pub dedup_rebased_records: usize,
    pub lthash_verified: bool,
    pub crc_combine_verified: bool,
}

/// Cache-line-aligned per-lane hot shard (`RwLock`-protected) so concurrent threads
/// across lanes never contend on a global lock during `put_new`, `top_important`,
/// or `recent_for_agent`.
#[repr(C, align(64))]
struct HotAgentShard {
    decay_crystals: HashMap<u32, DecayTopK<10>>,
    syndrome: SyndromeSketch<64>,
    hlc: CoreHlc,
    seq: u64,
}

/// Cold/background auxiliary state (only touched by ordered-key ops, `compact()`,
/// `snapshot()`, `on_llm_wait_hint()`, or `InlineRans` dedup — NEVER on the hot
/// `HotRawColdRans` `put_new`/`get_id`/`top_important`/`recent_for_agent` path!).
struct ColdAuxiliaryState {
    ordered_keys: Vec<(Vec<u8>, Vec<u8>)>,
    ordered_map: BTreeMap<Vec<u8>, Vec<u8>>,
    transport: TransportIndex,
    dedup: DedupManifold,
    prefetcher: MarkovPrefetcher,
    governor: MirrorDescentGovernor,
    syndrome: SyndromeSketch<64>,
    /// Running pre-compaction `LtHash` maintained on `open_with_backend` + `put_key`
    /// so `CompactionProof::verify` compares true pre-compaction input vs post-compaction output.
    live_ordered_lthash: LtHash,
    last_verified_lthash: LtHash,
}

/// Number of dense per-agent lock-free `AtomicSeqlock` fast-path slots (`agent_id < 8192`).
const FAST_AGENT_SLOTS: usize = 8_192;

/// Fixed-size `Copy` snapshot of an agent's top-10 decaying memories stored in a
/// zero-UB `AtomicSeqlock` for lock-free, zero-allocation reads.
#[repr(C)]
#[derive(Clone, Copy)]
struct DecaySlot10 {
    entries: [DecayTopKEntry; 10],
    len: u64,
}

impl Default for DecaySlot10 {
    fn default() -> Self {
        Self {
            entries: [DecayTopKEntry::EMPTY; 10],
            len: 0,
        }
    }
}

/// Unified `KibanOmega` embedded storage engine.
pub struct KibanOmega<B: StorageBackend> {
    wal: Arc<WalEngine<B>>,
    opts: KibanOmegaOptions,
    decay_ns: DecayNamespace,
    hot_shards: Vec<RwLock<HotAgentShard>>,
    /// Lock-free `AtomicSeqlock` fast-path cache for `top_important_into(agent_id)` (`agent_id < 8192`).
    decay_fast_slots: Box<[AtomicSeqlock<DecaySlot10, 52>]>,
    /// NSDI '24 SIEVE decompression cache for cold-compacted rANS records (zero pointer mutation on hit).
    cold_sieve_cache: RwLock<SieveCache<MemoryId, Vec<u8>>>,
    /// Phase V3 per-agent cognitive retrieval indexes (lazily populated on `put_memory_cognitive`).
    cognitive: RwLock<HashMap<u32, AgentCognitiveIndex>>,
    aux: Mutex<ColdAuxiliaryState>,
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
        let num_lanes = opts.num_lanes;
        let mut shard_states: Vec<HotAgentShard> = (0..num_lanes)
            .map(|i| HotAgentShard {
                decay_crystals: HashMap::new(),
                syndrome: SyndromeSketch::<64>::new(),
                hlc: CoreHlc::new(i as u16),
                seq: 0,
            })
            .collect();
        let mut ordered_map: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        let mut cold_syndrome = SyndromeSketch::<64>::new();
        let mut live_ordered_lthash = LtHash::zero();

        // Rebuild sharded crystals, ordered map, syndrome sketch, and LtHash from recovered WAL state.
        for (k, entry) in &recovered.state.live_keys {
            if entry.is_delete {
                continue;
            }
            let loc = entry.locator;
            let kh = hash_key_64(k).max(1);
            if let Some(rank_raw) = entry.rank_metric
                && let Some(agent_id) = parse_agent_id(k)
            {
                let shard = &mut shard_states[agent_id as usize % num_lanes];
                shard.syndrome.toggle(kh);
                // Strictly monotonic sequence floor parsed from key so crash/delete never reuses a seq.
                if let Some(parsed_seq) = parse_agent_seq(k) {
                    let local_seq = parsed_seq / (num_lanes as u64);
                    shard.seq = shard.seq.max(local_seq);
                } else {
                    shard.seq += 1;
                }
                let (s0, t0) = entry
                    .decay_meta
                    .map(|(sb, tb)| (f64::from_bits(sb), f64::from_bits(tb)))
                    .unwrap_or((1.0, 0.0));
                let dt = shard
                    .decay_crystals
                    .entry(agent_id)
                    .or_insert_with(|| DecayTopK::<10>::new(decay_ns));
                dt.insert_ranked(
                    crate::crystal::RankKey(rank_raw),
                    s0,
                    t0,
                    entry.stamp,
                    loc,
                );
            } else {
                cold_syndrome.toggle(kh);
                // Restore the exact value bytes from the recovered ValueManifold for `put_key` entries.
                if let Some((_, raw_bytes, is_comp)) = recovered
                    .state
                    .manifold
                    .get_at_locator(loc.arena_id(), loc.offset())
                {
                    let val_bytes = if is_comp {
                        opts.lang_codec
                            .as_ref()
                            .and_then(|c| c.decode(raw_bytes))
                            .unwrap_or_else(|| raw_bytes.to_vec())
                    } else {
                        raw_bytes.to_vec()
                    };
                    live_ordered_lthash.insert_kv(k, &val_bytes);
                    ordered_map.insert(k.clone(), val_bytes);
                }
            }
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

        let decay_fast_slots: Box<[AtomicSeqlock<DecaySlot10, 52>]> = (0..FAST_AGENT_SLOTS)
            .map(|_| AtomicSeqlock::new(DecaySlot10::default()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        for shard in &shard_states {
            for (&agent_id, dt) in &shard.decay_crystals {
                if (agent_id as usize) < FAST_AGENT_SLOTS {
                    let mut snap = DecaySlot10::default();
                    let top = dt.top_k();
                    let n = top.len().min(10);
                    snap.entries[..n].copy_from_slice(&top[..n]);
                    snap.len = n as u64;
                    decay_fast_slots[agent_id as usize].store(snap);
                }
            }
        }

        let wal = Arc::new(WalEngine::from_recovered(backend, wal_cfg, recovered));
        let hot_shards = shard_states.into_iter().map(RwLock::new).collect();
        let aux = ColdAuxiliaryState {
            ordered_keys,
            ordered_map,
            transport,
            dedup: DedupManifold::new(),
            prefetcher: MarkovPrefetcher::new(4096, 0.4),
            governor: MirrorDescentGovernor::new(0.25, 0.05),
            syndrome: cold_syndrome,
            live_ordered_lthash: live_ordered_lthash.clone(),
            last_verified_lthash: live_ordered_lthash,
        };

        let db = Self {
            wal,
            opts: opts.clone(),
            decay_ns,
            hot_shards,
            decay_fast_slots,
            cold_sieve_cache: RwLock::new(SieveCache::new(opts.sieve_cache_bytes)),
            cognitive: RwLock::new(HashMap::new()),
            aux: Mutex::new(aux),
            pk_sched: PkIoScheduler::new(opts.pk_slice_bytes),
            frames_healed_on_open,
        };

        // Rebuild Phase V3 cognitive indexes from persisted `\x00cog:` sidecar records.
        let mut cog_records: Vec<CognitiveRecord> = Vec::new();
        {
            let aux_guard = db.aux.lock().unwrap();
            for (k, v) in &aux_guard.ordered_map {
                if k.starts_with(COGNITIVE_WAL_PREFIX)
                    && let Some(rec) = CognitiveRecord::decode(v)
                {
                    cog_records.push(rec);
                }
            }
        }
        if !cog_records.is_empty() {
            // Replay in transaction-time order so version chains rebuild exactly as recorded.
            cog_records.sort_by(|a, b| {
                a.bitemporal
                    .tx_time
                    .total_cmp(&b.bitemporal.tx_time)
                    .then(a.t0.total_cmp(&b.t0))
            });
            let mut cog_map = db.cognitive.write().unwrap();
            for rec in cog_records {
                let text = db
                    .get_id(rec.memory_id)
                    .ok()
                    .flatten()
                    .and_then(|b| String::from_utf8(b).ok())
                    .unwrap_or_default();
                let ent_refs: Vec<&str> = rec.entities.iter().map(|s| s.as_str()).collect();
                cog_map
                    .entry(rec.agent_id)
                    .or_default()
                    .insert_bitemporal(
                        rec.memory_id,
                        &text,
                        &rec.embedding,
                        &ent_refs,
                        rec.lambda,
                        rec.s0,
                        rec.t0,
                        rec.fact_key.as_deref(),
                        rec.bitemporal,
                    );
            }
            for idx in cog_map.values_mut() {
                idx.seal();
            }
        }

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
        let shard_idx = agent_id as usize % self.opts.num_lanes;
        let lane_id = shard_idx as u16;
        let prefix = format_agent_prefix(agent_id);

        let inline_rans = self.opts.compression_policy == CompressionPolicy::InlineRans;
        let (encoded_buf, is_compressed, logical_crc, boosted_s0) = if inline_rans
            && let Some(ref codec) = self.opts.lang_codec
        {
            let s0 = codec.novelty_boosted_s0(importance_s0, value);
            let enc = codec.encode(value);
            (Some(enc), true, Some(fast_crc32(value)), s0)
        } else {
            (None, false, None, importance_s0)
        };
        let payload_ref: &[u8] = encoded_buf.as_deref().unwrap_or(value);
        let decay_meta = (boosted_s0.to_bits(), ts_secs.to_bits());
        // Validate WAL record size BEFORE mutating `hot_shards` or `aux.dedup`.
        WalRecord::validate_slices(
            Some(decay_meta),
            &prefix,
            &[0u8; 21],
            Some(b"mem"),
            payload_ref,
        )?;

        let rank_key = self.decay_ns.rank_key(boosted_s0, ts_secs);
        let (global_seq, key, stamp) = {
            let mut shard = self.hot_shards[shard_idx].write().unwrap();
            shard.seq += 1;
            // Globally unique key sequence with zero shared atomic counter!
            let global_seq = shard.seq * (self.opts.num_lanes as u64) + (shard_idx as u64);
            let stamp = shard.hlc.next(global_seq);
            let key = format_agent_key(&prefix, global_seq);
            shard.syndrome.toggle(hash_key_64(&key).max(1));
            (global_seq, key, stamp)
        };
        if inline_rans && self.opts.enable_dedup {
            let _ = self.aux.lock().unwrap().dedup.put(payload_ref);
        }

        let (mem_id, tok) = self.wal.put_minted_zero_alloc(
            lane_id,
            agent_id,
            global_seq,
            &prefix,
            &key,
            payload_ref,
            is_compressed,
            logical_crc,
            rank_key.0,
            (boosted_s0.to_bits(), ts_secs.to_bits()),
        )?;

        {
            let mut shard = self.hot_shards[shard_idx].write().unwrap();
            let ns = self.decay_ns;
            let dt = shard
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
            if (agent_id as usize) < FAST_AGENT_SLOTS {
                let mut snap = DecaySlot10::default();
                let top = dt.top_k();
                let n = top.len().min(10);
                snap.entries[..n].copy_from_slice(&top[..n]);
                snap.len = n as u64;
                self.decay_fast_slots[agent_id as usize].store(snap);
            }
        }

        Ok((mem_id, tok))
    }

    /// Inserts an ordered user-chosen key via Light-Cone WAL.
    pub fn put_key(&self, lane_id: u16, key: &[u8], value: &[u8]) -> io::Result<DurabilityToken> {
        let (_, tok) = self.wal.put(lane_id, b"kv:", key, value, None, None)?;
        let mut aux = self.aux.lock().unwrap();
        if let Some(old_val) = aux.ordered_map.insert(key.to_vec(), value.to_vec()) {
            aux.live_ordered_lthash.remove_kv(key, &old_val);
        }
        aux.live_ordered_lthash.insert_kv(key, value);
        aux.syndrome.toggle(hash_key_64(key).max(1));
        Ok(tok)
    }

    /// Direct zero-index `MemoryId` lookup:
    /// - Under `HotRawColdRans`, hot records return verified raw bytes directly with
    ///   zero decompression overhead.
    /// - Cold-compacted (or `InlineRans`) records flagged `FLAG_COMPRESSED` are
    ///   transparently decoded with A5 `LangCodec` and verified against `id.check_bits`.
    pub fn get_id(&self, id: MemoryId) -> Result<Option<Vec<u8>>, ManifoldError> {
        self.get_id_with(id, |bytes| bytes.to_vec())
    }

    /// Zero-copy `MemoryId` lookup: invokes `f(&[u8])` directly on the verified
    /// `ValueManifold` arena slice for hot-raw records (zero heap allocation, zero copy).
    #[inline]
    pub fn get_id_with<R>(
        &self,
        id: MemoryId,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<Option<R>, ManifoldError> {
        enum FastResult<R> {
            Missing,
            RawDone(R),
            Compressed(Vec<u8>),
        }
        let mut f_opt = Some(f);
        let res = self.wal.with_id_shard(id, |st| -> Result<FastResult<R>, ManifoldError> {
            match st.manifold.get_with_flags(id)? {
                None => Ok(FastResult::Missing),
                Some((slice, false)) => Ok(FastResult::RawDone((f_opt.take().unwrap())(slice))),
                Some((slice, true)) => Ok(FastResult::Compressed(slice.to_vec())),
            }
        })?;
        match res {
            FastResult::Missing => Ok(None),
            FastResult::RawDone(val) => Ok(Some(val)),
            FastResult::Compressed(bytes) => {
                // Fast path: check SIEVE cold-read cache under shared RwLock::read (zero list mutation!)
                if self.opts.sieve_cache_bytes > 0
                    && let Some(hit) = self
                        .cold_sieve_cache
                        .read()
                        .unwrap()
                        .get_with(&id, |v| (f_opt.take().unwrap())(v.as_slice()))
                {
                    return Ok(Some(hit));
                }
                let Some(ref codec) = self.opts.lang_codec else {
                    return Err(ManifoldError::InvalidMagic);
                };
                let Some(decoded) = codec.decode(&bytes) else {
                    return Err(ManifoldError::ChecksumMismatch);
                };
                if !id.verify_check_bits(fast_crc32(&decoded)) {
                    return Err(ManifoldError::ChecksumMismatch);
                }
                let out = (f_opt.take().unwrap())(&decoded);
                if self.opts.sieve_cache_bytes > 0 {
                    let len = decoded.len();
                    self.cold_sieve_cache
                        .write()
                        .unwrap()
                        .insert(id, decoded, len);
                }
                Ok(Some(out))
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

    /// A3: Zero-allocation, lock-free `AtomicSeqlock` read of the top-10 decaying
    /// memories for `agent_id` directly into caller stack buffer `out` (`agent_id < 8192`).
    #[inline]
    pub fn top_important_into(&self, agent_id: u32, out: &mut [DecayTopKEntry; 10]) -> usize {
        if (agent_id as usize) < FAST_AGENT_SLOTS {
            let snap = self.decay_fast_slots[agent_id as usize].load();
            let n = (snap.len as usize).min(10);
            out[..n].copy_from_slice(&snap.entries[..n]);
            return n;
        }
        let shard = self.hot_shards[agent_id as usize % self.opts.num_lanes]
            .read()
            .unwrap();
        if let Some(c) = shard.decay_crystals.get(&agent_id) {
            let top = c.top_k();
            let n = top.len().min(10);
            out[..n].copy_from_slice(&top[..n]);
            n
        } else {
            0
        }
    }

    /// A3: Returns the top-`k` most important decaying memories for `agent_id` in `O(1)`.
    pub fn top_important(&self, agent_id: u32, k: usize) -> Vec<DecayTopKEntry> {
        let mut buf = [DecayTopKEntry::EMPTY; 10];
        let n = self.top_important_into(agent_id, &mut buf).min(k);
        buf[..n].to_vec()
    }

    /// A2: Zero-allocation stack-buffer read of the `<= 10` most recent memories for `agent_id`.
    #[inline]
    pub fn recent_for_agent_into(&self, agent_id: u32, out: &mut [TopKItem; 10]) -> usize {
        let prefix = format_agent_prefix(agent_id);
        let shard_idx = agent_id as usize % self.opts.num_lanes;
        self.wal.with_shard(shard_idx, |st| {
            st.crystals
                .get(&prefix)
                .and_then(|c| c.top_recent.as_deref())
                .map_or(0, |tr| {
                    let top = tr.top_k();
                    let n = top.len().min(10);
                    out[..n].copy_from_slice(&top[..n]);
                    n
                })
        })
    }

    /// A2: Returns the `k` most recent memories for `agent_id` in `O(1)` from the
    /// shard-local `CrystalRegistry` under `RwLock::read` (zero cross-lane contention).
    pub fn recent_for_agent(&self, agent_id: u32, k: usize) -> Vec<TopKItem> {
        let prefix = format_agent_prefix(agent_id);
        let shard_idx = agent_id as usize % self.opts.num_lanes;
        self.wal.with_shard(shard_idx, |st| {
            st.crystals
                .get(&prefix)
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
        let mut combined_syn = aux.syndrome.clone();
        let mut total_seq = 0u64;
        for s in &self.hot_shards {
            let guard = s.read().unwrap();
            combined_syn = combined_syn.diff_sketch(&guard.syndrome);
            total_seq += guard.seq;
        }
        let live_keys = self.wal.total_live_count();
        EngineSnapshot {
            stamp: HlcStamp::new(total_seq, 0),
            lthash: lt,
            syndrome: combined_syn,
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

            // 1. Snapshot TRUE pre-compaction input state BEFORE compaction mutates anything:
            //    - `in_ordered_lt`: incrementally maintained running LtHash of ordered keys
            //    - `in_cold_lt`: logical LtHash of live ValueManifold records before cold rANS
            //    - `pre_block_crcs`: per-record CRC32C of pre-compaction ordered_map records
            let in_ordered_lt = aux.live_ordered_lthash.clone();
            let in_cold_lt = self.wal.compute_logical_lthash(self.opts.lang_codec.as_ref());
            let mut pre_block_crcs = Vec::with_capacity(aux.ordered_map.len());
            for (k, v) in &aux.ordered_map {
                let mut rec = Vec::with_capacity(k.len() + v.len());
                rec.extend_from_slice(k);
                rec.extend_from_slice(v);
                pre_block_crcs.push((fast_crc32(&rec), rec.len()));
            }

            // 2. Run cold-tier rANS + dedup compaction and rebuild 1D Optimal Transport.
            let cold_compressed = if self.opts.compression_policy
                == CompressionPolicy::HotRawColdRans
                && (self.opts.lang_codec.is_some() || self.opts.enable_dedup)
            {
                let dedup_opt = if self.opts.enable_dedup {
                    Some(&mut aux.dedup)
                } else {
                    None
                };
                self.wal
                    .compact_cold_records(self.opts.lang_codec.as_ref(), dedup_opt)
                    .unwrap_or(0)
            } else {
                0
            };
            let rebased = aux.dedup.compact_and_rebase();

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

            // 3. Independently compute post-compaction output LtHash & combined CRC32C,
            //    and verify `in_ordered_lt + in_cold_lt == out_ordered_lt + out_cold_lt`
            //    plus `CRC32C-combine(pre_block_crcs) == CRC32C(post_compaction_output)`.
            let mut out_ordered_lt = LtHash::zero();
            let mut concat_bytes = Vec::new();
            for (k, v) in &aux.ordered_keys {
                out_ordered_lt.insert_kv(k, v);
                concat_bytes.extend_from_slice(k);
                concat_bytes.extend_from_slice(v);
            }
            let out_cold_lt = self.wal.compute_logical_lthash(self.opts.lang_codec.as_ref());
            let total_out_lt = out_ordered_lt.add(&out_cold_lt);
            let actual_out_crc = fast_crc32(&concat_bytes);
            let zero = LtHash::zero();

            let proof_res = CompactionProof::verify(
                &in_ordered_lt,
                &in_cold_lt,
                &zero,
                &total_out_lt,
                &pre_block_crcs,
                actual_out_crc,
            );
            let (lthash_verified, crc_combine_verified) = match proof_res {
                Ok(()) => (true, true),
                Err(crate::integrity::CompactionFault::LogicalSetLtHashMismatch) => (false, true),
                Err(crate::integrity::CompactionFault::ByteStreamCrcMismatch { .. }) => {
                    (true, false)
                }
            };
            aux.last_verified_lthash = total_out_lt;
            aux.governor.step([-0.2, -0.3, -0.5]);

            CompactReport {
                transport_keys_indexed: aux.ordered_keys.len(),
                cold_compressed_records: cold_compressed,
                dedup_rebased_records: rebased,
                lthash_verified,
                crc_combine_verified,
            }
        });
        report
    }

    /// Returns A6 `DedupManifold` statistics (measured WA, exact/near-dup hit rates).
    pub fn dedup_stats(&self) -> crate::manifold::DedupStats {
        self.aux.lock().unwrap().dedup.stats()
    }

    /// Phase V3 — Stores a cognitive agent memory through the Light-Cone WAL + `GF(2^8)` parity
    /// and indexes it online across:
    /// - **V1 TurboQuant + QJL** (`3 b/dim` unbiased vector search)
    /// - **V2.1 Seismic** (SIGIR '24 sparse BM25 over B5 Elias-Fano)
    /// - **V2.2 HippoRAG-2** (ICML '25 sparse Personalized PageRank entity graph)
    /// - **Tropical Multi-`λ` Decay** + **`fact_key` Knowledge-Update Superseding**
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_cognitive(
        &self,
        agent_id: u32,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        self.put_memory_bitemporal(
            agent_id, text, embedding, entities, lambda, s0, t0, fact_key, Bitemporal::point(t0),
        )
    }

    /// Bitemporal cognitive write: `bt.valid_from..bt.valid_to` is when the fact holds in the
    /// world, `bt.tx_time` is when it was learned. Versions sharing a `fact_key` form a chain that
    /// [`Self::search_cognitive_time_travel`] can query at any (valid time, transaction time).
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_bitemporal(
        &self,
        agent_id: u32,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        if bt.valid_from.is_nan()
            || bt.valid_to.is_nan()
            || bt.tx_time.is_nan()
            || bt.valid_from > bt.valid_to
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid bitemporal interval",
            ));
        }
        // Validate BOTH the text record and the cognitive sidecar record BEFORE mutating state.
        let prefix = format_agent_prefix(agent_id);
        WalRecord::validate_slices(
            Some((s0.to_bits(), t0.to_bits())),
            &prefix,
            &[0u8; 21],
            Some(b"mem"),
            text.as_bytes(),
        )?;
        let cog_encoded_len = 4usize
            .saturating_add(4)
            .saturating_add(16)
            .saturating_add(24)
            .saturating_add(1)
            .saturating_add(2)
            .saturating_add(fact_key.map_or(0, str::len))
            .saturating_add(2)
            .saturating_add(
                entities
                    .iter()
                    .fold(0usize, |acc, e| acc.saturating_add(2).saturating_add(e.len())),
            )
            .saturating_add(2)
            .saturating_add(embedding.len().saturating_mul(4))
            .saturating_add(24);
        let dummy_wal_key = CognitiveRecord::wal_key(agent_id, MemoryId::from_le_bytes([0u8; 16]));
        let cog_wal_len = 44usize
            .saturating_add(b"kv:".len())
            .saturating_add(dummy_wal_key.len())
            .saturating_add(cog_encoded_len);
        if cog_wal_len > MAX_RECORD_BYTES || embedding.len() > u16::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "cognitive record ({cog_wal_len} bytes, {} dims) exceeds WAL/wire limits",
                    embedding.len()
                ),
            ));
        }
        let (mem_id, _tok1) = self.put_new(agent_id, s0, t0, text.as_bytes())?;
        let lane = (agent_id as usize) % self.opts.num_lanes;
        let rec = CognitiveRecord {
            agent_id,
            memory_id: mem_id,
            lambda,
            s0,
            t0,
            fact_key: fact_key.map(|s| s.to_string()),
            entities: entities.iter().map(|s| s.to_string()).collect(),
            embedding: embedding.to_vec(),
            bitemporal: bt,
        };
        let wal_key = CognitiveRecord::wal_key(agent_id, mem_id);
        let payload = rec.encode();
        let tok2 = self.put_key(lane as u16, &wal_key, &payload)?;

        let mut cog = self.cognitive.write().unwrap();
        cog.entry(agent_id).or_default().insert_bitemporal(
            mem_id, text, embedding, entities, lambda, s0, t0, fact_key, bt,
        );
        Ok((mem_id, tok2))
    }

    /// Phase V3 — Hybrid cognitive search fusing TurboQuant+QJL (semantic) + Seismic (lexical)
    /// + HippoRAG-2 PPR (multi-hop) + heterogeneous exponential decay + `fact_key` superseding
    /// + calibrated score-floor abstention.
    pub fn search_cognitive(
        &self,
        agent_id: u32,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
    ) -> Vec<CognitiveHit> {
        let cog = self.cognitive.read().unwrap();
        match cog.get(&agent_id) {
            Some(idx) => idx.search(query_text, query_embedding, now_t, k, weights),
            None => Vec::new(),
        }
    }

    /// Cognitive search seen through a bitemporal lens: only memories valid at `tt.as_of_valid`
    /// (or overlapping `tt.valid_between`) and recorded by `tt.as_of_tx` participate, and fact
    /// versions are resolved as they stood at that point.
    #[allow(clippy::too_many_arguments)]
    pub fn search_cognitive_time_travel(
        &self,
        agent_id: u32,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        tt: TimeTravel,
    ) -> Vec<CognitiveHit> {
        let cog = self.cognitive.read().unwrap();
        match cog.get(&agent_id) {
            Some(idx) => idx.search_time_travel(query_text, query_embedding, now_t, k, weights, tt),
            None => Vec::new(),
        }
    }

    /// Compresses Seismic posting lists into B5 Elias-Fano and tightens block-max upper bounds.
    pub fn seal_cognitive_index(&self, agent_id: u32) {
        let mut cog = self.cognitive.write().unwrap();
        if let Some(idx) = cog.get_mut(&agent_id) {
            idx.seal();
        }
    }

    /// Records a gated kernel online feedback receipt for `agent_id` from cited vs. ignored
    /// memory IDs, adapting subsequent semantic queries with zero index rebuilds.
    pub fn record_cognitive_feedback(
        &self,
        agent_id: u32,
        receipt_id: u64,
        query_embedding: &[f32],
        cited_ids: &[MemoryId],
        ignored_ids: &[MemoryId],
    ) -> bool {
        let mut cog = self.cognitive.write().unwrap();
        cog.entry(agent_id)
            .or_default()
            .record_feedback(receipt_id, query_embedding, cited_ids, ignored_ids)
    }

    /// Sets (or clears when empty) the static model-keyed query offset `b_0` for `agent_id`.
    pub fn set_cognitive_static_offset(&self, agent_id: u32, offset: Vec<f32>) {
        let mut cog = self.cognitive.write().unwrap();
        cog.entry(agent_id)
            .or_default()
            .set_static_query_offset(offset);
    }

    /// Stores a cognitive memory through the Light-Cone WAL and attaches session-burst,
    /// external-boundary, typed-entity, and speaker context metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_cognitive_with_context(
        &self,
        agent_id: u32,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        channel: &str,
        kind: &str,
        is_external: bool,
        typed_entities: HashMap<String, Vec<String>>,
        speakers: Vec<String>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        let (mem_id, tok) = self.put_memory_cognitive(
            agent_id, text, embedding, entities, lambda, s0, t0, fact_key,
        )?;
        let mut cog = self.cognitive.write().unwrap();
        if let Some(idx) = cog.get_mut(&agent_id) {
            idx.attach_context(mem_id, channel, kind, is_external, typed_entities, speakers);
        }
        Ok((mem_id, tok))
    }

    /// Session-aware hybrid cognitive search combining chunk-level hybrid retrieval,
    /// timestamp-gap session bursts, external-boundary partitioning, and typed budgeted max-coverage.
    #[allow(clippy::too_many_arguments)]
    pub fn search_cognitive_sessions(
        &self,
        agent_id: u32,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        coverage_cfg: &TypedCoverageConfig,
        allow_external: bool,
        gap_secs: f64,
    ) -> Vec<CognitiveHit> {
        let cog = self.cognitive.read().unwrap();
        match cog.get(&agent_id) {
            Some(idx) => idx.search_session_hybrid(
                query_text,
                query_embedding,
                now_t,
                k,
                weights,
                coverage_cfg,
                allow_external,
                gap_secs,
            ),
            None => Vec::new(),
        }
    }

    /// Configures the workspace [`ConstraintSchema`] for Stage-2 (`OOD-B`) anchor-then-verify
    /// abstention on `agent_id`.
    pub fn set_cognitive_constraint_schema(&self, agent_id: u32, schema: ConstraintSchema) {
        let mut cog = self.cognitive.write().unwrap();
        cog.entry(agent_id)
            .or_default()
            .set_constraint_schema(schema);
    }

    /// Two-stage calibrated abstention cognitive search (`OOD-A` cosine threshold +
    /// `OOD-B` typed anchor-then-verify constraint verification).
    #[allow(clippy::too_many_arguments)]
    pub fn search_cognitive_with_abstention(
        &self,
        agent_id: u32,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        cosine_threshold: f32,
    ) -> CognitiveSearchOutcome {
        let cog = self.cognitive.read().unwrap();
        match cog.get(&agent_id) {
            Some(idx) => idx.search_with_abstention(
                query_text,
                query_embedding,
                now_t,
                k,
                weights,
                cosine_threshold,
            ),
            None => {
                let decision = if 0.0 < cosine_threshold {
                    AbstentionDecision::Abstain(Reason::LowSemanticSimilarity)
                } else {
                    AbstentionDecision::Answer
                };
                CognitiveSearchOutcome {
                    hits: Vec::new(),
                    max_cosine: 0.0,
                    decision,
                    verification: None,
                }
            }
        }
    }

    /// Stores a cognitive memory through the Light-Cone WAL (`put_memory_bitemporal`) and
    /// additionally indexes it in the agent's opt-in Lorentz-Hyperbolic hierarchy index.
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_cognitive_hyperbolic(
        &self,
        agent_id: u32,
        text: &str,
        tangent_embedding: &[f32],
        abstraction_radius: Option<f32>,
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        let (mem_id, tok) = self.put_memory_bitemporal(
            agent_id,
            text,
            tangent_embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            bt,
        )?;
        let mut cog = self.cognitive.write().unwrap();
        if let Some(idx) = cog.get_mut(&agent_id) {
            idx.attach_hyperbolic(mem_id, tangent_embedding, abstraction_radius);
        }
        Ok((mem_id, tok))
    }

    /// Searches the agent's opt-in Lorentz-Hyperbolic hierarchy index, supporting both full
    /// geodesic nearest-neighbor recall and abstraction-band radius zooming (`min_radius..max_radius`).
    #[allow(clippy::too_many_arguments)]
    pub fn search_cognitive_hyperbolic(
        &self,
        agent_id: u32,
        query_tangent: &[f32],
        query_radius: Option<f32>,
        min_radius: Option<f32>,
        max_radius: Option<f32>,
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<CognitiveHyperbolicHit> {
        let cog = self.cognitive.read().unwrap();
        match cog.get(&agent_id) {
            Some(idx) => idx.search_hyperbolic(
                query_tangent,
                query_radius,
                min_radius,
                max_radius,
                k,
                rerank_candidates,
            ),
            None => Vec::new(),
        }
    }
}

#[inline]
fn format_agent_prefix(agent_id: u32) -> [u8; 10] {
    let mut buf = *b"ag:000000:";
    let mut n = agent_id % 1_000_000;
    for i in (3..9).rev() {
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    buf
}

#[inline]
fn format_agent_key(prefix: &[u8; 10], seq: u64) -> [u8; 21] {
    let mut buf = [b'0'; 21];
    buf[..10].copy_from_slice(prefix);
    buf[10] = b'm';
    let mut n = seq;
    for i in (11..21).rev() {
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    buf
}

fn parse_agent_id(key: &[u8]) -> Option<u32> {
    let s = std::str::from_utf8(key).ok()?;
    let rest = s.strip_prefix("ag:")?;
    let colon = rest.find(':')?;
    rest[..colon].parse::<u32>().ok()
}

fn parse_agent_seq(key: &[u8]) -> Option<u64> {
    let s = std::str::from_utf8(key).ok()?;
    let rest = s.strip_prefix("ag:")?;
    let colon = rest.find(':')?;
    let tail = rest[colon + 1..].strip_prefix('m')?;
    tail.parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::Duration;

    use super::{KibanOmega, KibanOmegaOptions};
    use crate::algebra::JoinSemilattice;
    use crate::cognitive::HybridWeights;
    use crate::integrity::LtHash;
    use crate::manifold::MemoryId;
    use crate::retrieval::{AbstentionDecision, ConstraintSchema, Reason, TypedCoverageConfig};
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

    /// Verifies `CompressionPolicy::HotRawColdRans`:
    /// 1. Hot writes are stored raw (`is_compressed == false`) and read back with zero rANS decode.
    /// 2. `compact()` compresses cold records with A5 `LangCodec` in-place + compacts on-disk WAL.
    /// 3. Subsequent hot writes append raw into the same engine (mixed cold-compressed + hot-raw).
    /// 4. Closing and reopening recovers 100% of both cold-compressed and hot-raw records bit-exact.
    #[test]
    fn mixed_hot_raw_and_cold_rans_compact_and_reopen() {
        use super::CompressionPolicy;
        use crate::compress::LangCodec;

        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_hot_cold_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let corpus: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                format!(
                    "Agent memory observation #{i}: the user prefers Rust storage engines with \
                     zero-copy reads, deterministic crash proofs, and sub-microsecond crystal queries."
                )
                .into_bytes()
            })
            .collect();
        let codec = LangCodec::train(corpus.iter().map(Vec::as_slice));

        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(5),
            arena_capacity: 256 * 1024,
            enable_dedup: true,
            lang_codec: Some(codec),
            compression_policy: CompressionPolicy::HotRawColdRans,
            ..KibanOmegaOptions::default()
        };

        let mut expected = Vec::new();
        {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            // Batch 1: hot-raw writes
            for (i, msg) in corpus.iter().enumerate() {
                let (id, _) = db
                    .put_new((i % 8) as u32, 1.0 + i as f64, 1_700_000_000.0 + i as f64, msg)
                    .unwrap();
                assert_eq!(db.get_id(id).unwrap().as_deref(), Some(msg.as_slice()));
                expected.push((id, msg.clone()));
            }
            // Verify batch 1 is stored uncompressed before compact()
            let was_comp = db
                .wal()
                .with_id_shard(expected[0].0, |st| {
                    st.manifold.get_with_flags(expected[0].0).unwrap().unwrap().1
                });
            assert!(!was_comp, "hot write must be raw before compact()");

            // Compact cold records to rANS + shrink on-disk WAL
            let rep = db.compact();
            assert!(rep.cold_compressed_records > 0, "compact() must compress cold records");
            assert!(rep.lthash_verified && rep.crc_combine_verified);

            // Batch 1 is now cold-compressed in place, still readable bit-exact
            let now_comp = db
                .wal()
                .with_id_shard(expected[0].0, |st| {
                    st.manifold.get_with_flags(expected[0].0).unwrap().unwrap().1
                });
            assert!(now_comp, "cold record must be flagged compressed after compact()");
            for (id, msg) in &expected {
                assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(msg.as_slice()));
            }

            // Batch 2: new hot-raw writes appended AFTER compact() (mixed hot-raw + cold-compressed!)
            for i in 0..32usize {
                let msg = format!(
                    "Post-compact hot memory #{i}: freshly written raw value appended after cold rANS compaction."
                )
                .into_bytes();
                let (id, _) = db
                    .put_new((i % 8) as u32, 100.0 + i as f64, 1_700_001_000.0 + i as f64, &msg)
                    .unwrap();
                let hot_comp = db
                    .wal()
                    .with_id_shard(id, |st| st.manifold.get_with_flags(id).unwrap().unwrap().1);
                assert!(!hot_comp, "post-compact hot write must remain raw");
                assert_eq!(db.get_id(id).unwrap().as_deref(), Some(msg.as_slice()));
                expected.push((id, msg));
            }
            db.sync_all().unwrap();
        }

        // Reopen from disk and verify 100% of mixed cold-compressed + hot-raw records!
        {
            let db = KibanOmega::open(&dir, opts).unwrap();
            for (id, msg) in &expected {
                assert_eq!(
                    db.get_id(*id).unwrap().as_deref(),
                    Some(msg.as_slice()),
                    "reopen mismatch for {id:?}"
                );
            }
            assert!(!db.top_important(0, 10).is_empty());
            assert!(!db.recent_for_agent(0, 10).is_empty());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 8-thread concurrent sharded stress test:
    /// Spawns 8 OS threads executing concurrent `put_new`, `get_id`, `recent_for_agent`,
    /// and `top_important` across disjoint agent sets, syncs, closes, and verifies 100%
    /// bit-exact recovery on reopen with zero data races.
    #[test]
    fn concurrent_8_threads_sharded_consistency_and_reopen() {
        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_8t_stress_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let opts = KibanOmegaOptions {
            num_lanes: 8,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(2),
            arena_capacity: 512 * 1024,
            ..KibanOmegaOptions::default()
        };

        let all_written: Vec<(MemoryId, Vec<u8>)> = {
            let db = Arc::new(KibanOmega::open(&dir, opts.clone()).unwrap());
            let mut handles = Vec::new();
            for tid in 0..8u32 {
                let db_c = Arc::clone(&db);
                handles.push(std::thread::spawn(move || {
                    let mut mine: Vec<(MemoryId, Vec<u8>)> = Vec::with_capacity(200);
                    let mut causal = CausalTokenVec::bottom();
                    for step in 0..200u32 {
                        let agent = tid + (step % 8) * 8; // maps deterministically to shard `tid`
                        let val = format!("t{tid}_step{step}_agent{agent}_payload_data").into_bytes();
                        let (id, tok) = db_c
                            .put_new(agent, 1.0 + step as f64, 1000.0 + step as f64, &val)
                            .unwrap();
                        causal.record_token(tok);
                        assert_eq!(db_c.get_id(id).unwrap().as_deref(), Some(val.as_slice()));
                        assert!(!db_c.recent_for_agent(agent, 10).is_empty());
                        assert!(!db_c.top_important(agent, 10).is_empty());
                        mine.push((id, val));
                    }
                    let (ok, _) = db_c.output_gate(&causal, || true);
                    assert!(ok);
                    mine
                }));
            }
            let mut combined = Vec::with_capacity(1600);
            for h in handles {
                combined.extend(h.join().unwrap());
            }
            db.sync_all().unwrap();
            combined
        };

        // Reopen and verify all 1,600 concurrently written records bit-exact!
        {
            let db = KibanOmega::open(&dir, opts).unwrap();
            for (id, expected) in &all_written {
                assert_eq!(
                    db.get_id(*id).unwrap().as_deref(),
                    Some(expected.as_slice()),
                    "8-thread reopen mismatch for {id:?}"
                );
            }
            for agent in 0..64u32 {
                assert_eq!(db.recent_for_agent(agent, 10).len(), 10);
                assert_eq!(db.top_important(agent, 10).len(), 10);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Full public-API reopen equivalence test (regression for Bugs #1 & #2):
    /// Writes mixed `put_key` + `put_new` (with distinct `s0`, `t0`, `agent_id`, values),
    /// snapshots every public read field (`get_key`, `get_id`, `top_important` checking
    /// exact `s0.to_bits()`, `t0.to_bits()`, `rank`, `locator`, and `recent_for_agent`),
    /// syncs, drops, reopens, and asserts 100% field-for-field equality — then runs
    /// `compact()`, drops, reopens again, and asserts 100% equality a second time.
    #[test]
    fn reopen_preserves_every_public_read_field() {
        use super::CompressionPolicy;
        use crate::compress::LangCodec;

        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_reopen_equiv_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let corpus: Vec<Vec<u8>> = (0..32)
            .map(|i| {
                format!(
                    "Observation #{i}: agent memory payload verifying exact reopen fidelity across put_key, put_new, and compact()."
                )
                .into_bytes()
            })
            .collect();
        let codec = LangCodec::train(corpus.iter().map(Vec::as_slice));
        let opts = KibanOmegaOptions {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(5),
            arena_capacity: 256 * 1024,
            enable_dedup: true,
            lang_codec: Some(codec),
            compression_policy: CompressionPolicy::HotRawColdRans,
            ..KibanOmegaOptions::default()
        };

        let kv_pairs: Vec<(&[u8], &[u8])> = vec![
            (b"hello", b"world"),
            (b"agent:config:model", b"claude-opus"),
            (b"agent:config:temp", b"0.0"),
            (b"hello", b"world_overwritten"),
        ];

        let mut minted: Vec<(MemoryId, Vec<u8>)> = Vec::new();
        let (snap_top_0, snap_top_3, snap_rec_0, snap_rec_3);
        {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            for (i, &(k, v)) in kv_pairs.iter().enumerate() {
                db.put_key((i % 4) as u16, k, v).unwrap();
            }
            for i in 0..24u32 {
                let agent = if i % 2 == 0 { 0 } else { 3 };
                let s0 = 1.25 + (i as f64) * 3.75;
                let t0 = 1_700_000_000.5 + (i as f64) * 123.25;
                let val = corpus[i as usize].clone();
                let (id, _) = db.put_new(agent, s0, t0, &val).unwrap();
                minted.push((id, val));
            }
            db.sync_all().unwrap();

            assert_eq!(db.get_key(b"hello").as_deref(), Some(b"world_overwritten".as_slice()));
            assert_eq!(
                db.get_key(b"agent:config:model").as_deref(),
                Some(b"claude-opus".as_slice())
            );
            snap_top_0 = db.top_important(0, 10);
            snap_top_3 = db.top_important(3, 10);
            snap_rec_0 = db.recent_for_agent(0, 10);
            snap_rec_3 = db.recent_for_agent(3, 10);
            assert_eq!(snap_top_0.len(), 10);
            assert_eq!(snap_top_3.len(), 10);
        }

        // Reopen #1 (pre-compact) + assert 100% field-for-field equality, then compact()!
        {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            assert_eq!(db.get_key(b"hello").as_deref(), Some(b"world_overwritten".as_slice()));
            assert_eq!(
                db.get_key(b"agent:config:model").as_deref(),
                Some(b"claude-opus".as_slice())
            );
            assert_eq!(db.get_key(b"agent:config:temp").as_deref(), Some(b"0.0".as_slice()));

            for (id, val) in &minted {
                assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(val.as_slice()));
            }

            let got_top_0 = db.top_important(0, 10);
            let got_top_3 = db.top_important(3, 10);
            assert_eq!(got_top_0.len(), snap_top_0.len());
            for (a, b) in got_top_0.iter().zip(snap_top_0.iter()) {
                assert_eq!(a.rank, b.rank);
                assert_eq!(a.s0.to_bits(), b.s0.to_bits(), "s0 corrupted on reopen");
                assert_eq!(a.t0.to_bits(), b.t0.to_bits(), "t0 corrupted on reopen");
                assert_eq!(a.locator, b.locator);
            }
            for (a, b) in got_top_3.iter().zip(snap_top_3.iter()) {
                assert_eq!(a.rank, b.rank);
                assert_eq!(a.s0.to_bits(), b.s0.to_bits(), "s0 corrupted on reopen");
                assert_eq!(a.t0.to_bits(), b.t0.to_bits(), "t0 corrupted on reopen");
                assert_eq!(a.locator, b.locator);
            }
            assert_eq!(db.recent_for_agent(0, 10), snap_rec_0);
            assert_eq!(db.recent_for_agent(3, 10), snap_rec_3);

            // Compact cold tier + verify real CompactionProof
            let rep = db.compact();
            assert!(rep.lthash_verified && rep.crc_combine_verified);
            assert!(rep.cold_compressed_records > 0);
        }

        // Reopen #2 (post-compact!) + assert 100% field-for-field equality again!
        {
            let db = KibanOmega::open(&dir, opts).unwrap();
            assert_eq!(db.get_key(b"hello").as_deref(), Some(b"world_overwritten".as_slice()));
            assert_eq!(
                db.get_key(b"agent:config:model").as_deref(),
                Some(b"claude-opus".as_slice())
            );
            assert_eq!(db.get_key(b"agent:config:temp").as_deref(), Some(b"0.0".as_slice()));

            for (id, val) in &minted {
                assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(val.as_slice()));
            }
            let got_top_0 = db.top_important(0, 10);
            for (a, b) in got_top_0.iter().zip(snap_top_0.iter()) {
                assert_eq!(a.rank, b.rank);
                assert_eq!(a.s0.to_bits(), b.s0.to_bits(), "s0 corrupted post-compact reopen");
                assert_eq!(a.t0.to_bits(), b.t0.to_bits(), "t0 corrupted post-compact reopen");
                assert_eq!(a.locator, b.locator);
            }
            assert_eq!(db.recent_for_agent(0, 10), snap_rec_0);
            assert_eq!(db.recent_for_agent(3, 10), snap_rec_3);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Non-tautological `CompactionProof::verify` fault-injection test (regression for Bug #3):
    /// Flips 1 bit in an ordered record before `compact()` and proves `lthash_verified == false`.
    #[test]
    fn compaction_proof_detects_single_bit_corruption() {
        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        db.put_key(0, b"k1", b"alpha_payload").unwrap();
        db.put_key(1, b"k2", b"beta_payload").unwrap();
        db.sync_all().unwrap();

        // Clean compaction must pass both LtHash and CRC32C-combine proofs.
        let clean = db.compact();
        assert!(clean.lthash_verified && clean.crc_combine_verified);

        // Inject a 1-bit silent corruption into `ordered_map` without updating `live_ordered_lthash`.
        {
            let mut aux = db.aux.lock().unwrap();
            let v = aux.ordered_map.get_mut(b"k1".as_slice()).unwrap();
            v[0] ^= 0x01;
        }
        let corrupted = db.compact();
        assert!(
            !corrupted.lthash_verified,
            "CompactionProof MUST reject single-bit corruption in ordered_map"
        );
    }

    /// Multi-crash (`write → crash → reopen → write → crash → reopen → write`) regression test
    /// (regression for Bug #4): verifies strictly monotonic LSNs, epochs, arena IDs, and
    /// zero `MemoryId` collisions across 3 consecutive crash/reopen generations.
    #[test]
    fn multi_crash_monotonic_lsn_arena_and_memory_id() {
        use std::collections::HashSet;

        let num_lanes = 2usize;
        let opts = KibanOmegaOptions {
            num_lanes,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 64 * 1024,
            ..KibanOmegaOptions::default()
        };

        let mut backend = Arc::new(SimBackend::new(num_lanes));
        let mut seen_ids: HashSet<MemoryId> = HashSet::new();
        let mut committed_all: Vec<(MemoryId, Vec<u8>)> = Vec::new();
        let mut prev_max_lsn = [0u64; 2];
        let mut prev_max_epoch = 0u32;

        for epoch_gen in 0..3u64 {
            let db = KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap();
            let mut gen_max_lsn = prev_max_lsn;
            let mut gen_max_epoch = prev_max_epoch;

            for step in 0..6u32 {
                let agent = step % 2;
                let val = format!("gen{epoch_gen}_step{step}_committed").into_bytes();
                let (id, tok) = db
                    .put_new(
                        agent,
                        5.0 + step as f64,
                        100.0 * (epoch_gen as f64 + 1.0) + step as f64,
                        &val,
                    )
                    .unwrap();
                db.wal().flush_and_sync_lane(tok.lane_id).unwrap();

                assert!(
                    seen_ids.insert(id),
                    "gen {epoch_gen}: MemoryId collision with earlier crash generation: {id:?}"
                );
                if epoch_gen > 0 {
                    assert!(
                        tok.lsn > prev_max_lsn[tok.lane_id as usize],
                        "gen {epoch_gen}: LSN {} did not strictly advance past {}",
                        tok.lsn,
                        prev_max_lsn[tok.lane_id as usize]
                    );
                    assert!(
                        id.epoch() > prev_max_epoch,
                        "gen {epoch_gen}: MemoryId epoch {} did not strictly advance past {}",
                        id.epoch(),
                        prev_max_epoch
                    );
                }
                gen_max_lsn[tok.lane_id as usize] = gen_max_lsn[tok.lane_id as usize].max(tok.lsn);
                gen_max_epoch = gen_max_epoch.max(id.epoch());
                committed_all.push((id, val));
            }

            // Also append an UNSYNCED write that will be lost in the simulated crash!
            let _ = db
                .put_new(
                    0,
                    1.0,
                    9999.0,
                    format!("gen{epoch_gen}_unsynced_dropped").as_bytes(),
                )
                .unwrap();

            prev_max_lsn = gen_max_lsn;
            prev_max_epoch = gen_max_epoch;

            // Simulate power loss dropping unsynced page-cache frames!
            backend = Arc::new(backend.crash_and_reboot(0xC4A5_0000 + epoch_gen));
        }

        // Final reopen: verify 100% of committed records across all 3 crash generations!
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        for (id, expected) in &committed_all {
            assert_eq!(
                db.get_id(*id).unwrap().as_deref(),
                Some(expected.as_slice()),
                "committed record lost across multi-crash reopen: {id:?}"
            );
        }
    }

    /// Superblock `num_lanes` validation test: reopening a real-file database with
    /// a different `num_lanes` must return `io::ErrorKind::InvalidInput`, never panic.
    #[test]
    fn reopen_with_mismatched_num_lanes_returns_error() {
        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_superblock_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let opts4 = KibanOmegaOptions {
                num_lanes: 4,
                ..KibanOmegaOptions::default()
            };
            let db = KibanOmega::open(&dir, opts4).unwrap();
            db.put_new(1, 5.0, 100.0, b"hello").unwrap();
            db.sync_all().unwrap();
        }
        let opts8 = KibanOmegaOptions {
            num_lanes: 8,
            ..KibanOmegaOptions::default()
        };
        let err = match KibanOmega::open(&dir, opts8) {
            Ok(_) => panic!("expected InvalidInput on mismatched num_lanes"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bitemporal_version_chain_survives_crash_and_reopen() {
        use crate::cognitive::{Bitemporal, HybridWeights, TimeTravel};

        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions { num_lanes: 2, ..KibanOmegaOptions::default() };
        let e = |i: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; 16];
            v[i] = 1.0;
            v
        };
        let bt = |vf: f64, tx: f64| Bitemporal { valid_from: vf, valid_to: f64::INFINITY, tx_time: tx };
        let ids = {
            let db = KibanOmega::open_with_backend(backend.clone(), opts.clone()).unwrap();
            let mut ids = Vec::new();
            for (text, vf, tx) in [("Alice is CEO", 100.0, 100.0), ("Bob is CEO", 200.0, 250.0), ("Carol is CEO", 150.0, 300.0)] {
                let (id, _) = db
                    .put_memory_bitemporal(3, text, &e(0), &["CEO"], 1e-9, 1.0, tx, Some("ceo"), bt(vf, tx))
                    .unwrap();
                ids.push(id);
            }
            assert!(db
                .put_memory_bitemporal(3, "bad", &e(0), &[], 1e-9, 1.0, 1.0, None, Bitemporal { valid_from: 5.0, valid_to: 4.0, tx_time: 1.0 })
                .is_err(), "inverted validity interval must be rejected");
            db.sync_all().unwrap();
            ids
        };
        let rebooted = Arc::new(backend.crash_and_reboot(0xB17E_4E00));
        let db = KibanOmega::open_with_backend(rebooted, opts).unwrap();
        let current = |tt: TimeTravel| -> Vec<MemoryId> {
            db.search_cognitive_time_travel(3, "CEO", &e(0), 1000.0, 10, HybridWeights::default(), tt)
                .into_iter()
                .filter(|h| !h.superseded)
                .map(|h| h.memory_id)
                .collect()
        };
        assert_eq!(current(TimeTravel::default()), vec![ids[1]], "now: Bob");
        let at = |v: f64, t: Option<f64>| TimeTravel { as_of_valid: Some(v), as_of_tx: t, ..Default::default() };
        assert_eq!(current(at(170.0, None)), vec![ids[2]], "valid 170, full knowledge: Carol");
        assert_eq!(current(at(170.0, Some(260.0))), vec![ids[0]], "valid 170 as known at tx 260: Alice");
        assert_eq!(current(at(220.0, Some(230.0))), vec![ids[0]], "valid 220 as known at tx 230: Alice");
    }

    #[test]
    fn cognitive_reopen_and_crash_preserves_multihop_supersede_temporal_and_abstention() {
        use crate::cognitive::HybridWeights;

        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };

        // Orthogonal 16-dim semantic basis vectors for deterministic testing
        let basis = |idx: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; 16];
            v[idx % 16] = 1.0;
            v
        };

        let (id_city_old, id_city_new, id_hop1, id_hop2) = {
            let db = KibanOmega::open_with_backend(backend.clone(), opts.clone()).unwrap();
            let (id_city_old, _) = db
                .put_memory_cognitive(
                    7,
                    "User currently lives in Tokyo near Shibuya.",
                    &basis(0),
                    &["Tokyo"],
                    1e-5,
                    10.0,
                    100.0,
                    Some("user:city"),
                )
                .unwrap();
            let (id_city_new, _) = db
                .put_memory_cognitive(
                    7,
                    "User relocated permanently to Zurich last week.",
                    &basis(0),
                    &["Zurich"],
                    1e-5,
                    10.0,
                    200.0,
                    Some("user:city"),
                )
                .unwrap();
            let (id_hop1, _) = db
                .put_memory_cognitive(
                    7,
                    "Alice leads engineering for Project Nebula.",
                    &basis(1),
                    &["Alice", "Project Nebula"],
                    1e-5,
                    5.0,
                    150.0,
                    None,
                )
                .unwrap();
            let (id_hop2, tok) = db
                .put_memory_cognitive(
                    7,
                    "Project Nebula deployed its primary cluster in Geneva.",
                    &basis(2),
                    &["Project Nebula", "Geneva"],
                    1e-5,
                    5.0,
                    160.0,
                    None,
                )
                .unwrap();
            let mut cv = CausalTokenVec::default();
            cv.record_token(tok);
            db.sync_all().unwrap();
            let _ = db.output_gate(&cv, || ());
            (id_city_old, id_city_new, id_hop1, id_hop2)
        };

        // Simulate abrupt power-loss crash and reopen from durable WAL frames
        let rebooted = Arc::new(backend.crash_and_reboot(0xC060_1234));
        let db = KibanOmega::open_with_backend(rebooted, opts).unwrap();

        // 1. Knowledge-update superseding: Zurich MUST outrank superseded Tokyo
        let city_hits = db.search_cognitive(
            7,
            "where does the user live city",
            &basis(0),
            250.0,
            5,
            HybridWeights::default(),
        );
        assert_eq!(city_hits[0].memory_id, id_city_new);
        assert!(!city_hits[0].superseded);
        let old_hit = city_hits
            .iter()
            .find(|h| h.memory_id == id_city_old)
            .expect("superseded fact still discoverable with penalty");
        assert!(old_hit.superseded);

        // 2. Multi-hop HippoRAG-2 PPR across reopen: querying "Alice" surfaces hop-2 Geneva
        let hop_hits = db.search_cognitive(
            7,
            "Alice",
            &basis(1),
            250.0,
            5,
            HybridWeights::default(),
        );
        assert_eq!(hop_hits[0].memory_id, id_hop1);
        assert!(
            hop_hits.iter().any(|h| h.memory_id == id_hop2),
            "2-hop memory must be recovered via PPR after crash/reopen: {hop_hits:?}"
        );

        // 3. Calibrated abstention: orthogonal out-of-domain query returns empty
        let w_abs = HybridWeights {
            abstention_threshold: 0.35,
            ..HybridWeights::default()
        };
        let abs_hits = db.search_cognitive(
            7,
            "quantum banana recipe mars",
            &basis(15),
            250.0,
            5,
            w_abs,
        );
        assert!(
            abs_hits.is_empty(),
            "out-of-domain query should abstain, got {abs_hits:?}"
        );
    }

    /// Regression test: `KibanOmega::open` must automatically `seal()` rebuilt cognitive
    /// indexes so 2-hop HippoRAG-2 PPR and Elias-Fano Seismic work immediately after reopen
    /// without requiring callers to invoke `seal_cognitive_index()` manually.
    #[test]
    fn reopen_auto_seals_cognitive_index_for_immediate_ppr_and_seismic() {
        use crate::cognitive::HybridWeights;

        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_cog_autoseal_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let emb_a = vec![1.0, 0.0, 0.0, 0.0];
        let emb_b = vec![0.0, 1.0, 0.0, 0.0];
        let id_hop2 = {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            db.put_memory_cognitive(
                9,
                "Elena leads research on Project Solaris.",
                &emb_a,
                &["Elena", "Project Solaris"],
                1e-6,
                5.0,
                100.0,
                None,
            )
            .unwrap();
            let (id2, _) = db
                .put_memory_cognitive(
                    9,
                    "Project Solaris runs its telescope array in Atacama.",
                    &emb_b,
                    &["Project Solaris", "Atacama"],
                    1e-6,
                    5.0,
                    110.0,
                    None,
                )
                .unwrap();
            db.sync_all().unwrap();
            id2
        };

        // Reopen from disk and search immediately WITHOUT calling seal_cognitive_index()
        let db2 = KibanOmega::open(&dir, opts).unwrap();
        let hits = db2.search_cognitive(9, "Elena", &emb_a, 120.0, 5, HybridWeights::default());
        assert!(
            hits.iter().any(|h| h.memory_id == id_hop2),
            "2-hop memory must be immediately retrievable after reopen without manual seal: {hits:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression test: 1,536-dim (6,144 B) and 3,072-dim (12,288 B) cognitive embeddings
    /// and multi-kilobyte raw values persist via multi-frame WAL continuation chunks,
    /// survive reopen bit-exact, support immediate cognitive search, heal torn chunks via
    /// GF(2^8) parity, and recover atomically (all-or-nothing) on truncated large-record tails.
    #[test]
    fn large_1536_and_3072_dim_embeddings_persist_and_reopen_atomically() {
        use crate::cognitive::HybridWeights;

        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_large_emb_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let opts = KibanOmegaOptions {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(5),
            arena_capacity: 512 * 1024,
            ..KibanOmegaOptions::default()
        };

        let make_emb = |dims: usize, hot_idx: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; dims];
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = ((i % 17) as f32) * 0.001;
            }
            v[hot_idx] = 10.0;
            v
        };
        let emb_1536_a = make_emb(1536, 42);
        let emb_1536_b = make_emb(1536, 999);
        let emb_3072_a = make_emb(3072, 123);
        let emb_3072_b = make_emb(3072, 2500);
        let large_blob: Vec<u8> = (0..32_768usize).map(|i| (i.wrapping_mul(31) & 0xFF) as u8).collect();

        let (id_1536_a, id_3072_a, id_blob) = {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            let mut causal = CausalTokenVec::bottom();

            let (id_1536_a, t1) = db
                .put_memory_cognitive(
                    1,
                    "OpenAI text-embedding-3-small 1536-dim architecture note for vector indexing.",
                    &emb_1536_a,
                    &["VectorIndex", "OpenAI"],
                    1e-6,
                    10.0,
                    100.0,
                    None,
                )
                .unwrap();
            causal.record_token(t1);
            let (_, t2) = db
                .put_memory_cognitive(
                    1,
                    "Unrelated gardening memo about tomatoes and basil.",
                    &emb_1536_b,
                    &["Garden"],
                    1e-6,
                    5.0,
                    101.0,
                    None,
                )
                .unwrap();
            causal.record_token(t2);

            let (id_3072_a, t3) = db
                .put_memory_cognitive(
                    2,
                    "OpenAI text-embedding-3-large 3072-dim storage engine durability specification.",
                    &emb_3072_a,
                    &["Durability", "WAL"],
                    1e-6,
                    10.0,
                    200.0,
                    None,
                )
                .unwrap();
            causal.record_token(t3);
            let (_, t4) = db
                .put_memory_cognitive(
                    2,
                    "Unrelated recipe for sourdough pancakes.",
                    &emb_3072_b,
                    &["Kitchen"],
                    1e-6,
                    5.0,
                    201.0,
                    None,
                )
                .unwrap();
            causal.record_token(t4);

            let (id_blob, t5) = db.put_new(3, 8.0, 300.0, &large_blob).unwrap();
            causal.record_token(t5);

            db.sync_all().unwrap();
            let (ok, _) = db.output_gate(&causal, || true);
            assert!(ok);
            (id_1536_a, id_3072_a, id_blob)
        };

        // Reopen from disk and verify exact round-trip + cognitive search!
        {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            assert_eq!(
                db.get_id(id_1536_a).unwrap().as_deref(),
                Some(b"OpenAI text-embedding-3-small 1536-dim architecture note for vector indexing.".as_slice())
            );
            assert_eq!(
                db.get_id(id_3072_a).unwrap().as_deref(),
                Some(b"OpenAI text-embedding-3-large 3072-dim storage engine durability specification.".as_slice())
            );
            assert_eq!(db.get_id(id_blob).unwrap().as_deref(), Some(large_blob.as_slice()));

            let hits_1536 = db.search_cognitive(
                1,
                "vector indexing architecture",
                &emb_1536_a,
                150.0,
                5,
                HybridWeights::default(),
            );
            assert!(!hits_1536.is_empty());
            assert_eq!(hits_1536[0].memory_id, id_1536_a);

            let hits_3072 = db.search_cognitive(
                2,
                "durability specification WAL",
                &emb_3072_a,
                250.0,
                5,
                HybridWeights::default(),
            );
            assert!(!hits_3072.is_empty());
            assert_eq!(hits_3072[0].memory_id, id_3072_a);
        }
        let _ = std::fs::remove_dir_all(&dir);

        // Also verify GF(2^8) parity healing + atomic all-or-nothing crash recovery
        // on a multi-frame large record over SimBackend.
        let sim = Arc::new(SimBackend::new(2));
        let sim_opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: true,
            ..KibanOmegaOptions::default()
        };
        let (small_id, large_id) = {
            let db = KibanOmega::open_with_backend(Arc::clone(&sim), sim_opts.clone()).unwrap();
            let (s_id, _) = db.put_new(0, 5.0, 10.0, b"baseline_before_large").unwrap();
            let (l_id, _) = db.put_new(0, 6.0, 20.0, &large_blob).unwrap();
            db.sync_all().unwrap();
            (s_id, l_id)
        };

        // 1. Corrupt a middle chunk of the large record -> parity heals it completely!
        let crashed_heal = Arc::new(sim.crash_and_reboot(0x1536_3072));
        assert!(crashed_heal.inject_durable_sector_tear(0, 2, 0, false));
        let db_healed = KibanOmega::open_with_backend(crashed_heal, sim_opts.clone()).unwrap();
        assert_eq!(db_healed.frames_healed_on_open(), 1);
        assert_eq!(db_healed.get_id(small_id).unwrap().as_deref(), Some(b"baseline_before_large".as_slice()));
        assert_eq!(db_healed.get_id(large_id).unwrap().as_deref(), Some(large_blob.as_slice()));

        // 2. Corrupt the final chunk WITHOUT parity healing -> large record is discarded
        //    atomically while the baseline record before it remains 100% intact!
        let crashed_atomic = Arc::new(sim.crash_and_reboot(0xA704_1C00));
        let last_idx = crate::wal::StorageBackend::lane_frame_count(crashed_atomic.as_ref(), 0).unwrap() - 1;
        assert!(crashed_atomic.inject_durable_sector_tear(0, last_idx, 0, false));
        let rec = WalEngine::recover(crashed_atomic.as_ref(), 2, 512 * 1024, false).unwrap();
        assert_eq!(
            rec.state.manifold.get(small_id).unwrap(),
            Some(b"baseline_before_large".as_slice())
        );
        assert_eq!(rec.state.live_count, 1, "only baseline record should survive incomplete large-record tail");
        assert!(
            !matches!(rec.state.manifold.get(large_id), Ok(Some(_))),
            "incomplete multi-frame record must be discarded atomically on recovery"
        );
    }

    /// Regression test: records exceeding `MAX_RECORD_BYTES` (16 MiB) return
    /// `Err(ErrorKind::InvalidInput)` cleanly with zero panic and zero state mutation.
    #[test]
    fn oversized_record_returns_clean_error_without_mutating_state() {
        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();

        let (base_id, _) = db.put_new(0, 5.0, 100.0, b"baseline_value").unwrap();
        db.put_key(1, b"k0", b"v0").unwrap();
        db.sync_all().unwrap();

        let snap_before = db.snapshot();
        let frontier_before = db.wal().durable_frontier();
        let live_before = db.wal().total_live_count();

        let oversized = vec![0xABu8; super::MAX_RECORD_BYTES + 1024];

        let err_new = db.put_new(0, 10.0, 200.0, &oversized).unwrap_err();
        assert_eq!(err_new.kind(), std::io::ErrorKind::InvalidInput);

        let err_key = db.put_key(1, b"too_big", &oversized).unwrap_err();
        assert_eq!(err_key.kind(), std::io::ErrorKind::InvalidInput);

        // Verify ZERO state mutation after rejected oversized writes.
        let snap_after = db.snapshot();
        assert_eq!(db.wal().total_live_count(), live_before);
        assert_eq!(snap_after.live_keys, snap_before.live_keys);
        assert_eq!(snap_after.stamp, snap_before.stamp);
        assert_eq!(snap_after.lthash, snap_before.lthash);
        assert_eq!(snap_after.syndrome, snap_before.syndrome);
        assert_eq!(db.wal().durable_frontier(), frontier_before);
        assert!(db.get_key(b"too_big").is_none());
        assert_eq!(db.get_id(base_id).unwrap().as_deref(), Some(b"baseline_value".as_slice()));
    }

    /// Regression test: 4 concurrent foreground writer threads hammering `put_new` while a
    /// compactor thread repeatedly runs `compact_cold_records()` must NEVER lose a single
    /// acknowledged write (across compaction AND reopen) and must keep every durability
    /// position and token strictly monotonic!
    #[test]
    fn concurrent_writes_during_compact_cold_records_never_lose_acknowledged_writes_and_keep_tokens_monotonic() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use super::CompressionPolicy;
        use crate::compress::LangCodec;

        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_concurrent_compact_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let corpus: Vec<Vec<u8>> = (0..32)
            .map(|i| {
                format!(
                    "Concurrent compaction stress record #{i}: validating RwLock compaction barrier \
                     and strictly monotonic durability positions across repeated atomic WAL swaps."
                )
                .into_bytes()
            })
            .collect();
        let codec = LangCodec::train(corpus.iter().map(Vec::as_slice));

        let opts = KibanOmegaOptions {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(2),
            arena_capacity: 256 * 1024,
            enable_dedup: true,
            lang_codec: Some(codec.clone()),
            compression_policy: CompressionPolicy::HotRawColdRans,
            ..KibanOmegaOptions::default()
        };

        let all_written: Vec<(MemoryId, Vec<u8>)> = {
            let db = Arc::new(KibanOmega::open(&dir, opts.clone()).unwrap());

            // Seed a pre-compaction token and verify it stays valid across all compactions.
            let mut pre_causal = CausalTokenVec::bottom();
            let mut initial_records = Vec::new();
            for lane in 0..4u32 {
                let val = format!(
                    "Pre-compaction seed record for lane {lane}: validating RwLock compaction barrier \
                     and strictly monotonic durability positions across repeated atomic WAL swaps."
                )
                .into_bytes();
                let (id, tok) = db.put_new(lane, 1.0, 10.0 + lane as f64, &val).unwrap();
                pre_causal.record_token(tok);
                initial_records.push((id, val));
            }
            let (ok, _) = db.output_gate(&pre_causal, || true);
            assert!(ok);

            let stop_compactor = Arc::new(AtomicBool::new(false));
            let db_comp = Arc::clone(&db);
            let stop_c = Arc::clone(&stop_compactor);
            let codec_c = codec.clone();
            let compactor = std::thread::spawn(move || {
                let mut prev_frontier = db_comp.wal().durable_frontier();
                let mut compactions = 0usize;
                while !stop_c.load(Ordering::Acquire) || compactions < 5 {
                    let _ = db_comp
                        .wal()
                        .compact_cold_records(Some(&codec_c), None)
                        .unwrap();
                    let cur_frontier = db_comp.wal().durable_frontier();
                    for lane in 0..cur_frontier.lane_lsns.len() {
                        assert!(
                            cur_frontier.lane_lsns[lane] >= prev_frontier.lane_lsns[lane],
                            "durable_lsn regressed on lane {lane}: {} < {}",
                            cur_frontier.lane_lsns[lane],
                            prev_frontier.lane_lsns[lane]
                        );
                    }
                    prev_frontier = cur_frontier;
                    compactions += 1;
                    if stop_c.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::yield_now();
                }
                compactions
            });

            let mut writer_handles = Vec::new();
            for tid in 0..4u32 {
                let db_w = Arc::clone(&db);
                writer_handles.push(std::thread::spawn(move || {
                    let mut mine: Vec<(MemoryId, Vec<u8>)> = Vec::with_capacity(150);
                    let mut prev_lsn = 0u64;
                    let mut causal = CausalTokenVec::bottom();
                    for step in 0..150u32 {
                        let val = format!(
                            "Writer {tid} step {step:03}: validating RwLock compaction barrier \
                             and strictly monotonic durability positions across repeated atomic WAL swaps."
                        )
                        .into_bytes();
                        let (id, tok) = db_w
                            .put_new(tid, 2.0 + step as f64, 100.0 + step as f64, &val)
                            .unwrap();
                        assert_eq!(tok.lane_id, tid as u16);
                        assert!(
                            tok.lsn > prev_lsn,
                            "non-monotonic token on lane {tid}: {} <= {}",
                            tok.lsn,
                            prev_lsn
                        );
                        prev_lsn = tok.lsn;
                        causal.record_token(tok);
                        mine.push((id, val));
                    }
                    let (ok, _) = db_w.output_gate(&causal, || true);
                    assert!(ok);
                    mine
                }));
            }

            let mut combined = initial_records;
            for h in writer_handles {
                combined.extend(h.join().unwrap());
            }
            stop_compactor.store(true, Ordering::Release);
            let compactions = compactor.join().unwrap();
            assert!(compactions >= 1, "compactor must have executed at least once");

            // Pre-compaction token MUST still satisfy output_gate immediately after compactions!
            let (pre_ok, pre_stats) = db.output_gate(&pre_causal, || true);
            assert!(pre_ok && pre_stats.was_already_durable);

            db.sync_all().unwrap();
            for (id, expected) in &combined {
                assert_eq!(
                    db.get_id(*id).unwrap().as_deref(),
                    Some(expected.as_slice()),
                    "in-memory mismatch after concurrent compaction for {id:?}"
                );
            }
            combined
        };

        // Reopen from disk and assert EVERY SINGLE acknowledged write survived!
        {
            let db = KibanOmega::open(&dir, opts).unwrap();
            for (id, expected) in &all_written {
                assert_eq!(
                    db.get_id(*id).unwrap().as_deref(),
                    Some(expected.as_slice()),
                    "reopen lost acknowledged write {id:?} after concurrent compaction"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn e2e_cognitive_kernel_feedback_improves_subsequent_recall() {
        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: false,
            arena_capacity: 256 * 1024,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        let agent = 7u32;

        let normalize = |mut v: Vec<f32>| -> Vec<f32> {
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if n > 0.0 {
                for x in &mut v {
                    *x /= n;
                }
            }
            v
        };

        // Query points along axis 0; doc A leans slightly more along axis 0 + axis 1,
        // doc B leans along axis 0 + axis 2 with slightly lower initial cosine to q.
        let mut q = vec![0.0f32; 16];
        q[0] = 1.0;

        let mut vec_a = vec![0.0f32; 16];
        vec_a[0] = 0.85;
        vec_a[1] = 0.52;
        let vec_a = normalize(vec_a);

        let mut vec_b = vec![0.0f32; 16];
        vec_b[0] = 0.80;
        vec_b[2] = 0.60;
        let vec_b = normalize(vec_b);

        let mut vec_c = vec![0.0f32; 16];
        vec_c[3] = 1.0;

        let (id_a, _) = db
            .put_memory_cognitive(agent, "storage engine metrics alpha", &vec_a, &[], 1e-9, 1.0, 100.0, None)
            .unwrap();
        let (id_b, _) = db
            .put_memory_cognitive(agent, "storage engine metrics beta", &vec_b, &[], 1e-9, 1.0, 100.0, None)
            .unwrap();
        let (_id_c, _) = db
            .put_memory_cognitive(agent, "unrelated culinary recipe", &vec_c, &[], 1e-9, 1.0, 100.0, None)
            .unwrap();

        let sem_only = HybridWeights {
            semantic: 1.0,
            lexical: 0.0,
            graph: 0.0,
            temporal: 0.0,
            ..Default::default()
        };

        // Before feedback: doc A has higher cosine to q than doc B.
        let before = db.search_cognitive(agent, "", &q, 100.0, 3, sem_only);
        assert_eq!(before[0].memory_id, id_a, "expected doc A first before feedback");
        assert_eq!(before[1].memory_id, id_b, "expected doc B second before feedback");

        // Record contrastive feedback: user cited doc B and ignored doc A.
        assert!(db.record_cognitive_feedback(agent, 1, &q, &[id_b], &[id_a]));

        // After feedback: warped query shifts toward (vec_b - vec_a), promoting doc B to #1.
        let after = db.search_cognitive(agent, "", &q, 100.0, 3, sem_only);
        assert_eq!(
            after[0].memory_id, id_b,
            "expected kernel feedback to promote doc B above doc A: {after:?}"
        );
    }

    #[test]
    fn e2e_cognitive_session_burst_and_typed_coverage() {
        use crate::retrieval::session_burst::DEFAULT_SESSION_GAP_SECS;

        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: false,
            arena_capacity: 256 * 1024,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        let agent = 11u32;

        let make_typed = |people: &[&str]| -> HashMap<String, Vec<String>> {
            let mut m = HashMap::new();
            m.insert(
                "person".to_string(),
                people.iter().map(|s| s.to_string()).collect(),
            );
            m
        };

        let mut emb = vec![0.0f32; 16];
        emb[0] = 1.0;

        // Internal Slack burst (two messages 120s apart): msg1 matches query, msg2 is a
        // chronological follow-up that does NOT repeat the query term "compaction".
        let (burst_m1, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "Internal compaction incident triaged on primary shard",
                &emb,
                &[],
                1e-9,
                1.0,
                1_000.0,
                None,
                "#eng-storage",
                "slack",
                false,
                make_typed(&["alice"]),
                vec!["alice".into()],
            )
            .unwrap();
        let (burst_m2, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "Root cause confirmed: ring buffer watermark drifted by 4MB",
                &[0.0f32; 16],
                &[],
                1e-9,
                1.0,
                1_120.0,
                None,
                "#eng-storage",
                "slack",
                false,
                HashMap::new(),
                vec!["bob".into()],
            )
            .unwrap();

        // External decoy with strong lexical & semantic overlap to "compaction".
        let (ext_decoy, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "External vendor compaction compaction compaction announcement",
                &emb,
                &[],
                1e-9,
                1.0,
                1_050.0,
                None,
                "#vendor-ext",
                "slack",
                true,
                make_typed(&["mallory"]),
                vec!["mallory".into()],
            )
            .unwrap();

        // Additional internal records covering distinct typed person entities ("carol", "dave")
        // plus a duplicate-"alice" record to prove typed coverage prefers distinct entities.
        let (doc_alice_dup, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "Compaction tuning notes and compaction benchmarks by alice",
                &emb,
                &[],
                1e-9,
                1.0,
                1_200.0,
                None,
                "doc-1",
                "doc",
                false,
                make_typed(&["alice"]),
                vec!["alice".into()],
            )
            .unwrap();
        let (doc_carol, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "Compaction verification report signed off by carol",
                &emb,
                &[],
                1e-9,
                1.0,
                1_210.0,
                None,
                "doc-2",
                "doc",
                false,
                make_typed(&["carol"]),
                vec!["carol".into()],
            )
            .unwrap();
        let (doc_dave, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "Compaction capacity projection prepared by dave",
                &emb,
                &[],
                1e-9,
                1.0,
                1_220.0,
                None,
                "doc-3",
                "doc",
                false,
                make_typed(&["dave"]),
                vec!["dave".into()],
            )
            .unwrap();

        let coverage_cfg = TypedCoverageConfig {
            pool_size: 20,
            prefix_k: 3,
            target_entity_type: Some("person".to_string()),
            ..Default::default()
        };

        let hits = db.search_cognitive_sessions(
            agent,
            "compaction",
            &emb,
            2_000.0,
            6,
            HybridWeights::default(),
            &coverage_cfg,
            false,
            DEFAULT_SESSION_GAP_SECS,
        );

        let ids: Vec<MemoryId> = hits.iter().map(|h| h.memory_id).collect();
        assert!(ids.len() >= 5, "expected at least 5 hits, got {ids:?}");

        // 1. External decoy must be demoted behind all internal hits.
        let ext_pos = ids.iter().position(|&id| id == ext_decoy);
        let internal_ids = [burst_m1, burst_m2, doc_alice_dup, doc_carol, doc_dave];
        for internal in internal_ids {
            let pos = ids
                .iter()
                .position(|&id| id == internal)
                .unwrap_or_else(|| panic!("missing internal hit {internal:?} in {ids:?}"));
            if let Some(ep) = ext_pos {
                assert!(
                    pos < ep,
                    "internal hit {internal:?} (pos {pos}) must rank before external decoy (pos {ep})"
                );
            }
        }

        // 2. Typed coverage prefix (top 3) must cover 3 distinct people: alice (via burst_m1 or doc_alice_dup), carol, and dave.
        let prefix = &ids[..3];
        assert!(prefix.contains(&doc_carol), "prefix {prefix:?} must cover carol");
        assert!(prefix.contains(&doc_dave), "prefix {prefix:?} must cover dave");
        assert!(
            prefix.contains(&burst_m1) || prefix.contains(&doc_alice_dup),
            "prefix {prefix:?} must cover alice"
        );

        // 3. Chronological burst follow-up (burst_m2) must be pulled in via session expansion!
        assert!(
            ids.contains(&burst_m2),
            "chronological burst follow-up {burst_m2:?} must be retrieved: {ids:?}"
        );
    }

    #[test]
    fn e2e_cognitive_anchor_verify_two_stage_abstention() {
        use crate::retrieval::PredicateRule;

        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: false,
            arena_capacity: 256 * 1024,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        let agent = 19u32;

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
        schema.predicates.push(PredicateRule::new(
            "reverted",
            vec!["reverted".to_string(), "rolled back".to_string()],
            vec![vec!["reverted".to_string(), "rollback".to_string()]],
        ));
        db.set_cognitive_constraint_schema(agent, schema);

        let mut review_emb = vec![0.0f32; 16];
        review_emb[0] = 1.0;

        // Code review: alice (opener) + bob (Engineering Lead reviewer). Carol did NOT review!
        db.put_memory_cognitive_with_context(
            agent,
            "Code review for storage compaction scheduler and WAL durability guarantees.",
            &review_emb,
            &[],
            1e-9,
            1.0,
            1_000.0,
            None,
            "pr-42",
            "code_review",
            false,
            HashMap::new(),
            vec!["alice".into(), "bob".into()],
        )
        .unwrap();

        // Meeting transcript mentioning carol — must be excluded from role verification!
        db.put_memory_cognitive_with_context(
            agent,
            "Weekly sync attendees alice bob carol discussed storage compaction scheduler.",
            &review_emb,
            &[],
            1e-9,
            1.0,
            1_050.0,
            None,
            "sync-1",
            "meeting_transcript",
            false,
            HashMap::new(),
            vec!["alice".into(), "bob".into(), "carol".into()],
        )
        .unwrap();

        // 1. Supported query (Engineering Lead = bob reviewed pr-42) -> Answer!
        let ok = db.search_cognitive_with_abstention(
            agent,
            "What did the Engineering Lead say about the compaction scheduler?",
            &review_emb,
            2_000.0,
            5,
            HybridWeights::default(),
            0.5,
        );
        assert_eq!(ok.decision, AbstentionDecision::Answer);
        assert!(ok.max_cosine >= 0.99, "expected high cosine, got {}", ok.max_cosine);
        assert!(ok.verification.as_ref().is_some_and(|v| v.supported));

        // 2. Role-swapped unanswerable (QA Specialist = carol only appeared in excluded meeting_transcript)
        //    Even with max_cosine ~= 1.0, Stage-2 MUST abstain with UnsatisfiedConstraint!
        let swapped = db.search_cognitive_with_abstention(
            agent,
            "What did the QA Specialist say about the compaction scheduler?",
            &review_emb,
            2_000.0,
            5,
            HybridWeights::default(),
            0.5,
        );
        assert!(swapped.max_cosine >= 0.99);
        assert_eq!(
            swapped.decision,
            AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint)
        );

        // 3. Unsatisfied predicate ("reverted") with high cosine -> UnsatisfiedConstraint!
        let bad_pred = db.search_cognitive_with_abstention(
            agent,
            "Why was the compaction scheduler reverted?",
            &review_emb,
            2_000.0,
            5,
            HybridWeights::default(),
            0.5,
        );
        assert!(bad_pred.max_cosine >= 0.99);
        assert_eq!(
            bad_pred.decision,
            AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint)
        );

        // 4. Cross-workspace OOD-A query (orthogonal embedding) -> LowSemanticSimilarity!
        let mut ood_emb = vec![0.0f32; 16];
        ood_emb[15] = 1.0;
        let ood = db.search_cognitive_with_abstention(
            agent,
            "What is the weather in Tokyo?",
            &ood_emb,
            2_000.0,
            5,
            HybridWeights::default(),
            0.5,
        );
        assert_eq!(
            ood.decision,
            AbstentionDecision::Abstain(Reason::LowSemanticSimilarity)
        );
    }

    #[test]
    fn e2e_cognitive_hyperbolic_insert_and_abstraction_zoom() {
        use crate::cognitive::Bitemporal;

        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: false,
            arena_capacity: 256 * 1024,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        let agent = 27u32;

        // Distinct unit tangent directions in R^16
        let mut dir_security = vec![0.0f32; 16];
        dir_security[0] = 1.0;
        let mut dir_storage = vec![0.0f32; 16];
        dir_storage[1] = 1.0;

        // Core abstract rules near the hyperboloid origin (radius ~0.35 - 0.45)
        let (core_sec, _) = db
            .put_memory_cognitive_hyperbolic(
                agent,
                "Core Rule: Never expose raw credentials in logs or telemetry.",
                &dir_security,
                Some(0.35),
                &["security", "credentials"],
                1e-9,
                10.0,
                1_000.0,
                Some("rule:security:credentials"),
                Bitemporal::point(1_000.0),
            )
            .unwrap();
        let (core_stor, _) = db
            .put_memory_cognitive_hyperbolic(
                agent,
                "Core Rule: Every WAL write must pass CRC32C and parity verification.",
                &dir_storage,
                Some(0.45),
                &["wal", "crc32c"],
                1e-9,
                10.0,
                1_005.0,
                Some("rule:storage:wal"),
                Bitemporal::point(1_005.0),
            )
            .unwrap();

        // Specific leaf episodes near the boundary (radius ~2.7 - 3.0)
        let mut dir_sec_leaf = vec![0.0f32; 16];
        dir_sec_leaf[0] = 0.96;
        dir_sec_leaf[2] = 0.28;
        let (leaf_sec, _) = db
            .put_memory_cognitive_hyperbolic(
                agent,
                "Episode #412: Scrubbed leaked API token from staging ingress log on 2026-10-03.",
                &dir_sec_leaf,
                Some(2.8),
                &["security", "ingress"],
                1e-5,
                2.0,
                1_100.0,
                None,
                Bitemporal::point(1_100.0),
            )
            .unwrap();

        let mut dir_stor_leaf = vec![0.0f32; 16];
        dir_stor_leaf[1] = 0.96;
        dir_stor_leaf[3] = 0.28;
        let (leaf_stor, _) = db
            .put_memory_cognitive_hyperbolic(
                agent,
                "Episode #419: Recovered torn 512B sector in lane 1 frame 7 via GF(2^8) parity.",
                &dir_stor_leaf,
                Some(2.9),
                &["wal", "parity"],
                1e-5,
                2.0,
                1_120.0,
                None,
                Bitemporal::point(1_120.0),
            )
            .unwrap();

        // 1. Full nearest-neighbor hyperbolic recall near the security leaf
        let nn_leaf = db.search_cognitive_hyperbolic(
            agent,
            &dir_sec_leaf,
            Some(2.8),
            None,
            None,
            4,
            16,
        );
        assert_eq!(nn_leaf.len(), 4);
        assert_eq!(nn_leaf[0].memory_id, leaf_sec);
        assert!(nn_leaf[0].distance < 1e-2, "expected ~0 distance, got {}", nn_leaf[0].distance);
        assert!((nn_leaf[0].radius - 2.8).abs() < 1e-2);
        // Verify full 128-bit MemoryId round-trips through WAL storage
        let payload = db.get_id(nn_leaf[0].memory_id).unwrap().unwrap();
        assert!(std::str::from_utf8(&payload).unwrap().contains("Episode #412"));

        // 2. Abstraction zoom to CORE rules (min_radius=0.0, max_radius=1.0)
        //    Even when querying from the leaf's direction & radius, only core rules are returned
        //    and the security core rule ranks first!
        let core_only = db.search_cognitive_hyperbolic(
            agent,
            &dir_sec_leaf,
            Some(2.8),
            Some(0.0),
            Some(1.0),
            10,
            16,
        );
        assert_eq!(core_only.len(), 2, "expected only 2 core rules, got {core_only:?}");
        assert_eq!(core_only[0].memory_id, core_sec);
        assert_eq!(core_only[1].memory_id, core_stor);
        for h in &core_only {
            assert!(h.radius <= 1.0, "core hit radius out of band: {}", h.radius);
        }

        // 3. Abstraction zoom to LEAF episodes (min_radius=2.0, max_radius=4.0)
        //    Even when querying from the storage core direction & radius, only leaf episodes are
        //    returned and the storage leaf episode ranks first!
        let leaves_only = db.search_cognitive_hyperbolic(
            agent,
            &dir_storage,
            Some(0.4),
            Some(2.0),
            Some(4.0),
            10,
            16,
        );
        assert_eq!(leaves_only.len(), 2, "expected only 2 leaf episodes, got {leaves_only:?}");
        assert_eq!(leaves_only[0].memory_id, leaf_stor);
        assert_eq!(leaves_only[1].memory_id, leaf_sec);
        for h in &leaves_only {
            assert!(
                (2.0..=4.0).contains(&h.radius),
                "leaf hit radius out of band: {}",
                h.radius
            );
        }
    }
}
