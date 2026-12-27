//! A1b + A1c — 10,000-seed deterministic crash simulation & `GF(2^8)` torn-sector
//! self-healing verification suite.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use crate::crystal::{BaseEntry, CrystalRegistry};
use crate::manifold::MemoryId;
use crate::sim::SimBackend;
use crate::wal::{PARITY_STRIPE_K, WalConfig, WalEngine};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(1).max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// A1b: 10,000 deterministic crash seeds verifying:
/// 1. Every write released through `output_gate` is 100% recovered.
/// 2. Every `sync()`-acknowledged write is 100% recovered.
/// 3. Unsynced/unreleased writes may be lost (or torn and discarded safely).
/// 4. Recovered `CrystalRegistry` equals scratch recompute from recovered `live_keys`.
/// 5. Duplicate recovery replay is idempotent.
#[test]
fn crash_simulator_10k_seeds_external_synchrony_and_crystals() {
    let num_lanes = 3usize;
    let prefix = b"ag:sim:";

    for seed in 0..10_000u64 {
        let mut rng = Rng::new(seed ^ 0xA1B0_5EED);
        let backend = Arc::new(SimBackend::new(num_lanes));
        let cfg = WalConfig {
            num_lanes,
            enable_parity: false, // A1b tests raw crash safety without parity first
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 64 * 1024,
        };
        let engine = WalEngine::new(Arc::clone(&backend), cfg);

        // Track writes that were either released via output_gate OR acked via sync().
        let mut must_survive: BTreeMap<Vec<u8>, (MemoryId, Vec<u8>)> = BTreeMap::new();
        type PendingWrite = (Vec<u8>, MemoryId, Vec<u8>);
        let mut pending_by_lane: Vec<Vec<PendingWrite>> = vec![Vec::new(); num_lanes];

        let num_ops = (rng.next_u64() % 18) as usize + 4;
        for step in 0..num_ops {
            let lane_id = (rng.next_u64() as usize % num_lanes) as u16;
            let k_idx = (rng.next_u64() % 12) as usize;
            let key = format!("ag:sim:k{k_idx:02}").into_bytes();
            let val = format!("v_seed{seed}_step{step}_lane{lane_id}").into_bytes();
            let rank = Some((rng.next_u64() % 10_000) + 1);

            let (id, tok) = engine
                .put(lane_id, prefix, &key, &val, rank, Some(b"state"))
                .unwrap();
            pending_by_lane[lane_id as usize].push((key.clone(), id, val.clone()));

            // Periodically sync a lane and release through `output_gate`.
            if rng.next_u64().is_multiple_of(4) {
                engine.flush_and_sync_lane(lane_id).unwrap();
                let (released, stats) = engine.output_gate(tok, || true);
                assert!(released);
                assert!(stats.was_already_durable);
                for (k, mid, v) in pending_by_lane[lane_id as usize].drain(..) {
                    must_survive.insert(k, (mid, v));
                }
            }
        }

        // Pull the power plug!
        let crashed_disk = backend.crash_and_reboot(seed.wrapping_mul(0x9E37_79B9));

        // Recover twice to verify idempotent duplicate replay.
        let rec1 = WalEngine::recover(&crashed_disk, num_lanes, 64 * 1024, false).unwrap();
        let rec2 = WalEngine::recover(&crashed_disk, num_lanes, 64 * 1024, false).unwrap();
        assert_eq!(rec1.durable_lsns, rec2.durable_lsns);
        assert_eq!(rec1.state.live_keys, rec2.state.live_keys);

        // Invariant 1 & 2: Every output_gate-released / sync()-acked write MUST be recovered
        // (unless overwritten by a newer recovered write for the same key!).
        for (k, (mid, val)) in &must_survive {
            let entry = rec1
                .state
                .live_keys
                .get(k)
                .unwrap_or_else(|| panic!("seed {seed}: committed key {:?} lost!", k));
            assert!(!entry.is_delete);
            // The committed MemoryId must be readable in ValueManifold with exact payload!
            let got = rec1
                .state
                .manifold
                .get(*mid)
                .unwrap_or_else(|e| panic!("seed {seed}: manifold error {e:?}"))
                .unwrap_or_else(|| panic!("seed {seed}: committed MemoryId missing!"));
            assert_eq!(got, val.as_slice(), "seed {seed}: payload mismatch!");
        }

        // Invariant 3: Recovered CrystalRegistry == scratch recompute from recovered live_keys.
        if let Some(c) = rec1.state.crystals.get(prefix) {
            let recovered_base: Vec<BaseEntry> = rec1.state.live_keys.values().cloned().collect();
            let scratch = CrystalRegistry::rebuild_from_base(prefix, &recovered_base, None);
            assert_eq!(
                c.count.live(),
                scratch.count.live(),
                "seed {seed}: crystal count mismatch after recovery"
            );
            assert_eq!(
                c.top_recent.as_deref().unwrap().top_k(),
                scratch.top_recent.as_deref().unwrap().top_k(),
                "seed {seed}: crystal top_recent mismatch after recovery"
            );
            assert_eq!(
                c.top_ranked.as_deref().unwrap().top_k(),
                scratch.top_ranked.as_deref().unwrap().top_k(),
                "seed {seed}: crystal top_ranked mismatch after recovery"
            );
            assert_eq!(
                c.max_by.as_deref().unwrap().top_k(),
                scratch.max_by.as_deref().unwrap().top_k(),
                "seed {seed}: crystal max_by mismatch after recovery"
            );
        }
    }
}

/// A1c: 1,000 deterministic seeds injecting torn 512B and 4KB sectors into
/// durable committed WAL frames, proving `GF(2^8)` parity self-healing recovers
/// 100% of committed writes with 0 data loss!
#[test]
fn gf256_parity_heals_durable_torn_sectors_1k_seeds() {
    let num_lanes = 2usize;
    let prefix = b"ag:ldc:";

    for seed in 0..1_000u64 {
        let mut rng = Rng::new(seed ^ 0xA1C0_6F28);
        let backend = Arc::new(SimBackend::new(num_lanes));
        let cfg = WalConfig {
            num_lanes,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 64 * 1024,
        };
        let engine = WalEngine::new(Arc::clone(&backend), cfg);

        let mut committed: Vec<(Vec<u8>, MemoryId, Vec<u8>)> = Vec::new();
        // Write enough frames across multiple stripes. Each value is large enough that two
        // never share a 4 KiB frame, so every durable put occupies its own frame position.
        let num_frames = (rng.next_u64() % 7) as usize + 4; // 4..10 frames
        for f in 0..num_frames {
            let lane_id = (f % num_lanes) as u16;
            let key = format!("ag:ldc:k{f:03}").into_bytes();
            let val = vec![((seed + f as u64 * 37) & 0xFF) as u8; 2_500];
            let (id, _) = engine
                .put_durable(lane_id, prefix, &key, &val, Some(100 + f as u64), None)
                .unwrap();
            committed.push((key, id, val));
        }

        // Reboot cleanly, then inject a torn 512B or 4KB sector into 1 frame of stripe 0 on lane 0!
        let disk = backend.crash_and_reboot(seed);
        let lane0_frames = crate::wal::StorageBackend::lane_frame_count(&disk, 0).unwrap();
        assert!(lane0_frames >= 2);
        let tear_frame = rng.next_u64() % lane0_frames.min(PARITY_STRIPE_K as u64);
        let sector = (rng.next_u64() % 8) as usize;
        let full_4k = rng.next_u64().is_multiple_of(2);
        assert!(disk.inject_durable_sector_tear(0, tear_frame, sector, full_4k));

        // Without parity healing, recovery MUST lose the torn frame (sanity check!).
        let rec_no_heal = WalEngine::recover(&disk, num_lanes, 64 * 1024, false).unwrap();
        assert!(rec_no_heal.durable_lsns[0] >> 16 <= tear_frame); // token = frame_lsn << 16 | records

        // With A1c GF(2^8) parity healing, recovery MUST heal the torn frame with 0 lost writes!
        let rec_healed = WalEngine::recover(&disk, num_lanes, 64 * 1024, true).unwrap();
        assert_eq!(
            rec_healed.frames_healed_by_parity, 1,
            "seed {seed}: expected exactly 1 healed frame"
        );
        assert_eq!(rec_healed.durable_lsns[0] >> 16, lane0_frames);

        for (k, mid, val) in &committed {
            assert!(rec_healed.state.live_keys.contains_key(k));
            let got = rec_healed.state.manifold.get(*mid).unwrap().unwrap();
            assert_eq!(got, val.as_slice());
        }
    }
}

/// Cross-lane causal-taint test (10,000 seeds):
/// Core A writes unsynced on lane 0 (`tok_a`) -> Core B reads it, merges
/// `CausalTokenVec::from_token(tok_a).join(from_token(tok_b))`, writes on lane 1 ->
/// `output_gate_causal` enforces BOTH lanes are durable before release -> power loss!
/// Both Core A's and Core B's writes MUST be 100% recovered on every seed.
#[test]
fn crash_simulator_10k_seeds_cross_lane_causal_taint() {
    use crate::algebra::JoinSemilattice;
    use crate::wal::CausalTokenVec;

    let num_lanes = 4usize;
    let prefix = b"ag:causal:";

    for seed in 0..10_000u64 {
        let mut rng = Rng::new(seed ^ 0xCA05_A100);
        let backend = Arc::new(SimBackend::new(num_lanes));
        let cfg = WalConfig {
            num_lanes,
            enable_parity: false,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 64 * 1024,
        };
        let engine = WalEngine::new(Arc::clone(&backend), cfg);

        let lane_a = (rng.next_u64() as usize % num_lanes) as u16;
        let lane_b = ((lane_a as usize + 1 + (rng.next_u64() as usize % (num_lanes - 1)))
            % num_lanes) as u16;

        // Core A writes unsynced on lane_a
        let key_a = format!("ag:causal:a_{seed}").into_bytes();
        let val_a = format!("val_a_{seed}").into_bytes();
        let (id_a, tok_a) = engine
            .put(lane_a, prefix, &key_a, &val_a, Some(10), None)
            .unwrap();

        // Core B reads Core A's write, propagates causal taint via CausalTokenVec::join,
        // and writes on lane_b.
        let seen_a = engine.with_id_shard(id_a, |st| st.manifold.get(id_a).unwrap().unwrap().to_vec());
        assert_eq!(seen_a, val_a);

        let key_b = format!("ag:causal:b_{seed}").into_bytes();
        let val_b = format!("derived_from_{}", String::from_utf8_lossy(&seen_a)).into_bytes();
        let (id_b, tok_b) = engine
            .put(lane_b, prefix, &key_b, &val_b, Some(20), None)
            .unwrap();

        let causal_vec = CausalTokenVec::from_token(tok_a).join(&CausalTokenVec::from_token(tok_b));
        // Semilattice commutativity check
        assert_eq!(
            causal_vec,
            CausalTokenVec::from_token(tok_b).join(&CausalTokenVec::from_token(tok_a))
        );

        // Unsynced lane_c noise that is NOT in causal_vec (may be lost on crash!)
        let lane_c = ((lane_b as usize + 1) % num_lanes) as u16;
        let _ = engine.put(lane_c, prefix, b"ag:causal:unsynced", b"ephemeral", Some(1), None);

        // Sync both causally tainted lanes, then release through output_gate_causal!
        engine.flush_and_sync_lane(lane_a).unwrap();
        engine.flush_and_sync_lane(lane_b).unwrap();
        assert!(engine.durable_frontier().satisfies_causal(&causal_vec));
        let (released, stats) = engine.output_gate_causal(&causal_vec, || true);
        assert!(released);
        assert!(stats.was_already_durable);

        // Power loss!
        let disk = backend.crash_and_reboot(seed ^ 0xDEAD_C0DE);
        let rec = WalEngine::recover(&disk, num_lanes, 64 * 1024, false).unwrap();

        // BOTH Core A's write and Core B's causally dependent write MUST survive 100%!
        assert_eq!(rec.state.manifold.get(id_a).unwrap().unwrap(), val_a.as_slice());
        assert_eq!(rec.state.manifold.get(id_b).unwrap().unwrap(), val_b.as_slice());
        assert!(rec.state.live_keys.contains_key(&key_a));
        assert!(rec.state.live_keys.contains_key(&key_b));
    }
}

/// Proves the real blocking `Condvar` wait/wakeup path in `output_gate`:
/// starts the background flusher (`bg_flush_interval = 5ms`), performs an unsynced
/// `put()`, immediately calls `output_gate(tok, || true)` WITHOUT calling
/// `flush_and_sync_lane()`, verifies `stats.was_already_durable == false`,
/// pulls the power plug via `crash_and_reboot`, and verifies 100% recovery.
#[test]
fn blocking_output_gate_with_background_flusher_and_crash() {
    let num_lanes = 2usize;
    let prefix = b"ag:bg:";
    let backend = Arc::new(FlakySync {
        inner: Arc::new(SimBackend::new(num_lanes)),
        fail: false.into(),
        heals_after: Some(std::thread::current().id()),
    });
    let cfg = WalConfig {
        num_lanes,
        enable_parity: false,
        bg_flush_interval: Duration::from_millis(5),
        arena_capacity: 64 * 1024,
    };
    let engine = Arc::new(WalEngine::new(Arc::clone(&backend), cfg));
    engine.start_background_flusher();

    let warmup_key = b"ag:bg:warmup";
    let warmup_val = b"warmup_payload";
    let (warmup_id, warmup_tok) = engine
        .put(0, prefix, warmup_key, warmup_val, Some(1), None)
        .unwrap();
    let (warmup_released, _) = engine.output_gate(warmup_tok, || true);
    assert!(warmup_released);

    // From here on no sync succeeds before output_gate has tried one itself, and failed. So the
    // put cannot be durable before the gate looks, and only the flusher can release the gate.
    backend.fail.store(true, std::sync::atomic::Ordering::SeqCst);

    // Unsynced put followed by output_gate WITHOUT flush_and_sync_lane().
    let key = b"ag:bg:gated_key";
    let val = b"blocking_condvar_wakeup_payload";
    let (id, tok) = engine.put(0, prefix, key, val, Some(42), Some(b"mem")).unwrap();
    let (released, stats) = engine.output_gate(tok, || true);
    assert!(released);
    assert!(
        !stats.was_already_durable,
        "expected output_gate to block on Condvar until background flusher synced"
    );

    assert!(!backend.fail.load(std::sync::atomic::Ordering::SeqCst));

    // Pull the power plug immediately after output_gate releases!
    let crashed_disk = backend.inner.crash_and_reboot(0xB6F1_0540);
    engine.stop_background_flusher();

    let rec = WalEngine::recover(&crashed_disk, num_lanes, 64 * 1024, false).unwrap();
    assert!(rec.state.live_keys.contains_key(warmup_key.as_slice()));
    assert_eq!(
        rec.state.manifold.get(warmup_id).unwrap().unwrap(),
        warmup_val.as_slice()
    );
    assert!(rec.state.live_keys.contains_key(key.as_slice()));
    assert_eq!(
        rec.state.manifold.get(id).unwrap().unwrap(),
        val.as_slice()
    );
}

/// Writes 4 synced frames + parity on lane 0, injects a 512B tear into BOTH data
/// frame 1 AND parity stripe 0, and verifies `WalEngine::recover(..., true)` does
/// not panic or return garbage — it safely halts at LSN 1 (frame 0 intact, frame 1
/// rejected by CRC32C/chain hash).
#[test]
fn torn_parity_frame_never_silently_corrupts_recovery() {
    let num_lanes = 1usize;
    let prefix = b"ag:tpar:";
    let backend = Arc::new(SimBackend::new(num_lanes));
    let cfg = WalConfig {
        num_lanes,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(10),
        arena_capacity: 64 * 1024,
    };
    let engine = WalEngine::new(Arc::clone(&backend), cfg);

    let mut committed = Vec::new();
    for i in 0..4usize {
        let key = format!("ag:tpar:k{i}").into_bytes();
        let val = vec![0x30 + i as u8; 2_500]; // one record per 4 KiB frame
        let (id, _) = engine
            .put_durable(0, prefix, &key, &val, Some(10 + i as u64), None)
            .unwrap();
        committed.push((key, id, val));
    }

    let disk = backend.crash_and_reboot(0x70AA_9A21);
    assert_eq!(
        crate::wal::StorageBackend::lane_frame_count(&disk, 0).unwrap(),
        4
    );

    // Tear BOTH data frame 1 AND parity stripe 0 (512B sector tears).
    assert!(disk.inject_durable_sector_tear(0, 1, 2, false));
    assert!(disk.inject_durable_parity_tear(0, 0, 3));

    let rec = WalEngine::recover(&disk, num_lanes, 64 * 1024, true).unwrap();
    assert_eq!(
        rec.frames_healed_by_parity, 0,
        "torn parity must never produce a falsely healed frame"
    );
    assert_eq!(
        rec.durable_lsns[0] >> 16, 1,
        "recovery must safely halt at LSN 1 when frame 1 and parity stripe 0 are both torn"
    );

    // Frame 0 must be completely intact.
    let (ref k0, id0, ref v0) = committed[0];
    assert!(rec.state.live_keys.contains_key(k0));
    assert_eq!(rec.state.manifold.get(id0).unwrap().unwrap(), v0.as_slice());

    // Frames 1..4 must not be silently corrupted or partially applied.
    for (k, _, _) in &committed[1..] {
        assert!(!rec.state.live_keys.contains_key(k));
    }
}

/// Writes records through `KibanOmega` over `SimBackend` with `LangCodec`, runs
/// `db.compact()` (exercising `replace_lane_atomic`), crashes via `crash_and_reboot`,
/// reopens, and verifies 100% of committed records recover bit-exact.
#[test]
fn atomic_compact_cold_records_survives_crash_and_reopen() {
    use crate::compress::LangCodec;
    use crate::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};

    let corpus: &[&[u8]] = &[
        b"The quick brown fox jumps over the lazy dog while verifying durable cold compaction.",
        b"Agent memory record describing transactional WAL recovery and parity stripe integrity.",
        b"Order-1 context rANS compression preserves exact logical bytes across atomic lane swap.",
    ];
    let codec = LangCodec::train(corpus.iter().copied());

    let num_lanes = 2usize;
    let opts = KibanOmegaOptions {
        num_lanes,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(10),
        arena_capacity: 64 * 1024,
        enable_dedup: true,
        lang_codec: Some(codec),
        compression_policy: CompressionPolicy::HotRawColdRans,
        ..KibanOmegaOptions::default()
    };

    let backend = Arc::new(SimBackend::new(num_lanes));
    let db = KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap();

    let mut committed_ids = Vec::new();
    for i in 0..12u32 {
        let agent_id = i % 4;
        let payload = format!(
            "Agent memory record #{i:02}: the quick brown fox verifies Order-1 context rANS cold compaction and atomic lane replacement across power loss."
        )
        .into_bytes();
        let (id, _) = db
            .put_new(agent_id, 1.0 + i as f64, 100.0 + i as f64, &payload)
            .unwrap();
        committed_ids.push((id, payload));
    }

    let mut committed_kvs = Vec::new();
    for i in 0..6u32 {
        let key = format!("user:key:{i:02}").into_bytes();
        let val = format!(
            "Ordered key value #{i:02}: durable WAL recovery and parity stripe integrity."
        )
        .into_bytes();
        db.put_key((i as u16) % (num_lanes as u16), &key, &val)
            .unwrap();
        committed_kvs.push((key, val));
    }

    db.sync_all().unwrap();

    let report = db.compact();
    assert!(report.lthash_verified, "LtHash compaction proof failed");
    assert!(
        report.crc_combine_verified,
        "CRC32C-combine compaction proof failed"
    );
    assert!(
        report.cold_compressed_records > 0,
        "expected cold compaction to compress records with LangCodec"
    );

    // Pull the power plug after atomic compaction and reopen!
    let crashed_disk = Arc::new(backend.crash_and_reboot(0xC049_AC70));
    let reopened = KibanOmega::open_with_backend(crashed_disk, opts).unwrap();

    for (id, expected) in &committed_ids {
        assert_eq!(
            reopened.get_id(*id).unwrap().as_deref(),
            Some(expected.as_slice()),
            "cold-compacted MemoryId {id:?} failed bit-exact recovery after crash"
        );
    }
    for (k, expected) in &committed_kvs {
        assert_eq!(
            reopened.get_key(k).as_deref(),
            Some(expected.as_slice()),
            "ordered key {:?} failed bit-exact recovery after crash",
            String::from_utf8_lossy(k)
        );
    }
}

/// Backend wrapper whose data `fdatasync` can be made to fail, leaving the frames written by
/// that flush in the simulated page cache, where the next power loss drops, reorders or tears
/// them. This opens exactly the window in which a still-filling frame is being rewritten.
struct FlakySync {
    inner: Arc<SimBackend>,
    fail: std::sync::atomic::AtomicBool,
    /// Failing ends once a sync of this thread has failed.
    heals_after: Option<std::thread::ThreadId>,
}

impl crate::wal::StorageBackend for FlakySync {
    fn write_frame(&self, l: u16, i: u64, f: &[u8; crate::wal::FRAME_SIZE]) -> std::io::Result<()> {
        self.inner.write_frame(l, i, f)
    }
    fn fdatasync_lane(&self, l: u16) -> std::io::Result<()> {
        if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
            if self.heals_after == Some(std::thread::current().id()) {
                self.fail.store(false, std::sync::atomic::Ordering::SeqCst);
            }
            return Err(std::io::Error::other("injected fdatasync failure"));
        }
        self.inner.fdatasync_lane(l)
    }
    fn read_frame(&self, l: u16, i: u64, o: &mut [u8; crate::wal::FRAME_SIZE]) -> std::io::Result<bool> {
        self.inner.read_frame(l, i, o)
    }
    fn lane_frame_count(&self, l: u16) -> std::io::Result<u64> {
        self.inner.lane_frame_count(l)
    }
    fn write_parity_frame(&self, l: u16, s: u64, f: &[u8; crate::wal::FRAME_SIZE]) -> std::io::Result<()> {
        self.inner.write_parity_frame(l, s, f)
    }
    fn fdatasync_parity(&self, l: u16) -> std::io::Result<()> {
        self.inner.fdatasync_parity(l)
    }
    fn read_parity_frame(&self, l: u16, s: u64, o: &mut [u8; crate::wal::FRAME_SIZE]) -> std::io::Result<bool> {
        self.inner.read_parity_frame(l, s, o)
    }
}

/// Small durable writes share one 4 KiB frame that is rewritten as it grows, alternating between
/// two file positions. 3,000 seeds x two lifetimes: a burst of durable writes, then a flush whose
/// `fdatasync` fails mid-rewrite, then power loss (unsynced frames dropped / reordered / torn).
/// Every write acknowledged durable in either lifetime must be recovered byte-exact, and small
/// writes must actually pack (disk grows by frames, not by writes).
#[test]
fn open_frame_rewrites_never_lose_acknowledged_writes_3k_seeds() {
    use crate::wal::StorageBackend;
    let prefix = b"ag:open:";
    for seed in 0..3_000u64 {
        let mut rng = Rng::new(seed ^ 0x0F3A_11CE);
        let mut disk = Arc::new(SimBackend::new(1));
        let mut acked: Vec<(Vec<u8>, MemoryId, Vec<u8>)> = Vec::new();
        let mut recovered = None;
        for life in 0..2u64 {
            let flaky = Arc::new(FlakySync { inner: Arc::clone(&disk), fail: false.into(), heals_after: None });
            let cfg = WalConfig {
                num_lanes: 1,
                enable_parity: rng.next_u64().is_multiple_of(2),
                bg_flush_interval: Duration::from_millis(10),
                arena_capacity: 64 * 1024,
            };
            let engine = match recovered.take() {
                None => WalEngine::new(Arc::clone(&flaky), cfg),
                Some(r) => WalEngine::from_recovered(Arc::clone(&flaky), cfg, r),
            };
            let n = (rng.next_u64() % 60) as usize + 1;
            let mut pending: Vec<(Vec<u8>, MemoryId, Vec<u8>)> = Vec::new();
            for i in 0..n {
                let key = format!("ag:open:{life}:{i}").into_bytes();
                let len = 20 + (rng.next_u64() % 400) as usize;
                let val: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
                let (id, tok) = engine.put(0, prefix, &key, &val, Some(i as u64), None).unwrap();
                // Mix gated writes, ungated writes and background-style flushes so frames are
                // sealed both by in-place rewrites and by skipping an already-durable copy.
                match rng.next_u64() % 4 {
                    0 => pending.push((key, id, val)),
                    1 => {
                        pending.push((key, id, val));
                        engine.flush_and_sync_lane(0).unwrap();
                        acked.append(&mut pending);
                    }
                    _ => {
                        let (_, _) = engine.output_gate(tok, || ());
                        pending.push((key, id, val));
                        acked.append(&mut pending);
                    }
                }
            }
            pending.clear(); // never acknowledged: may or may not survive
            // Sealed frames carry >= 3.5 KB of records each and occupy one or two positions (a
            // frame that finished in its alternate slot leaves its base slot behind); every
            // lifetime adds a partly filled frame plus a torn tail from the previous crash.
            let frames = disk.lane_frame_count(0).unwrap();
            let enc_bytes: usize = acked.iter().map(|a| a.2.len() + 80).sum();
            let max_frames = 2 * enc_bytes.div_ceil(3_500) + 4 * (life as usize + 1);
            assert!(
                (frames as usize) <= max_frames,
                "seed {seed}: {frames} frames for {} small writes: writes are not packing",
                acked.len()
            );
            // Unacknowledged tail whose flush dies between pwrite and fdatasync.
            flaky.fail.store(true, std::sync::atomic::Ordering::SeqCst);
            for i in 0..(rng.next_u64() % 4) as usize + 1 {
                let key = format!("ag:open:{life}:x{i}").into_bytes();
                engine.put(0, prefix, &key, b"unacked", Some(0), None).unwrap();
                assert!(engine.flush_lane_for_commit(0).is_err());
            }
            let crashed = Arc::new(disk.crash_and_reboot(seed.wrapping_mul(31).wrapping_add(life)));
            drop(engine);
            let rec = WalEngine::recover(crashed.as_ref(), 1, 64 * 1024, true).unwrap();
            for (k, id, v) in &acked {
                assert!(rec.state.live_keys.contains_key(k), "seed {seed} life {life}: lost acked key");
                assert_eq!(rec.state.manifold.get(*id).unwrap().unwrap(), v.as_slice(), "seed {seed}");
            }
            recovered = Some(rec);
            disk = crashed;
        }
    }
}

/// Runs something in the middle of an `fdatasync`, before it has made anything durable.
struct DuringSync {
    inner: Arc<SimBackend>,
    hook: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    fail: std::sync::atomic::AtomicBool,
}

impl crate::wal::StorageBackend for DuringSync {
    fn write_frame(&self, l: u16, i: u64, f: &[u8; crate::wal::FRAME_SIZE]) -> std::io::Result<()> {
        self.inner.write_frame(l, i, f)
    }
    fn fdatasync_lane(&self, l: u16) -> std::io::Result<()> {
        // Only what is written by now is covered, as with a real one that is slow to return.
        let covered = self.inner.kill();
        if let Some(hook) = self.hook.lock().unwrap().take() {
            hook();
        }
        if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(std::io::Error::other("injected fdatasync failure"));
        }
        self.inner.settle(&covered, l);
        Ok(())
    }
    fn read_frame(&self, l: u16, i: u64, o: &mut [u8; crate::wal::FRAME_SIZE]) -> std::io::Result<bool> {
        self.inner.read_frame(l, i, o)
    }
    fn lane_frame_count(&self, l: u16) -> std::io::Result<u64> {
        self.inner.lane_frame_count(l)
    }
    fn write_parity_frame(&self, l: u16, s: u64, f: &[u8; crate::wal::FRAME_SIZE]) -> std::io::Result<()> {
        self.inner.write_parity_frame(l, s, f)
    }
    fn fdatasync_parity(&self, l: u16) -> std::io::Result<()> {
        self.inner.fdatasync_parity(l)
    }
    fn truncate_lane(&self, l: u16, data: u64, parity: u64) -> std::io::Result<()> {
        self.inner.truncate_lane(l, data, parity)
    }
    fn read_parity_frame(&self, l: u16, s: u64, o: &mut [u8; crate::wal::FRAME_SIZE]) -> std::io::Result<bool> {
        self.inner.read_parity_frame(l, s, o)
    }
}

/// Writes that only wait for the page cache go on during an `fdatasync`. Whenever the process
/// dies, every one of them that returned is there. Whenever the power goes, every write that waited
/// for the disk is, whatever happened to the unsynced frames. Syncs may also fail and be repeated.
#[test]
fn writes_during_a_sync_endanger_nothing_1k_seeds() {
    use std::sync::Mutex;
    use std::sync::atomic::Ordering::SeqCst;
    type Records = Vec<(Vec<u8>, Vec<u8>)>;
    let prefix = b"ag:open:";
    thread_local!(static SEED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) });
    let now = &SEED;
    let check = move |disk: &SimBackend, records: &Records, what: &str| {
        let rec = WalEngine::recover(disk, 1, 64 * 1024, true).unwrap();
        for (key, value) in records {
            let entry = rec.state.live_keys.get(key);
            let entry = entry.unwrap_or_else(|| panic!("seed {}, {what}: lost {}", now.get(), String::from_utf8_lossy(key)));
            let found = rec.state.manifold.get_at_locator(entry.locator.arena_id(), entry.locator.offset());
            assert_eq!(found.unwrap().1, &value[..], "{what}");
        }
        rec
    };
    for seed in 0..1_000u64 {
        SEED.set(seed);
        let mut rng = Rng::new(seed ^ 0x5EED_0F5C);
        let mut disk = Arc::new(SimBackend::new(1));
        let mut recovered = None;
        let mut durable = Records::new();
        for life in 0..3u64 {
            let backend = Arc::new(DuringSync {
                inner: Arc::clone(&disk),
                hook: Mutex::new(None),
                fail: false.into(),
            });
            let cfg = WalConfig {
                num_lanes: 1,
                enable_parity: rng.next_u64().is_multiple_of(2),
                bg_flush_interval: Duration::from_millis(10),
                arena_capacity: 64 * 1024,
            };
            let engine = Arc::new(match recovered.take() {
                None => WalEngine::new(Arc::clone(&backend), cfg),
                Some(r) => WalEngine::from_recovered(Arc::clone(&backend), cfg, r),
            });
            let written = Arc::new(Mutex::new(durable.clone()));
            let names = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            // Some small ones that share a frame, some that fill it and some that need several.
            let longest = [60, 400, 1_700, 6_000][(rng.next_u64() % 4) as usize];
            let write_some = {
                let (engine, written) = (Arc::downgrade(&engine), Arc::clone(&written));
                move |rng: &mut Rng| {
                    let engine = engine.upgrade().unwrap();
                    for _ in 0..rng.next_u64() % 6 {
                        let name = names.fetch_add(1, SeqCst);
                        let key = format!("ag:open:{life}:{name}").into_bytes();
                        let len = 1 + rng.next_u64() as usize % longest;
                        let value: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
                        let (_, token) = engine.put(0, prefix, &key, &value, None, None).unwrap();
                        engine.wait_written(token).unwrap();
                        written.lock().unwrap().push((key, value));
                    }
                }
            };
            for _ in 0..1 + rng.next_u64() % 12 {
                write_some(&mut rng);
                let mut covered = written.lock().unwrap().clone();
                if !rng.next_u64().is_multiple_of(3) {
                    let (write_some, written) = (write_some.clone(), Arc::clone(&written));
                    let (inner, before) = (Arc::clone(&disk), durable.clone());
                    let mut rng = Rng::new(rng.next_u64());
                    *backend.hook.lock().unwrap() = Some(Box::new(move || {
                        write_some(&mut rng);
                        check(&inner.kill(), &written.lock().unwrap(), "killed during a sync");
                        let after = inner.crash_and_reboot(rng.next_u64());
                        check(&after, &before, "power cut during a sync");
                    }));
                }
                let fail = rng.next_u64().is_multiple_of(5);
                backend.fail.store(fail, SeqCst);
                let synced = engine.flush_and_sync_lane(0);
                if synced.is_ok() {
                    durable.append(&mut covered.split_off(durable.len()));
                }
                *backend.hook.lock().unwrap() = None;
                check(&disk.kill(), &written.lock().unwrap(), "killed");
                check(&disk.crash_and_reboot(rng.next_u64()), &durable, "power cut");
            }
            write_some(&mut rng);
            let after = Arc::new(if rng.next_u64().is_multiple_of(2) {
                durable = written.lock().unwrap().clone();
                disk.kill()
            } else {
                disk.crash_and_reboot(rng.next_u64())
            });
            recovered = Some(check(&after, &durable, "between lives"));
            disk = after;
        }
    }
}

/// Exercise public DB replay, including state that WAL-only oracles cannot see.
#[test]
fn crash_reopen_preserves_binary_values_and_decay() {
    use crate::db::{KibanOmega, KibanOmegaOptions};
    for seed in 1..=32u64 {
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: seed & 1 != 0,
            arena_capacity: 128 * 1024,
            ..Default::default()
        };
        let disk = Arc::new(SimBackend::new(2));
        let db = KibanOmega::open_with_backend(disk.clone(), opts.clone()).unwrap();
        let agents = [0, 8193]; // seqlock and shard lookup paths
        let mut records = Vec::new();
        let mut rng = Rng(seed);
        for agent in agents {
            for i in 0..14 {
                let key = format!("config/{agent}/{i}");
                let mut bytes = vec![0; if i == 0 { 8193 } else { 73 }];
                for byte in &mut bytes {
                    *byte = rng.next_u64() as u8;
                }
                let lane = (agent % 2) as u16;
                db.put_key(lane, key.as_bytes(), b"obsolete").unwrap();
                db.put_key(lane, key.as_bytes(), &bytes).unwrap();
                let s = 0.125 + (rng.next_u64() % 1000) as f64;
                let t = 1_700_000_000.25 + i as f64 * 1234.5;
                let (id, _) = db.put_new(agent, s, t, &bytes).unwrap();
                records.push((key, id, bytes));
            }
        }
        db.sync_all().unwrap();
        let snapshot = |db: &KibanOmega<SimBackend>| {
            agents.map(|agent| {
                let entries = db.top_important(agent, 10);
                assert_eq!(entries.len(), 10);
                entries
                    .into_iter()
                    .map(|e| (e.rank, e.s0.to_bits(), e.t0.to_bits(), e.locator))
                    .collect::<Vec<_>>()
            })
        };
        let expected = snapshot(&db);
        let mut backend = disk;
        let mut live = db;
        for round in 0..2 {
            if round == 1 {
                assert!(live.compact().lthash_verified);
            }
            backend = Arc::new(backend.crash_and_reboot(seed + round));
            live = KibanOmega::open_with_backend(backend.clone(), opts.clone()).unwrap();
            for (key, id, bytes) in &records {
                assert!(
                    live.get_key(key.as_bytes()).as_ref() == Some(bytes),
                    "seed {seed} round {round} key {key}"
                );
                assert!(
                    live.get_id(*id).unwrap().as_ref() == Some(bytes),
                    "seed {seed} round {round} id {id:?}"
                );
            }
            assert_eq!(snapshot(&live), expected, "seed {seed} round {round}");
        }
    }
}

#[test]
fn margit_failed_sync_holds_causal_output_until_retry() {
    use crate::db::{KibanOmega, KibanOmegaOptions};
    use crate::wal::CausalTokenVec;
    use std::sync::{atomic::Ordering, mpsc};

    let backend = Arc::new(FlakySync {
        inner: Arc::new(SimBackend::new(2)),
        fail: false.into(),
        heals_after: None,
    });
    let opts = KibanOmegaOptions {
        num_lanes: 2,
        ..Default::default()
    };
    let db = Arc::new(KibanOmega::open_with_backend(backend.clone(), opts.clone()).unwrap());
    let a = db.put_key(0, b"a", b"first").unwrap();
    db.sync_all().unwrap();
    let b = db.put_key(1, b"b", b"second").unwrap();
    let mut deps = CausalTokenVec::from_token(a);
    deps.record_token(b);
    backend.fail.store(true, Ordering::SeqCst);
    assert!(db.sync_all().is_err());
    assert!(db.wal().is_durable(a));
    assert!(!db.wal().is_durable(b));
    let (tx, rx) = mpsc::channel();
    let writer = db.clone();
    let gate = std::thread::spawn(move || {
        writer.output_gate(&deps, || tx.send(()).unwrap());
    });
    assert_eq!(rx.recv_timeout(Duration::from_millis(30)), Err(mpsc::RecvTimeoutError::Timeout));
    backend.fail.store(false, Ordering::SeqCst);
    db.sync_all().unwrap();
    rx.recv_timeout(Duration::from_secs(60)).unwrap();
    gate.join().unwrap();
    let after = Arc::new(backend.inner.crash_and_reboot(17));
    let reopened = KibanOmega::open_with_backend(after, opts).unwrap();
    assert_eq!(reopened.get_key(b"a").unwrap(), b"first");
    assert_eq!(reopened.get_key(b"b").unwrap(), b"second");
}
