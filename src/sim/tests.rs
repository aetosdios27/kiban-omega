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
        // Write enough frames across multiple stripes (syncing each frame so each
        // occupies its own 4 KiB frame across 1..3 stripes per lane).
        let num_frames = (rng.next_u64() % 7) as usize + 4; // 4..10 frames
        for f in 0..num_frames {
            let lane_id = (f % num_lanes) as u16;
            let key = format!("ag:ldc:k{f:03}").into_bytes();
            let val = vec![((seed + f as u64 * 37) & 0xFF) as u8; 128];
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
        assert!(rec_no_heal.durable_lsns[0] <= tear_frame);

        // With A1c GF(2^8) parity healing, recovery MUST heal the torn frame with 0 lost writes!
        let rec_healed = WalEngine::recover(&disk, num_lanes, 64 * 1024, true).unwrap();
        assert_eq!(
            rec_healed.frames_healed_by_parity, 1,
            "seed {seed}: expected exactly 1 healed frame"
        );
        assert_eq!(rec_healed.durable_lsns[0], lane0_frames);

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
