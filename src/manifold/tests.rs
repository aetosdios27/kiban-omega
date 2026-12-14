use std::collections::HashMap;

use crate::manifold::memory_id::{MemoryId, crc32c_scalar, fast_crc32};
use crate::manifold::{ManifoldError, ValueManifold};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn fill_bytes(&mut self, out: &mut [u8]) {
        for ch in out.chunks_mut(8) {
            let b = self.next_u64().to_le_bytes();
            ch.copy_from_slice(&b[..ch.len()]);
        }
    }
}

#[test]
fn differential_crc32c_sse42_vs_scalar() {
    let mut rng = Rng::new(0xC2C3_2C00);
    for len in [0, 1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 63, 64, 255, 1024, 4099] {
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);
        assert_eq!(fast_crc32(&buf), crc32c_scalar(&buf), "crc32c mismatch for len={len}");
    }
}

#[test]
fn property_memory_id_packing_and_bitflip_detection() {
    let id = MemoryId::pack(
        MemoryId::MAX_EPOCH,
        MemoryId::MAX_ARENA,
        MemoryId::MAX_OFFSET,
        0xAB,
        0xDEAD_BEEF,
    );
    assert_eq!(id.epoch(), MemoryId::MAX_EPOCH);
    assert_eq!(id.arena_id(), MemoryId::MAX_ARENA);
    assert_eq!(id.offset(), MemoryId::MAX_OFFSET);
    assert_eq!(id.len_class(), 0xAB);
    assert_eq!(id.check_bits(), 0xDEAD_BEEF);

    let mut manifold = ValueManifold::with_arena_capacity(4096);
    let payload = b"agent memory: user prefers Rust 2024 with zero-copy reads";
    let real_id = manifold.put_new(payload);
    assert_eq!(manifold.get(real_id).unwrap(), Some(payload.as_slice()));

    // Flipping any bit in MemoryId must either return Ok(None) (out-of-range arena)
    // or an Err(IdMismatch | InvalidMagic | OutOfBounds | ChecksumMismatch), NEVER Ok(Some(_))!
    for bit in 0..128u32 {
        let forged = MemoryId(real_id.0 ^ (1u128 << bit));
        let res = manifold.get(forged);
        assert!(
            !matches!(res, Ok(Some(_))),
            "forged MemoryId (flipped bit {bit}) unexpectedly succeeded!"
        );
    }

    // Flipping a byte inside the stored payload must be caught by CRC32C!
    manifold.corrupt_byte_for_test(real_id.arena_id(), real_id.offset() as usize + 30);
    assert_eq!(manifold.get(real_id), Err(ManifoldError::ChecksumMismatch));
}

#[test]
fn property_manifold_put_delete_and_multi_generation_gc_relocation() {
    let mut rng = Rng::new(0xA46C_5EED);
    // Small 2 KB arenas to force frequent arena rolls and multi-generation GC.
    let mut manifold = ValueManifold::with_arena_capacity(2048);
    let mut expected: HashMap<MemoryId, Vec<u8>> = HashMap::new();
    let mut deleted: Vec<MemoryId> = Vec::new();

    for step in 0..600usize {
        let len = (rng.next_u64() as usize % 180) + 1;
        let mut val = vec![0u8; len];
        rng.fill_bytes(&mut val);

        let id = manifold.put_new(&val);
        expected.insert(id, val);

        // Delete ~65% of older entries to push arena live density below 40%.
        if step % 3 != 0 && expected.len() > 20 {
            let victim = *expected.keys().next().unwrap();
            assert!(manifold.delete(victim).unwrap());
            assert!(!manifold.delete(victim).unwrap()); // idempotent double-delete
            expected.remove(&victim);
            deleted.push(victim);
        }

        // Trigger GC sweep periodically.
        if step % 50 == 49 {
            manifold.advance_epoch();
            let stats = manifold.gc_sweep(0.40);
            for s in &stats {
                assert!(s.dead_bytes_reclaimed > 0);
            }
        }
    }

    // Force a second-generation GC relocation on an already-target arena to verify
    // multi-hop remap chains keep every MemoryId immutable and exact!
    let target_arenas: Vec<u32> = (0..manifold.num_arenas() as u32).collect();
    for a in target_arenas.into_iter().take(4) {
        let _ = manifold.gc_relocate_arena(a);
    }

    // Verify 100% of live MemoryIds still resolve with bit-exact payloads!
    assert_eq!(manifold.live_records(), expected.len());
    for (id, exp_val) in &expected {
        let got = manifold
            .get(*id)
            .expect("live MemoryId failed verification after GC")
            .expect("live MemoryId vanished after GC");
        assert_eq!(got, exp_val.as_slice());
    }

    // Verify 100% of deleted MemoryIds return Ok(None).
    for id in &deleted {
        assert_eq!(manifold.get(*id).unwrap(), None);
    }
}

#[test]
fn punch_hole_arena_reclaims_disk_blocks_with_zero_remap() {
    let dir = std::env::temp_dir().join(format!(
        "kiban_omega_punch_test_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("arena0.dat");

    let mut arena = crate::manifold::PunchHoleArena::create(&path, 0, 0).unwrap();
    let payload = [0x5Au8; 256];
    let mut ids = Vec::new();
    // Write 1024 records (~290 KB across ~73 4 KiB blocks).
    for _ in 0..1024 {
        ids.push(arena.put_new(&payload).unwrap());
    }
    arena.sync().unwrap();
    let before_bytes = arena.allocated_disk_bytes().unwrap();
    assert!(before_bytes > 0);

    // Delete the first 768 records (emptying ~54 full 4 KiB blocks -> punched!).
    for &id in &ids[..768] {
        assert!(arena.delete(id).unwrap());
    }
    arena.sync().unwrap();
    let after_bytes = arena.allocated_disk_bytes().unwrap();

    assert!(arena.holes_punched() > 40, "expected >40 punched 4KB holes, got {}", arena.holes_punched());
    assert!(
        after_bytes < before_bytes,
        "expected physical disk blocks to shrink: before={before_bytes}, after={after_bytes}"
    );
    assert_eq!(arena.remap_bytes_per_key(), 0.0);

    // Deleted IDs return None; surviving IDs return 100% verified payload.
    for &id in &ids[..768] {
        assert_eq!(arena.get(id).unwrap(), None);
    }
    for &id in &ids[768..] {
        assert_eq!(arena.get(id).unwrap().as_deref(), Some(payload.as_slice()));
    }

    let _ = std::fs::remove_dir_all(&dir);
}
