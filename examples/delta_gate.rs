//! Trace model only. Synchronized seals at each quarter-epoch and immediate
//! publication, so there is no separate sealed backlog. No engine timings.
use kiban_omega::filter::monkey::hash_key_64;
fn next(s: &mut u64) -> usize {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s as usize
}
fn main() {
    let hashes: Vec<_> = (0..2_000_000u64)
        .map(|id| {
            let mut k = *b"kv:00000000";
            k[3..].copy_from_slice(&id.to_le_bytes());
            hash_key_64(&k).max(1)
        })
        .collect();
    for kib in [128usize, 256, 512] {
        let mut filter = vec![0u64; kib * 128];
        let mut dirty = vec![false; hashes.len()];
        let (mut writes, mut hits, mut fp, mut skipped) = (0u64, 0u64, 0u64, 0u64);
        for epoch in 1..=24u64 {
            let mut seeds: [u64; 8] = std::array::from_fn(|lane| epoch * 7919 + lane as u64);
            for i in 0..262144 {
                if i == 65536 {
                    filter.fill(0);
                    dirty.fill(false);
                }
                for (lane, s) in seeds.iter_mut().enumerate() {
                    let id = next(s) % 250000 * 8 + lane;
                    let h = hashes[id];
                    // Low five bits route to a shard, higher bits select its word.
                    let idx = h as usize & (filter.len() - 1);
                    let mask = (1u64 << ((h >> 32) & 63))
                        | (1u64 << ((h >> 38) & 63))
                        | (1u64 << ((h >> 44) & 63));
                    if next(s) % 100 < 10 {
                        filter[idx] |= mask;
                        dirty[id] = true;
                        writes += 1;
                    } else if filter[idx] & mask != mask {
                        assert!(!dirty[id], "false negative");
                        skipped += 1;
                    } else if dirty[id] {
                        hits += 1;
                    } else {
                        fp += 1;
                    }
                }
            }
        }
        let reads = hits + fp + skipped;
        assert_eq!((reads, writes), (45_296_752, 5_034_896));
        println!(
            "KiB={kib} reads={reads} writes={writes} delta_hits={hits} false_positives={fp} skipped={skipped} skip_pct={:.3}",
            100. * skipped as f64 / reads as f64
        );
    }
}
