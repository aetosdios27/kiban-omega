use kiban_omega::{
    db::{KibanOmega, KibanOmegaOptions},
    integrity::LtHash,
    sim::SimBackend,
};
use std::{hint::black_box, sync::Arc, time::Instant};
fn main() {
    for round in 0..4 {
        for kind in ["wal", "full", "digest"] {
            let db = KibanOmega::open_with_backend(
                Arc::new(SimBackend::new(8)),
                KibanOmegaOptions {
                    num_lanes: 8,
                    arena_capacity: 8 << 20,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut val = [7u8; 64];
            let mut h = LtHash::zero();
            for i in 0..32768u64 {
                let k = i.to_le_bytes();
                db.put_key(0, &k, &val).unwrap();
            }
            db.sync_all().unwrap();
            let mut ns = Vec::with_capacity(65536);
            for i in 0..65536u64 {
                let k = (i.wrapping_mul(7919) % 32768).to_le_bytes();
                val[..8].copy_from_slice(&i.to_le_bytes());
                let t = Instant::now();
                match kind {
                    "wal" => {
                        black_box(db.wal().put(0, b"kv:", &k, &val, None, None).unwrap());
                    }
                    "full" => {
                        black_box(db.put_key(0, &k, &val).unwrap());
                    }
                    _ => {
                        h.remove_kv(black_box(&k), black_box(&[7u8; 64]));
                        h.insert_kv(black_box(&k), black_box(&val));
                        black_box(&h);
                    }
                }
                ns.push(t.elapsed().as_nanos());
            }
            ns.sort_unstable();
            println!("{round} {kind} {} {}", ns[32768], ns[64880]);
        }
    }
}
