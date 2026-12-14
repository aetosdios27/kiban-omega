use crate::exec::{batch_galloping_sweep_u64, batch_transport_pipelined};
use crate::transport::TransportIndex;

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
}

#[test]
fn b8_sort_then_sweep_and_pipelined_transport_exact() {
    let mut rng = Rng::new(0xB800_5EEE);

    // 1. Test B8 sort-then-sweep on sorted u64 run against binary_search
    let mut run: Vec<u64> = (0..50_000).map(|_| rng.next_u64() & 0x0FFF_FFFF).collect();
    run.sort_unstable();
    run.dedup();

    let mut queries = Vec::with_capacity(2_048);
    for i in 0..2_048 {
        if i % 3 == 0 {
            queries.push(rng.next_u64() & 0x0FFF_FFFF); // random miss/hit
        } else {
            queries.push(run[(rng.next_u64() as usize) % run.len()]); // guaranteed hit
        }
    }

    let mut out = vec![None; queries.len()];
    let mut sbuf = Vec::new();
    let mut scratch = Vec::new();
    batch_galloping_sweep_u64(&run, &queries, &mut out, &mut sbuf, &mut scratch);

    for (i, &q) in queries.iter().enumerate() {
        assert_eq!(out[i], run.binary_search(&q).ok(), "mismatch at query {i}");
    }

    // 2. Test 16-way pipelined TransportIndex against single-key get()
    let items: Vec<(Vec<u8>, u32)> = run
        .iter()
        .take(20_000)
        .enumerate()
        .map(|(rank, &k)| (k.to_be_bytes().to_vec(), rank as u32))
        .collect();
    let idx = TransportIndex::build(&items, 1);
    let bkeys: Vec<Vec<u8>> = (0..512)
        .map(|i| {
            if i % 4 == 0 {
                0xFFFF_FFFF_FFFF_FFFFu64.to_be_bytes().to_vec()
            } else {
                items[(rng.next_u64() as usize) % items.len()].0.clone()
            }
        })
        .collect();
    let mut p_out = vec![None; bkeys.len()];
    batch_transport_pipelined(&idx, &bkeys, &mut p_out, |qi, loc| {
        items[loc as usize].0 == bkeys[qi]
    });
    for (qi, k) in bkeys.iter().enumerate() {
        let single = idx.get(k, |loc| items[loc as usize].0 == *k);
        assert_eq!(p_out[qi], single, "pipelined mismatch at qi={qi}");
    }
}
