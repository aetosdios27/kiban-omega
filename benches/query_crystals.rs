//! Honest interleaved warm & cold benchmarks for A3 (Time-Invariant Decay Ranking)
//! and A2 (Query Crystals) against fair indexed baselines (primary) and naive
//! baselines (secondary).
//!
//! Protocol:
//! - Pre-generated interleaved op stream: 10 reads per 1 write.
//! - Every read copies ALL K=10 entries (all fields: s0, t0, rank, stamp, locator / key)
//!   into a caller buffer and folds every field into a checksum.
//! - Batched timing (batch size = 64 ops) reported as per-op ns (p50/p99/p999).
//! - Warm single-agent (1 prefix) AND Cold many-prefix (100,000 agents, random prefix
//!   selection) measured and reported separately.

use std::collections::{BTreeMap, HashMap};
use std::hint::black_box;
use std::time::Instant;

use kiban_omega::algebra::{BloomSummary, CoreHlc, HlcStamp, ValueLocator};
use kiban_omega::crystal::{
    BaseEntry, CrystalRegistry, CrystalWrite, DecayNamespace, DecayTopK, DecayTopKEntry,
    InlineKey, RankKey, TopKItem, naive_decay_topk,
};

const BATCH_SIZE: usize = 64;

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

    fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)).max(1e-9)
    }
}

fn percentiles_f64(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    (
        samples[n / 2],
        samples[(n * 99) / 100],
        samples[(n * 999) / 1000],
    )
}

#[inline]
fn fold_decay_buf(buf: &[DecayTopKEntry; 10], count: usize) -> u64 {
    let mut acc = 0u64;
    for e in &buf[..count] {
        acc ^= e.rank.0
            ^ e.s0.to_bits()
            ^ e.t0.to_bits()
            ^ e.stamp.as_u64()
            ^ e.locator.0;
    }
    acc
}

#[inline]
fn fold_topk_buf(buf: &[TopKItem; 10], count: usize) -> u64 {
    let mut acc = 0u64;
    for e in &buf[..count] {
        let kb = e.key.as_bytes();
        let k0 = kb.first().copied().unwrap_or(0) as u64;
        let kl = kb.last().copied().unwrap_or(0) as u64;
        acc ^= e.score ^ e.stamp.as_u64() ^ e.locator.0 ^ k0 ^ (kl << 8);
    }
    acc
}

fn main() {
    println!("=== A3 WARM (1 agent, interleaved 10R:1W, batch={BATCH_SIZE}, full 10-entry copy-out) ===");
    for &n in &[1_000usize, 10_000, 100_000] {
        bench_a3_warm(n);
    }

    println!("\n=== A3 COLD (100,000 agents, random agent per op, interleaved 10R:1W, batch={BATCH_SIZE}) ===");
    bench_a3_cold_many_prefixes(100_000);

    println!("\n=== A2 WARM (1 agent, N=10,000, interleaved 10R:1W, batch={BATCH_SIZE}, all 6 views) ===");
    bench_a2_warm(10_000);

    println!("\n=== A2 COLD (100,000 agents, random agent per op, interleaved 10R:1W, batch={BATCH_SIZE}) ===");
    bench_a2_cold_many_prefixes(100_000);
}

// ---------------------------------------------------------------------------
// A3: Warm single-agent (Crystal vs Fair BTreeMap Baseline vs Naive Rescore)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum A3Op {
    Read,
    Write {
        s0: f64,
        t0: f64,
        stamp: HlcStamp,
        loc: ValueLocator,
    },
}

fn bench_a3_warm(n: usize) {
    let mut rng = Rng::new(0xA3_1111 ^ (n as u64));
    let ns = DecayNamespace::from_half_life(86_400.0 * 7.0, 0.0);
    let mut hlc = CoreHlc::new(0);

    let mut crystal = DecayTopK::<10>::new(ns);
    let mut btree: BTreeMap<(RankKey, HlcStamp, ValueLocator), (f64, f64)> = BTreeMap::new();
    let mut raw: Vec<(f64, f64, HlcStamp, ValueLocator)> = Vec::with_capacity(n);

    for i in 0..n {
        let s0 = 0.01 + rng.next_f64_unit() * 100.0;
        let t0 = rng.next_f64_unit() * (86_400.0 * 30.0);
        let stamp = hlc.next((i as u64) + 1);
        let loc = ValueLocator::new(0, (i as u64) * 64);
        let rk = crystal.insert(s0, t0, stamp, loc);
        btree.insert((rk, stamp, loc), (s0, t0));
        raw.push((s0, t0, stamp, loc));
    }

    // Pre-generate interleaved op stream: 10 reads per 1 write (640 batches * 64 = 40,960 ops).
    let total_batches = 640usize;
    let total_ops = total_batches * BATCH_SIZE;
    let mut ops = Vec::with_capacity(total_ops);
    for step in 0..total_ops {
        if step % 11 == 10 {
            let s0 = 0.01 + rng.next_f64_unit() * 100.0;
            let t0 = (86_400.0 * 30.0) + rng.next_f64_unit() * 86_400.0;
            let stamp = hlc.next((n + step + 1) as u64);
            let loc = ValueLocator::new(1, step as u64);
            ops.push(A3Op::Write { s0, t0, stamp, loc });
        } else {
            ops.push(A3Op::Read);
        }
    }

    // 1. Run DecayTopK<10> crystal on op stream
    let mut crystal_read_batches = Vec::new();
    let mut crystal_write_batches = Vec::new();
    let mut crystal_checksum = 0u64;
    let mut caller_buf = [DecayTopKEntry::EMPTY; 10];
    {
        let mut r_acc_ns = 0u64;
        let mut r_cnt = 0usize;
        let mut w_acc_ns = 0u64;
        let mut w_cnt = 0usize;

        for op in &ops {
            match *op {
                A3Op::Read => {
                    let t = Instant::now();
                    let k = black_box(&crystal).copy_top_k(&mut caller_buf);
                    crystal_checksum ^= fold_decay_buf(&caller_buf, k);
                    r_acc_ns += t.elapsed().as_nanos() as u64;
                    r_cnt += 1;
                    if r_cnt == BATCH_SIZE {
                        crystal_read_batches.push(r_acc_ns as f64 / BATCH_SIZE as f64);
                        r_acc_ns = 0;
                        r_cnt = 0;
                    }
                }
                A3Op::Write { s0, t0, stamp, loc } => {
                    let t = Instant::now();
                    black_box(crystal.insert(s0, t0, stamp, loc));
                    w_acc_ns += t.elapsed().as_nanos() as u64;
                    w_cnt += 1;
                    if w_cnt == BATCH_SIZE {
                        crystal_write_batches.push(w_acc_ns as f64 / BATCH_SIZE as f64);
                        w_acc_ns = 0;
                        w_cnt = 0;
                    }
                }
            }
        }
    }

    // 2. Run Fair Baseline (BTreeMap<RankKey, Entry> maintained on write, .iter().rev().take(10))
    let mut btree_read_batches = Vec::new();
    let mut btree_write_batches = Vec::new();
    let mut btree_checksum = 0u64;
    {
        let mut r_acc_ns = 0u64;
        let mut r_cnt = 0usize;
        let mut w_acc_ns = 0u64;
        let mut w_cnt = 0usize;

        for op in &ops {
            match *op {
                A3Op::Read => {
                    let t = Instant::now();
                    let mut idx = 0usize;
                    for (&(rk, st, loc), &(s0, t0)) in black_box(&btree).iter().rev().take(10) {
                        caller_buf[idx] = DecayTopKEntry {
                            rank: rk,
                            s0,
                            t0,
                            stamp: st,
                            locator: loc,
                        };
                        idx += 1;
                    }
                    btree_checksum ^= fold_decay_buf(&caller_buf, idx);
                    r_acc_ns += t.elapsed().as_nanos() as u64;
                    r_cnt += 1;
                    if r_cnt == BATCH_SIZE {
                        btree_read_batches.push(r_acc_ns as f64 / BATCH_SIZE as f64);
                        r_acc_ns = 0;
                        r_cnt = 0;
                    }
                }
                A3Op::Write { s0, t0, stamp, loc } => {
                    let t = Instant::now();
                    let rk = ns.rank_key(s0, t0);
                    black_box(btree.insert((rk, stamp, loc), (s0, t0)));
                    w_acc_ns += t.elapsed().as_nanos() as u64;
                    w_cnt += 1;
                    if w_cnt == BATCH_SIZE {
                        btree_write_batches.push(w_acc_ns as f64 / BATCH_SIZE as f64);
                        w_acc_ns = 0;
                        w_cnt = 0;
                    }
                }
            }
        }
    }

    // 100% payload verification across the ENTIRE interleaved op stream!
    assert_eq!(
        crystal_checksum, btree_checksum,
        "A3 warm checksum mismatch between Crystal and Fair BTreeMap at N={n}!"
    );

    // 3. Secondary baseline: Naive Rescore + Min-Heap (read-only sample on final N)
    let now = 86_400.0 * 45.0;
    let naive_iters = match n {
        1_000 => 400,
        10_000 => 100,
        _ => 20,
    };
    let mut naive_samples = Vec::with_capacity(naive_iters);
    for _ in 0..naive_iters {
        let t = Instant::now();
        let res = naive_decay_topk(black_box(&raw), ns.lambda(), now, 10);
        naive_samples.push(t.elapsed().as_nanos() as f64);
        black_box(res);
    }

    let (cr50, cr99, cr999) = percentiles_f64(&mut crystal_read_batches);
    let (cw50, cw99, cw999) = percentiles_f64(&mut crystal_write_batches);
    let (br50, br99, br999) = percentiles_f64(&mut btree_read_batches);
    let (bw50, bw99, bw999) = percentiles_f64(&mut btree_write_batches);
    let (nr50, nr99, nr999) = percentiles_f64(&mut naive_samples);

    let crystal_mem = std::mem::size_of_val(&crystal);
    // Approximate BTreeMap memory: ~64 bytes/entry (key 24B + val 16B + B-tree node overhead ~24B)
    let btree_mem = btree.len() * 64;

    println!("N = {n}:");
    println!(
        "  Fair BTreeMap | read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | mem ~ {} B",
        br50, br99, br999, bw50, bw99, bw999, btree_mem
    );
    println!(
        "  DecayTopK<10> | read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | mem = {} B | vs BTreeMap: {:.2}x read, {:.2}x write",
        cr50,
        cr99,
        cr999,
        cw50,
        cw99,
        cw999,
        crystal_mem,
        br50 / cr50.max(0.1),
        bw50 / cw50.max(0.1)
    );
    println!(
        "  Naive Rescore | read p50/p99/p999 = {:8.0} / {:8.0} / {:8.0} ns (secondary)",
        nr50, nr99, nr999
    );
}

// ---------------------------------------------------------------------------
// A3: Cold many-prefix (100,000 agents, random agent per op)
// ---------------------------------------------------------------------------

fn bench_a3_cold_many_prefixes(num_agents: usize) {
    let mut rng = Rng::new(0xA3_C01D);
    let ns = DecayNamespace::from_half_life(86_400.0 * 7.0, 0.0);
    let mut hlc = CoreHlc::new(0);

    // 100k agents × 16 memories each -> ~41.6 MB for Crystals alone (exceeds L3 cache!).
    let mut crystals: Vec<DecayTopK<10>> = (0..num_agents).map(|_| DecayTopK::<10>::new(ns)).collect();
    type RankBTree = BTreeMap<(RankKey, HlcStamp, ValueLocator), (f64, f64)>;
    let mut btrees: Vec<RankBTree> = (0..num_agents).map(|_| BTreeMap::new()).collect();

    for a in 0..num_agents {
        for j in 0..16u64 {
            let s0 = 0.1 + rng.next_f64_unit() * 50.0;
            let t0 = rng.next_f64_unit() * 86_400.0;
            let stamp = hlc.next((a as u64) * 32 + j + 1);
            let loc = ValueLocator::new(0, (a as u64) * 32 + j);
            let rk = crystals[a].insert(s0, t0, stamp, loc);
            btrees[a].insert((rk, stamp, loc), (s0, t0));
        }
    }

    // Pre-generate 64,000 random-agent ops (10R:1W).
    let total_ops = 64_000usize;
    let mut ops: Vec<(usize, A3Op)> = Vec::with_capacity(total_ops);
    for step in 0..total_ops {
        let agent = (rng.next_u64() as usize) % num_agents;
        if step % 11 == 10 {
            let s0 = 0.1 + rng.next_f64_unit() * 50.0;
            let t0 = 86_400.0 + rng.next_f64_unit() * 3600.0;
            let stamp = hlc.next(10_000_000 + step as u64);
            let loc = ValueLocator::new(1, step as u64);
            ops.push((agent, A3Op::Write { s0, t0, stamp, loc }));
        } else {
            ops.push((agent, A3Op::Read));
        }
    }

    let mut caller_buf = [DecayTopKEntry::EMPTY; 10];

    // Crystals cold
    let mut cr_batches = Vec::new();
    let mut cw_batches = Vec::new();
    let mut c_chk = 0u64;
    {
        let (mut ra, mut rc, mut wa, mut wc) = (0u64, 0usize, 0u64, 0usize);
        for &(a, op) in &ops {
            match op {
                A3Op::Read => {
                    let t = Instant::now();
                    let k = crystals[a].copy_top_k(&mut caller_buf);
                    c_chk ^= fold_decay_buf(&caller_buf, k);
                    ra += t.elapsed().as_nanos() as u64;
                    rc += 1;
                    if rc == BATCH_SIZE {
                        cr_batches.push(ra as f64 / BATCH_SIZE as f64);
                        ra = 0;
                        rc = 0;
                    }
                }
                A3Op::Write { s0, t0, stamp, loc } => {
                    let t = Instant::now();
                    black_box(crystals[a].insert(s0, t0, stamp, loc));
                    wa += t.elapsed().as_nanos() as u64;
                    wc += 1;
                    if wc == BATCH_SIZE {
                        cw_batches.push(wa as f64 / BATCH_SIZE as f64);
                        wa = 0;
                        wc = 0;
                    }
                }
            }
        }
    }

    // Fair BTreeMap cold
    let mut br_batches = Vec::new();
    let mut bw_batches = Vec::new();
    let mut b_chk = 0u64;
    {
        let (mut ra, mut rc, mut wa, mut wc) = (0u64, 0usize, 0u64, 0usize);
        for &(a, op) in &ops {
            match op {
                A3Op::Read => {
                    let t = Instant::now();
                    let mut idx = 0usize;
                    for (&(rk, st, loc), &(s0, t0)) in btrees[a].iter().rev().take(10) {
                        caller_buf[idx] = DecayTopKEntry {
                            rank: rk,
                            s0,
                            t0,
                            stamp: st,
                            locator: loc,
                        };
                        idx += 1;
                    }
                    b_chk ^= fold_decay_buf(&caller_buf, idx);
                    ra += t.elapsed().as_nanos() as u64;
                    rc += 1;
                    if rc == BATCH_SIZE {
                        br_batches.push(ra as f64 / BATCH_SIZE as f64);
                        ra = 0;
                        rc = 0;
                    }
                }
                A3Op::Write { s0, t0, stamp, loc } => {
                    let t = Instant::now();
                    let rk = ns.rank_key(s0, t0);
                    black_box(btrees[a].insert((rk, stamp, loc), (s0, t0)));
                    wa += t.elapsed().as_nanos() as u64;
                    wc += 1;
                    if wc == BATCH_SIZE {
                        bw_batches.push(wa as f64 / BATCH_SIZE as f64);
                        wa = 0;
                        wc = 0;
                    }
                }
            }
        }
    }

    assert_eq!(c_chk, b_chk, "A3 cold checksum mismatch!");
    let (cr50, cr99, cr999) = percentiles_f64(&mut cr_batches);
    let (cw50, cw99, cw999) = percentiles_f64(&mut cw_batches);
    let (br50, br99, br999) = percentiles_f64(&mut br_batches);
    let (bw50, bw99, bw999) = percentiles_f64(&mut bw_batches);

    println!(
        "  Fair BTreeMap | read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | total ~ {:.1} MB",
        br50,
        br99,
        br999,
        bw50,
        bw99,
        bw999,
        (num_agents * 16 * 64) as f64 / 1e6
    );
    println!(
        "  DecayTopK<10> | read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | total = {:.1} MB | vs BTreeMap: {:.2}x read, {:.2}x write",
        cr50,
        cr99,
        cr999,
        cw50,
        cw99,
        cw999,
        (num_agents * std::mem::size_of::<DecayTopK<10>>()) as f64 / 1e6,
        br50 / cr50.max(0.1),
        bw50 / cw50.max(0.1)
    );
}

// ---------------------------------------------------------------------------
// A2: Fair Indexed Alternative vs CrystalRegistry (Warm & Cold)
// ---------------------------------------------------------------------------

struct FairIndexedViews {
    by_recent: BTreeMap<(u64, ValueLocator, InlineKey), ()>,
    by_rank: BTreeMap<(u64, u64, ValueLocator, InlineKey), ()>,
    count: u64,
    latest_field: HashMap<InlineKey, (HlcStamp, ValueLocator)>,
    seen: BloomSummary<8>,
}

impl FairIndexedViews {
    fn new() -> Self {
        Self {
            by_recent: BTreeMap::new(),
            by_rank: BTreeMap::new(),
            count: 0,
            latest_field: HashMap::new(),
            seen: BloomSummary::default(),
        }
    }

    #[inline]
    fn apply_put(
        &mut self,
        key: &[u8],
        stamp: HlcStamp,
        loc: ValueLocator,
        rank: u64,
        field: &[u8],
    ) {
        let ik = InlineKey::from_slice(key);
        self.by_recent.insert((stamp.as_u64(), loc, ik), ());
        self.by_rank.insert((rank, stamp.as_u64(), loc, ik), ());
        self.count += 1;
        self.latest_field
            .insert(InlineKey::from_slice(field), (stamp, loc));
        self.seen.insert_key(key);
    }

    #[inline]
    fn read_all_6(
        &self,
        out_recent: &mut [TopKItem; 10],
        out_ranked: &mut [TopKItem; 10],
        probe_key: &[u8],
        probe_field: &[u8],
    ) -> u64 {
        let mut r_n = 0usize;
        for (&(st, loc, ik), _) in self.by_recent.iter().rev().take(10) {
            out_recent[r_n] = TopKItem {
                score: st,
                stamp: HlcStamp::from_u64(st),
                locator: loc,
                key: ik,
            };
            r_n += 1;
        }
        let mut rk_n = 0usize;
        for (&(sc, st, loc, ik), _) in self.by_rank.iter().rev().take(10) {
            out_ranked[rk_n] = TopKItem {
                score: sc,
                stamp: HlcStamp::from_u64(st),
                locator: loc,
                key: ik,
            };
            rk_n += 1;
        }
        let max_sc = out_ranked[0].score;
        let f_loc = self
            .latest_field
            .get(&InlineKey::from_slice(probe_field))
            .map(|x| x.1.0)
            .unwrap_or(0);
        let seen = self.seen.may_contain(probe_key) as u64;
        fold_topk_buf(out_recent, r_n)
            ^ fold_topk_buf(out_ranked, rk_n)
            ^ max_sc
            ^ self.count
            ^ f_loc
            ^ seen
    }

    fn approx_mem_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.by_recent.len() * 64
            + self.by_rank.len() * 72
            + self.latest_field.len() * 64
    }
}

#[derive(Clone)]
enum A2Op {
    Read {
        prefix: InlineKey,
        probe_key: InlineKey,
        probe_field: InlineKey,
    },
    Write {
        prefix: InlineKey,
        key: InlineKey,
        stamp: HlcStamp,
        loc: ValueLocator,
        rank: u64,
        field: InlineKey,
    },
}

fn bench_a2_warm(n: usize) {
    let mut rng = Rng::new(0xA2_2222);
    let mut hlc = CoreHlc::new(0);
    let ns = DecayNamespace::from_half_life(86_400.0, 0.0);
    let prefix = InlineKey::from_slice(b"agent:omega:");
    let fields = [
        InlineKey::from_slice(b"goal"),
        InlineKey::from_slice(b"plan"),
        InlineKey::from_slice(b"status"),
        InlineKey::from_slice(b"memory"),
    ];

    let mut reg = CrystalRegistry::new();
    let mut fair = FairIndexedViews::new();
    let mut base: Vec<BaseEntry> = Vec::with_capacity(n);

    for i in 0..n {
        let key_str = format!("agent:omega:m{:06}", i);
        let stamp = hlc.next((i as u64) + 1);
        let loc = ValueLocator::new(0, (i as u64) * 64);
        let rank = ns.rank_key(0.1 + rng.next_f64_unit() * 50.0, i as f64).0;
        let field = fields[i % fields.len()];

        let w = CrystalWrite {
            key: key_str.as_bytes(),
            prefix: prefix.as_bytes(),
            value: b"p",
            stamp,
            locator: loc,
            is_delete: false,
            rank_metric: Some(rank),
            field: Some(field.as_bytes()),
        };
        reg.apply_write(&w, false, i + 1, Vec::new);
        fair.apply_put(key_str.as_bytes(), stamp, loc, rank, field.as_bytes());
        base.push(BaseEntry {
            key: key_str.into_bytes(),
            stamp,
            locator: loc,
            is_delete: false,
            rank_metric: Some(rank),
            field: Some(field.as_bytes().to_vec()),
            decay_meta: None,
        });
    }

    // Interleaved op stream (10R:1W, 32,000 ops).
    let total_ops = 32_000usize;
    let mut ops = Vec::with_capacity(total_ops);
    for step in 0..total_ops {
        let field = fields[step % fields.len()];
        if step % 11 == 10 {
            let key = InlineKey::from_slice(format!("agent:omega:w{:06}", step).as_bytes());
            let stamp = hlc.next((n + step + 1) as u64);
            let loc = ValueLocator::new(1, step as u64);
            let rank = ns.rank_key(0.1 + rng.next_f64_unit() * 50.0, (n + step) as f64).0;
            ops.push(A2Op::Write {
                prefix,
                key,
                stamp,
                loc,
                rank,
                field,
            });
        } else {
            let probe = InlineKey::from_slice(
                format!("agent:omega:m{:06}", (rng.next_u64() as usize) % n).as_bytes(),
            );
            ops.push(A2Op::Read {
                prefix,
                probe_key: probe,
                probe_field: field,
            });
        }
    }

    let mut out_r = [TopKItem::EMPTY; 10];
    let mut out_rk = [TopKItem::EMPTY; 10];

    // 1. CrystalRegistry
    let mut cr_batches = Vec::new();
    let mut cw_batches = Vec::new();
    let mut c_chk = 0u64;
    let mut live_cnt = n;
    {
        let (mut ra, mut rc, mut wa, mut wc) = (0u64, 0usize, 0u64, 0usize);
        for op in &ops {
            match op {
                A2Op::Read {
                    prefix,
                    probe_key,
                    probe_field,
                } => {
                    let t = Instant::now();
                    let c = reg.get(prefix.as_bytes()).unwrap();
                    let rn = c.top_recent.as_deref().unwrap().copy_top_k(&mut out_r);
                    let rkn = c.top_ranked.as_deref().unwrap().copy_top_k(&mut out_rk);
                    let max_sc = c.max_by.as_deref().unwrap().top_k()[0].score;
                    let cnt = c.count.live();
                    let floc = c
                        .latest_per_field
                        .as_deref()
                        .unwrap()
                        .get_live(probe_field.as_bytes())
                        .map(|x| x.1.0)
                        .unwrap_or(0);
                    let seen = c
                        .seen_set
                        .as_deref()
                        .unwrap()
                        .may_contain(probe_key.as_bytes()) as u64;
                    c_chk ^= fold_topk_buf(&out_r, rn)
                        ^ fold_topk_buf(&out_rk, rkn)
                        ^ max_sc
                        ^ cnt
                        ^ floc
                        ^ seen;
                    ra += t.elapsed().as_nanos() as u64;
                    rc += 1;
                    if rc == BATCH_SIZE {
                        cr_batches.push(ra as f64 / BATCH_SIZE as f64);
                        ra = 0;
                        rc = 0;
                    }
                }
                A2Op::Write {
                    prefix,
                    key,
                    stamp,
                    loc,
                    rank,
                    field,
                } => {
                    live_cnt += 1;
                    let w = CrystalWrite {
                        key: key.as_bytes(),
                        prefix: prefix.as_bytes(),
                        value: b"p",
                        stamp: *stamp,
                        locator: *loc,
                        is_delete: false,
                        rank_metric: Some(*rank),
                        field: Some(field.as_bytes()),
                    };
                    let t = Instant::now();
                    reg.apply_write(black_box(&w), false, live_cnt, Vec::new);
                    wa += t.elapsed().as_nanos() as u64;
                    wc += 1;
                    if wc == BATCH_SIZE {
                        cw_batches.push(wa as f64 / BATCH_SIZE as f64);
                        wa = 0;
                        wc = 0;
                    }
                }
            }
        }
    }

    // 2. Fair Indexed Baseline
    let mut fr_batches = Vec::new();
    let mut fw_batches = Vec::new();
    let mut f_chk = 0u64;
    {
        let (mut ra, mut rc, mut wa, mut wc) = (0u64, 0usize, 0u64, 0usize);
        for op in &ops {
            match op {
                A2Op::Read {
                    probe_key,
                    probe_field,
                    ..
                } => {
                    let t = Instant::now();
                    f_chk ^= fair.read_all_6(
                        &mut out_r,
                        &mut out_rk,
                        probe_key.as_bytes(),
                        probe_field.as_bytes(),
                    );
                    ra += t.elapsed().as_nanos() as u64;
                    rc += 1;
                    if rc == BATCH_SIZE {
                        fr_batches.push(ra as f64 / BATCH_SIZE as f64);
                        ra = 0;
                        rc = 0;
                    }
                }
                A2Op::Write {
                    key,
                    stamp,
                    loc,
                    rank,
                    field,
                    ..
                } => {
                    let t = Instant::now();
                    fair.apply_put(key.as_bytes(), *stamp, *loc, *rank, field.as_bytes());
                    wa += t.elapsed().as_nanos() as u64;
                    wc += 1;
                    if wc == BATCH_SIZE {
                        fw_batches.push(wa as f64 / BATCH_SIZE as f64);
                        wa = 0;
                        wc = 0;
                    }
                }
            }
        }
    }

    assert_eq!(c_chk, f_chk, "A2 warm checksum mismatch between CrystalRegistry and FairIndexedViews!");

    // 3. Secondary baseline: Scratch recompute
    let mut scratch_samples = Vec::with_capacity(50);
    for _ in 0..50 {
        let t = Instant::now();
        let rebuilt = CrystalRegistry::rebuild_from_base(prefix.as_bytes(), black_box(&base), None);
        scratch_samples.push(t.elapsed().as_nanos() as f64);
        assert_eq!(rebuilt.count.live(), n as u64);
    }

    let (cr50, cr99, cr999) = percentiles_f64(&mut cr_batches);
    let (cw50, cw99, cw999) = percentiles_f64(&mut cw_batches);
    let (fr50, fr99, fr999) = percentiles_f64(&mut fr_batches);
    let (fw50, fw99, fw999) = percentiles_f64(&mut fw_batches);
    let (sr50, sr99, sr999) = percentiles_f64(&mut scratch_samples);

    let c_mem = reg.get(prefix.as_bytes()).unwrap().memory_bytes();
    let f_mem = fair.approx_mem_bytes();

    println!(
        "  Fair Indexed  | read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | mem ~ {} B",
        fr50, fr99, fr999, fw50, fw99, fw999, f_mem
    );
    println!(
        "  CrystalBundle | read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | mem = {} B | vs Fair: {:.2}x read, {:.2}x write",
        cr50,
        cr99,
        cr999,
        cw50,
        cw99,
        cw999,
        c_mem,
        fr50 / cr50.max(0.1),
        fw50 / cw50.max(0.1)
    );
    println!(
        "  Scratch Recomp| read p50/p99/p999 = {:8.0} / {:8.0} / {:8.0} ns (secondary)",
        sr50, sr99, sr999
    );
}

fn bench_a2_cold_many_prefixes(num_agents: usize) {
    let mut rng = Rng::new(0xA2_C01D);
    let mut hlc = CoreHlc::new(0);
    let ns = DecayNamespace::from_half_life(86_400.0, 0.0);
    let fields = [
        InlineKey::from_slice(b"goal"),
        InlineKey::from_slice(b"plan"),
    ];

    let mut reg = CrystalRegistry::with_capacity(num_agents);
    let mut fairs: HashMap<InlineKey, FairIndexedViews> = HashMap::with_capacity(num_agents);
    let mut prefixes = Vec::with_capacity(num_agents);

    for a in 0..num_agents {
        let p = InlineKey::from_slice(format!("ag:{:06}:", a).as_bytes());
        prefixes.push(p);
        let mut fv = FairIndexedViews::new();
        for j in 0..12usize {
            let k = InlineKey::from_slice(format!("ag:{:06}:k{:02}", a, j).as_bytes());
            let stamp = hlc.next((a as u64) * 16 + j as u64 + 1);
            let loc = ValueLocator::new(0, (a as u64) * 16 + j as u64);
            let rank = ns.rank_key(0.1 + rng.next_f64_unit() * 50.0, j as f64).0;
            let f = fields[j % fields.len()];
            let w = CrystalWrite {
                key: k.as_bytes(),
                prefix: p.as_bytes(),
                value: b"p",
                stamp,
                locator: loc,
                is_delete: false,
                rank_metric: Some(rank),
                field: Some(f.as_bytes()),
            };
            reg.apply_write(&w, false, j + 1, Vec::new);
            fv.apply_put(k.as_bytes(), stamp, loc, rank, f.as_bytes());
        }
        fairs.insert(p, fv);
    }

    let total_ops = 32_000usize;
    let mut ops = Vec::with_capacity(total_ops);
    for step in 0..total_ops {
        let a = (rng.next_u64() as usize) % num_agents;
        let p = prefixes[a];
        let f = fields[step % fields.len()];
        if step % 11 == 10 {
            let k = InlineKey::from_slice(format!("ag:{:06}:w{:05}", a, step).as_bytes());
            let stamp = hlc.next(10_000_000 + step as u64);
            let loc = ValueLocator::new(1, step as u64);
            let rank = ns.rank_key(0.1 + rng.next_f64_unit() * 50.0, 20.0 + step as f64).0;
            ops.push(A2Op::Write {
                prefix: p,
                key: k,
                stamp,
                loc,
                rank,
                field: f,
            });
        } else {
            let k = InlineKey::from_slice(format!("ag:{:06}:k05", a).as_bytes());
            ops.push(A2Op::Read {
                prefix: p,
                probe_key: k,
                probe_field: f,
            });
        }
    }

    let mut out_r = [TopKItem::EMPTY; 10];
    let mut out_rk = [TopKItem::EMPTY; 10];

    let mut cr_batches = Vec::new();
    let mut cw_batches = Vec::new();
    let mut c_chk = 0u64;
    {
        let (mut ra, mut rc, mut wa, mut wc) = (0u64, 0usize, 0u64, 0usize);
        for op in &ops {
            match op {
                A2Op::Read {
                    prefix,
                    probe_key,
                    probe_field,
                } => {
                    let t = Instant::now();
                    let c = reg.get(prefix.as_bytes()).unwrap();
                    let rn = c.top_recent.as_deref().unwrap().copy_top_k(&mut out_r);
                    let rkn = c.top_ranked.as_deref().unwrap().copy_top_k(&mut out_rk);
                    let max_sc = c.max_by.as_deref().unwrap().top_k()[0].score;
                    let cnt = c.count.live();
                    let floc = c
                        .latest_per_field
                        .as_deref()
                        .unwrap()
                        .get_live(probe_field.as_bytes())
                        .map(|x| x.1.0)
                        .unwrap_or(0);
                    let seen = c
                        .seen_set
                        .as_deref()
                        .unwrap()
                        .may_contain(probe_key.as_bytes()) as u64;
                    c_chk ^= fold_topk_buf(&out_r, rn)
                        ^ fold_topk_buf(&out_rk, rkn)
                        ^ max_sc
                        ^ cnt
                        ^ floc
                        ^ seen;
                    ra += t.elapsed().as_nanos() as u64;
                    rc += 1;
                    if rc == BATCH_SIZE {
                        cr_batches.push(ra as f64 / BATCH_SIZE as f64);
                        ra = 0;
                        rc = 0;
                    }
                }
                A2Op::Write {
                    prefix,
                    key,
                    stamp,
                    loc,
                    rank,
                    field,
                } => {
                    let w = CrystalWrite {
                        key: key.as_bytes(),
                        prefix: prefix.as_bytes(),
                        value: b"p",
                        stamp: *stamp,
                        locator: *loc,
                        is_delete: false,
                        rank_metric: Some(*rank),
                        field: Some(field.as_bytes()),
                    };
                    let t = Instant::now();
                    reg.apply_write(black_box(&w), false, 13, Vec::new);
                    wa += t.elapsed().as_nanos() as u64;
                    wc += 1;
                    if wc == BATCH_SIZE {
                        cw_batches.push(wa as f64 / BATCH_SIZE as f64);
                        wa = 0;
                        wc = 0;
                    }
                }
            }
        }
    }

    let mut fr_batches = Vec::new();
    let mut fw_batches = Vec::new();
    let mut f_chk = 0u64;
    {
        let (mut ra, mut rc, mut wa, mut wc) = (0u64, 0usize, 0u64, 0usize);
        for op in &ops {
            match op {
                A2Op::Read {
                    prefix,
                    probe_key,
                    probe_field,
                } => {
                    let t = Instant::now();
                    let fv = fairs.get(prefix).unwrap();
                    f_chk ^= fv.read_all_6(
                        &mut out_r,
                        &mut out_rk,
                        probe_key.as_bytes(),
                        probe_field.as_bytes(),
                    );
                    ra += t.elapsed().as_nanos() as u64;
                    rc += 1;
                    if rc == BATCH_SIZE {
                        fr_batches.push(ra as f64 / BATCH_SIZE as f64);
                        ra = 0;
                        rc = 0;
                    }
                }
                A2Op::Write {
                    prefix,
                    key,
                    stamp,
                    loc,
                    rank,
                    field,
                } => {
                    let t = Instant::now();
                    fairs
                        .get_mut(prefix)
                        .unwrap()
                        .apply_put(key.as_bytes(), *stamp, *loc, *rank, field.as_bytes());
                    wa += t.elapsed().as_nanos() as u64;
                    wc += 1;
                    if wc == BATCH_SIZE {
                        fw_batches.push(wa as f64 / BATCH_SIZE as f64);
                        wa = 0;
                        wc = 0;
                    }
                }
            }
        }
    }

    assert_eq!(c_chk, f_chk, "A2 cold checksum mismatch!");
    let (cr50, cr99, cr999) = percentiles_f64(&mut cr_batches);
    let (cw50, cw99, cw999) = percentiles_f64(&mut cw_batches);
    let (fr50, fr99, fr999) = percentiles_f64(&mut fr_batches);
    let (fw50, fw99, fw999) = percentiles_f64(&mut fw_batches);

    println!(
        "  Fair Indexed  | read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns",
        fr50, fr99, fr999, fw50, fw99, fw999
    );
    println!(
        "  CrystalBundle | read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | vs Fair: {:.2}x read, {:.2}x write",
        cr50,
        cr99,
        cr999,
        cw50,
        cw99,
        cw999,
        fr50 / cr50.max(0.1),
        fw50 / cw50.max(0.1)
    );
}
