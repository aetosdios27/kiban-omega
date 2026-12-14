use std::sync::Arc;
use std::thread;

use crate::algebra::{
    BloomSummary, ConcreteKeySet, CoreHlc, GaloisConnection, HlcStamp, JoinSemilattice,
    KeyInterval, KeySetGalois, KeySetSummary, PrefixBitmask, SealedHorizon, TopKLattice,
    ValueLocator,
};

/// Simple deterministic xorshift64* PRNG for zero-dependency property testing.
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

    fn next_key(&mut self, max_len: usize) -> Vec<u8> {
        let len = (self.next_u64() as usize) % (max_len + 1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push((self.next_u64() & 0xFF) as u8);
        }
        out
    }
}

fn assert_semilattice_axioms<T: JoinSemilattice + std::fmt::Debug>(a: &T, b: &T, c: &T) {
    let bot = T::bottom();

    // Identity: a ⊔ ⊥ == a, ⊥ ⊔ a == a
    assert_eq!(a.join(&bot), *a, "right identity failed");
    assert_eq!(bot.join(a), *a, "left identity failed");

    // Idempotence: a ⊔ a == a
    assert_eq!(a.join(a), *a, "idempotence failed");

    // Commutativity: a ⊔ b == b ⊔ a
    assert_eq!(a.join(b), b.join(a), "commutativity failed");

    // Associativity: (a ⊔ b) ⊔ c == a ⊔ (b ⊔ c)
    assert_eq!(
        a.join(b).join(c),
        a.join(&b.join(c)),
        "associativity failed"
    );

    // join_assign matches join
    let mut m = a.clone();
    m.join_assign(b);
    assert_eq!(m, a.join(b), "join_assign mismatch");

    // Partial order consistency: a ⊑ (a ⊔ b) and b ⊑ (a ⊔ b)
    let ab = a.join(b);
    assert!(a.leq(&ab));
    assert!(b.leq(&ab));
}

#[test]
fn property_hlc_stamp_semilattice_and_total_order() {
    let mut rng = Rng::new(0xA1B2_C3D4);
    for _ in 0..1_000 {
        let a = HlcStamp::new(rng.next_u64() & HlcStamp::MAX_NS, (rng.next_u64() & 0x3FF) as u16);
        let b = HlcStamp::new(rng.next_u64() & HlcStamp::MAX_NS, (rng.next_u64() & 0x3FF) as u16);
        let c = HlcStamp::new(rng.next_u64() & HlcStamp::MAX_NS, (rng.next_u64() & 0x3FF) as u16);
        assert_semilattice_axioms(&a, &b, &c);
    }

    // Strict total order across distinct cores even at identical physical timestamps.
    let mut c0 = CoreHlc::new(0);
    let mut c1 = CoreHlc::new(1);
    let mut c1023 = CoreHlc::new(1023);

    let s0 = c0.next(1_000_000);
    let s1 = c1.next(1_000_000);
    let s1023 = c1023.next(1_000_000);
    assert!(s0 < s1);
    assert!(s1 < s1023);
    assert_eq!(s1023.hlc_ns(), 1_000_000);
    assert_eq!(s1023.core_id(), 1023);

    // Causal observation advances local logical clock.
    c0.observe(HlcStamp::new(5_000_000, 7));
    let s0_next = c0.next(1_000_000); // stale physical clock
    assert_eq!(s0_next.hlc_ns(), 5_000_001);
    assert_eq!(s0_next.core_id(), 0);
}

#[test]
fn property_key_interval_prefix_bloom_and_galois_homomorphism() {
    let mut rng = Rng::new(0xDEAD_BEEF_1234);

    // Empty Galois check: α(⊥) == ⊥
    assert_eq!(
        KeySetGalois::alpha(&ConcreteKeySet::bottom()),
        KeySetSummary::bottom()
    );

    for _ in 0..500 {
        let mut s1 = ConcreteKeySet::new();
        let mut s2 = ConcreteKeySet::new();
        let mut s3 = ConcreteKeySet::new();

        for _ in 0..(rng.next_u64() % 12) {
            s1.insert(rng.next_key(24));
        }
        for _ in 0..(rng.next_u64() % 12) {
            s2.insert(rng.next_key(24));
        }
        for _ in 0..(rng.next_u64() % 12) {
            s3.insert(rng.next_key(24));
        }

        // Semilattice axioms on concrete set and abstract summary.
        assert_semilattice_axioms(&s1, &s2, &s3);

        let a1 = KeySetGalois::alpha(&s1);
        let a2 = KeySetGalois::alpha(&s2);
        let a3 = KeySetGalois::alpha(&s3);
        assert_semilattice_axioms(&a1, &a2, &a3);
        assert_semilattice_axioms(&a1.interval, &a2.interval, &a3.interval);
        assert_semilattice_axioms(&a1.prefix_mask, &a2.prefix_mask, &a3.prefix_mask);
        assert_semilattice_axioms(&a1.bloom, &a2.bloom, &a3.bloom);

        // Galois homomorphism: α(c1 ⊔ c2) == α(c1) ⊔ α(c2)
        let concrete_join = s1.join(&s2);
        let alpha_of_join = KeySetGalois::alpha(&concrete_join);
        let join_of_alphas = a1.join(&a2);
        assert_eq!(
            alpha_of_join, join_of_alphas,
            "Galois homomorphism violated!"
        );

        // Soundness: every concrete key in c1 ⊔ c2 must pass `may_contain` on merged summary.
        assert!(KeySetGalois::is_sound(&concrete_join, &join_of_alphas));
        for k in &concrete_join.keys {
            assert!(join_of_alphas.may_contain(k));
        }
    }

    // Also test standalone types directly.
    let mut b1 = BloomSummary::<4>::bottom();
    let mut b2 = BloomSummary::<4>::bottom();
    b1.insert_key(b"alpha");
    b2.insert_key(b"beta");
    let bm = b1.join(&b2);
    assert!(bm.may_contain(b"alpha"));
    assert!(bm.may_contain(b"beta"));

    let mut p1 = PrefixBitmask::bottom();
    let mut p2 = PrefixBitmask::bottom();
    p1.insert_key(b"apple");
    p2.insert_key(b"zebra");
    let pm = p1.join(&p2);
    assert!(pm.may_contain(b"apricot"));
    assert!(pm.may_contain(b"zoo"));
    assert!(!pm.may_contain(b"mango"));

    let i1 = KeyInterval::singleton(b"b");
    let i2 = KeyInterval::singleton(b"e");
    let im = i1.join(&i2);
    assert!(im.may_contain(b"c"));
    assert!(!im.may_contain(b"a"));
    assert!(!im.may_contain(b"f"));
}

#[test]
fn property_topk_lattice_axioms_and_visibility() {
    let mut rng = Rng::new(0xCAFE_BABE_9999);

    let gen_topk = |rng: &mut Rng| -> TopKLattice<10> {
        let mut t = TopKLattice::<10>::bottom();
        let count = (rng.next_u64() % 20) as usize;
        for _ in 0..count {
            // Deliberately keep timestamp space small to force collisions & duplicates!
            let ts = (rng.next_u64() % 30) + 1;
            let core = (rng.next_u64() % 4) as u16;
            let loc = ValueLocator::new((rng.next_u64() % 8) as u32, rng.next_u64() % 1024);
            t.insert(HlcStamp::new(ts, core), loc);
        }
        t
    };

    for _ in 0..1_000 {
        let a = gen_topk(&mut rng);
        let b = gen_topk(&mut rng);
        let c = gen_topk(&mut rng);
        assert_semilattice_axioms(&a, &b, &c);

        // Verify strictly descending order invariant on merged result.
        let merged = a.join(&b).join(&c);
        let slice = merged.as_slice();
        for w in slice.windows(2) {
            assert!(
                (w[0].stamp, w[0].locator) > (w[1].stamp, w[1].locator),
                "TopKLattice descending invariant violated"
            );
        }

        // Verify snapshot visibility filter.
        let cutoff = HlcStamp::new(15, 0);
        let vis = merged.visible_at(cutoff);
        for e in vis.as_slice() {
            assert!(e.stamp <= cutoff);
        }
    }
}

#[test]
fn sealed_horizon_monotonic_and_snapshot_gc_watermark() {
    let horizon = Arc::new(SealedHorizon::new(4));
    assert_eq!(horizon.sealed_horizon(), HlcStamp::ZERO);

    horizon.publish(0, HlcStamp::new(100, 0));
    horizon.publish(1, HlcStamp::new(120, 1));
    horizon.publish(2, HlcStamp::new(90, 2));
    horizon.publish(3, HlcStamp::new(150, 3));

    assert_eq!(horizon.sealed_horizon(), HlcStamp::new(90, 2));
    assert!(horizon.is_sealed(HlcStamp::new(90, 2)));
    assert!(!horizon.is_sealed(HlcStamp::new(91, 0)));

    // Pin a snapshot at H = (90, 2).
    let snap = horizon.acquire_snapshot().expect("snapshot slot available");
    assert_eq!(snap.stamp(), HlcStamp::new(90, 2));

    // Advance all cores past 200; sealed_horizon advances, but gc_watermark stays pinned!
    horizon.publish(0, HlcStamp::new(200, 0));
    horizon.publish(1, HlcStamp::new(210, 1));
    horizon.publish(2, HlcStamp::new(220, 2));
    horizon.publish(3, HlcStamp::new(230, 3));

    assert_eq!(horizon.sealed_horizon(), HlcStamp::new(200, 0));
    assert_eq!(horizon.gc_watermark(), HlcStamp::new(90, 2));

    // Dropping the snapshot allows gc_watermark to catch up to sealed_horizon.
    drop(snap);
    assert_eq!(horizon.gc_watermark(), HlcStamp::new(200, 0));

    // Multi-threaded monotonicity stress test.
    let h_shared = Arc::new(SealedHorizon::new(4));
    let mut handles = Vec::new();
    for core_id in 0..4usize {
        let h = Arc::clone(&h_shared);
        handles.push(thread::spawn(move || {
            let mut hlc = CoreHlc::new(core_id as u16);
            for step in 1..=5_000u64 {
                let s = hlc.next(step * 10);
                h.publish(core_id, s);
            }
        }));
    }

    let mut prev_h = HlcStamp::ZERO;
    for _ in 0..5_000 {
        let cur_h = h_shared.sealed_horizon();
        assert!(cur_h >= prev_h, "sealed horizon regressed!");
        prev_h = cur_h;
    }

    for handle in handles {
        handle.join().unwrap();
    }
    assert!(h_shared.sealed_horizon() >= HlcStamp::new(50_000, 0));
}
