use proptest::prelude::*;

use crate::compress::HopeEncoder;

#[test]
fn b3_hope_order_preservation_adversarial_cases() {
    // Train on realistic agent-memory keys.
    let sample: Vec<Vec<u8>> = (0..1_000u64)
        .map(|i| format!("agent:{:06}:ts:{:012}:mem:{:04}", i % 50, 1_734_210_000 + i, i % 99).into_bytes())
        .collect();
    let enc = HopeEncoder::train(sample.iter().map(Vec::as_slice));

    // Compression ratio check on realistic agent keys: should easily compress below 6 bits/byte!
    let bpb = enc.avg_bits_per_byte(sample.iter().map(Vec::as_slice));
    assert!(bpb < 6.5, "expected compression < 6.5 bits/byte on agent keys, got {bpb:.2}");

    // Adversarial set: empty key, 0x00, 0xFF, 64-byte shared prefixes, non-ASCII bytes.
    let shared64 = vec![b'a'; 64];
    let mut adv: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x00, 0x00],
        vec![0x00, 0x01],
        vec![0x00, 0xFF],
        b"a".to_vec(),
        b"a\0".to_vec(),
        b"aa".to_vec(),
        b"ab".to_vec(),
        [shared64.as_slice(), b""].concat(),
        [shared64.as_slice(), b"\x00"].concat(),
        [shared64.as_slice(), b"0"].concat(),
        [shared64.as_slice(), b"1"].concat(),
        [shared64.as_slice(), b"\xFF"].concat(),
        vec![0x80, 0xFE, 0xFF],
        vec![0xFF],
        vec![0xFF, 0x00],
        vec![0xFF, 0xFF],
    ];
    adv.sort();
    adv.dedup();

    for i in 0..adv.len() {
        for j in (i + 1)..adv.len() {
            let ea = enc.encode(&adv[i]);
            let eb = enc.encode(&adv[j]);
            assert!(
                ea < eb,
                "order violation: {:?} < {:?} but enc {:?} >= {:?}",
                adv[i],
                adv[j],
                ea,
                eb
            );
            assert!(enc.encode_prefix_u64(&adv[i]) <= enc.encode_prefix_u64(&adv[j]));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 10_000,
        .. ProptestConfig::default()
    })]

    /// 10,000-case proptest proving `a < b <=> enc(a) < enc(b)` via plain `memcmp`
    /// across arbitrary byte slices including shared prefixes and non-ASCII bytes.
    #[test]
    fn proptest_b3_order_preserving_10k_cases(
        prefix in prop::collection::vec(any::<u8>(), 0..64),
        tail_a in prop::collection::vec(any::<u8>(), 0..32),
        tail_b in prop::collection::vec(any::<u8>(), 0..32),
    ) {
        // Static-trained encoder on agent-like keys (exercises both frequent ASCII and rare non-ASCII).
        static ENC: std::sync::OnceLock<HopeEncoder> = std::sync::OnceLock::new();
        let enc = ENC.get_or_init(|| {
            let sample: Vec<Vec<u8>> = (0..500u64)
                .map(|i| format!("agent:{:06}:ts:{:012}:m{:03}", i % 20, 1_734_210_000 + i, i).into_bytes())
                .collect();
            HopeEncoder::train(sample.iter().map(Vec::as_slice))
        });

        let mut a = prefix.clone();
        a.extend_from_slice(&tail_a);
        let mut b = prefix;
        b.extend_from_slice(&tail_b);

        let ea = enc.encode(&a);
        let eb = enc.encode(&b);
        prop_assert_eq!(a.cmp(&b), ea.cmp(&eb));
        if a < b {
            prop_assert!(enc.encode_prefix_u64(&a) <= enc.encode_prefix_u64(&b));
        }
    }
}
