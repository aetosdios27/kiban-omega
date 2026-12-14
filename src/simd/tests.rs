//! Differential equivalence tests proving 100% bit-identical output across
//! Scalar, AVX2, AVX2+GFNI, and AVX-512 SIMD tiers.

use crate::simd::gf256::{
    gf256_inv, gf256_mul_acc, gf256_mul_acc_scalar, gf256_mul_scalar_byte, gf256_mul_slice,
    gf256_mul_slice_scalar, ldc_encode_parity, ldc_reconstruct_stripe, xor_assign,
    xor_assign_scalar,
};
use crate::simd::lthash::{
    LTHASH_LANES, lthash_add_assign, lthash_add_assign_scalar, lthash_sub_assign,
    lthash_sub_assign_scalar,
};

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
        for chunk in out.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

#[test]
fn differential_lthash_add_sub_all_tiers() {
    let mut rng = Rng::new(0x1122_3344_5566_7788);

    // Include adversarial wrap-around boundaries (0x0000, 0xFFFF, 0x8000, 0x7FFF).
    let mut a = [0u16; LTHASH_LANES];
    let mut b = [0u16; LTHASH_LANES];
    for i in 0..LTHASH_LANES {
        a[i] = match i % 4 {
            0 => 0xFFFF,
            1 => 0x0000,
            2 => 0x8000,
            _ => 0x7FFF,
        };
        b[i] = match i % 4 {
            0 => 0x0001,
            1 => 0xFFFF,
            2 => 0x8000,
            _ => 0x0001,
        };
    }

    for trial in 0..100 {
        if trial > 0 {
            for i in 0..LTHASH_LANES {
                a[i] = (rng.next_u64() & 0xFFFF) as u16;
                b[i] = (rng.next_u64() & 0xFFFF) as u16;
            }
        }

        // Reference scalar
        let mut ref_add = a;
        lthash_add_assign_scalar(&mut ref_add, &b);

        let mut ref_sub = a;
        lthash_sub_assign_scalar(&mut ref_sub, &b);

        // Dispatched
        let mut disp_add = a;
        lthash_add_assign(&mut disp_add, &b);
        assert_eq!(disp_add, ref_add, "dispatched add mismatch on trial {trial}");

        let mut disp_sub = a;
        lthash_sub_assign(&mut disp_sub, &b);
        assert_eq!(disp_sub, ref_sub, "dispatched sub mismatch on trial {trial}");

        // Explicit AVX2 check if host supports it
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut avx2_add = a;
            let mut avx2_sub = a;
            unsafe {
                crate::simd::lthash::lthash_add_assign_avx2(&mut avx2_add, &b);
                crate::simd::lthash::lthash_sub_assign_avx2(&mut avx2_sub, &b);
            }
            assert_eq!(avx2_add, ref_add);
            assert_eq!(avx2_sub, ref_sub);
        }

        // Explicit AVX-512 check if host supports it
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            let mut avx512_add = a;
            let mut avx512_sub = a;
            unsafe {
                crate::simd::lthash::lthash_add_assign_avx512(&mut avx512_add, &b);
                crate::simd::lthash::lthash_sub_assign_avx512(&mut avx512_sub, &b);
            }
            assert_eq!(avx512_add, ref_add);
            assert_eq!(avx512_sub, ref_sub);
        }

        // Group inverse property: (a + b) - b == a
        let mut roundtrip = ref_add;
        lthash_sub_assign(&mut roundtrip, &b);
        assert_eq!(roundtrip, a);
    }
}

#[test]
fn exhaustive_gf256_field_inverses_and_simd_differential() {
    // Verify multiplicative inverse for every non-zero element of GF(2^8).
    for a in 1u8..=255 {
        let inv = gf256_inv(a);
        assert_eq!(
            gf256_mul_scalar_byte(a, inv),
            1,
            "gf256_inv({a}) failed: got {inv}"
        );
    }

    // Exhaustive 256-byte input table across ALL 256 coefficients and varied lengths
    // (0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 4096, 4103).
    let mut rng = Rng::new(0x9988_7766_5544_3322);
    let test_lens = [0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 4096, 4103];

    for &len in &test_lens {
        let mut src = vec![0u8; len];
        let mut init_dst = vec![0u8; len];
        if len == 256 {
            for (i, b) in src.iter_mut().enumerate() {
                *b = i as u8;
            }
            rng.fill_bytes(&mut init_dst);
        } else {
            rng.fill_bytes(&mut src);
            rng.fill_bytes(&mut init_dst);
        }

        // Check XOR first.
        let mut ref_xor = init_dst.clone();
        xor_assign_scalar(&mut ref_xor, &src);
        let mut disp_xor = init_dst.clone();
        xor_assign(&mut disp_xor, &src);
        assert_eq!(disp_xor, ref_xor, "xor_assign mismatch for len={len}");

        // Check all 256 coefficients on len=256, and representative set on other lengths.
        let coeffs: Vec<u8> = if len == 256 {
            (0u8..=255).collect()
        } else {
            vec![0, 1, 2, 3, 7, 15, 0x57, 0x80, 0xAB, 0xFF]
        };

        for coeff in coeffs {
            let mut ref_acc = init_dst.clone();
            gf256_mul_acc_scalar(&mut ref_acc, &src, coeff);

            let mut disp_acc = init_dst.clone();
            gf256_mul_acc(&mut disp_acc, &src, coeff);
            assert_eq!(
                disp_acc, ref_acc,
                "dispatched gf256_mul_acc mismatch (len={len}, coeff={coeff})"
            );

            let mut ref_slice = vec![0u8; len];
            gf256_mul_slice_scalar(&mut ref_slice, &src, coeff);
            let mut disp_slice = vec![0u8; len];
            gf256_mul_slice(&mut disp_slice, &src, coeff);
            assert_eq!(
                disp_slice, ref_slice,
                "dispatched gf256_mul_slice mismatch (len={len}, coeff={coeff})"
            );

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut avx2_acc = init_dst.clone();
                unsafe {
                    crate::simd::gf256::gf256_mul_acc_avx2(&mut avx2_acc, &src, coeff);
                }
                assert_eq!(
                    avx2_acc, ref_acc,
                    "avx2 pshufb mismatch (len={len}, coeff={coeff})"
                );
            }

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("gfni")
            {
                let mut gfni_acc = init_dst.clone();
                let mut gfni_slice = vec![0u8; len];
                unsafe {
                    crate::simd::gf256::gf256_mul_acc_avx2_gfni(&mut gfni_acc, &src, coeff);
                    crate::simd::gf256::gf256_mul_slice_avx2_gfni(&mut gfni_slice, &src, coeff);
                }
                assert_eq!(
                    gfni_acc, ref_acc,
                    "avx2+gfni acc mismatch (len={len}, coeff={coeff})"
                );
                assert_eq!(
                    gfni_slice, ref_slice,
                    "avx2+gfni slice mismatch (len={len}, coeff={coeff})"
                );
            }
        }
    }
}

#[test]
fn ldc_parity_encode_and_reconstruct_any_lost_stripe() {
    let mut rng = Rng::new(0xFACE_B00C);
    let stripe_len = 4096;
    let k = 8usize;

    let mut stripes: Vec<Vec<u8>> = (0..k)
        .map(|_| {
            let mut v = vec![0u8; stripe_len];
            rng.fill_bytes(&mut v);
            v
        })
        .collect();

    let refs: Vec<&[u8]> = stripes.iter().map(|v| v.as_slice()).collect();
    let mut parity = vec![0u8; stripe_len];
    ldc_encode_parity(&refs, &mut parity);

    // Reconstruct every single stripe `0..k` and verify 100% bit-exact recovery.
    let mut recovered = vec![0u8; stripe_len];
    for missing in 0..k {
        let surviving: Vec<(usize, &[u8])> = stripes
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != missing)
            .map(|(i, v)| (i, v.as_slice()))
            .collect();
        ldc_reconstruct_stripe(missing, &surviving, &parity, &mut recovered);
        assert_eq!(
            recovered, stripes[missing],
            "failed to reconstruct stripe {missing}"
        );
    }

    // Mutating 1 bit in a surviving stripe causes reconstruction to differ (integrity check).
    stripes[0][1337] ^= 0x01;
    let surviving: Vec<(usize, &[u8])> = stripes
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != 3)
        .map(|(i, v)| (i, v.as_slice()))
        .collect();
    ldc_reconstruct_stripe(3, &surviving, &parity, &mut recovered);
    assert_ne!(recovered, stripes[3]);
}

#[test]
fn differential_b7_bitweaving_avx2_vs_scalar() {
    use crate::simd::bitweaving::{
        BitWeavingBlock256, BitWeavingTable, probe_block256, probe_block256_scalar,
    };

    let mut rng = Rng::new(0xB7_B17E_0001);
    let mut fps = vec![0u8; 4_096 + 73];
    rng.fill_bytes(&mut fps);

    // Block-level differential check across all 256 target fingerprints.
    let blk = BitWeavingBlock256::from_bytes(&fps[..256]);
    for target in 0u8..=255 {
        let ref_m = probe_block256_scalar(&blk, target);
        let disp_m = probe_block256(&blk, target);
        assert_eq!(disp_m, ref_m, "BitWeaving mismatch for target={target}");
    }

    // Table-level exact slot verification against horizontal scan.
    let tbl = BitWeavingTable::from_fingerprints(&fps);
    for target in [0u8, 1, 42, 128, 255, fps[0], fps[fps.len() - 1]] {
        let expected: Vec<usize> = fps
            .iter()
            .enumerate()
            .filter(|&(_, &b)| b == target)
            .map(|(i, _)| i)
            .collect();
        let mut got = Vec::new();
        tbl.for_each_match(target, |idx| got.push(idx));
        assert_eq!(got, expected);
        assert_eq!(tbl.count_matches(target) as usize, expected.len());
    }
}
