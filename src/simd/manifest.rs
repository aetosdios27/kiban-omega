//! Which version of each core kernel runs on this CPU.
//!
//! The answers come from the `*_backend` functions that the kernels themselves dispatch on, so
//! the report cannot name one and run another. [`probe`] also runs each kernel once and compares
//! the result with that of its portable reference.

use crate::hardware::SimdTier::{self, *};

/// What is known about one kernel on this CPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KernelStatus {
    pub name: &'static str,
    /// What runs here.
    pub selected: SimdTier,
    /// The accelerated versions there are for this architecture.
    pub implemented: &'static [SimdTier],
    /// The CPU features that the least demanding of those needs.
    pub needs: &'static str,
    /// Whether a test run gave the result of the portable code. `None` if it was not run.
    pub matches_scalar: Option<bool>,
}

impl KernelStatus {
    /// Why the portable code runs, if it does.
    pub fn fallback_reason(&self) -> Option<String> {
        if self.selected != Scalar {
            None
        } else if self.implemented.is_empty() {
            Some("no accelerated version for this architecture".into())
        } else {
            Some(format!("this CPU does not have all of: {}", self.needs))
        }
    }
}

/// Runs every core kernel once and says what ran.
pub fn probe() -> Vec<KernelStatus> {
    use crate::{
        manifold::memory_id::{crc32c_backend, crc32c_scalar, fast_crc32},
        retrieval::seismic::{seismic_backend, seismic_matches_scalar},
        simd::{gf256::*, lthash::*, secret_scan, vector::*},
        vector::fwht::{fwht_backend, fwht_in_place},
    };
    let kernel = |name, selected, x86: &'static [SimdTier], needs, same: bool| KernelStatus {
        name,
        selected,
        implemented: if cfg!(target_arch = "x86_64") { x86 } else { &[] },
        needs,
        matches_scalar: Some(same),
    };
    // Bytes with no pattern that a wrong shuffle would leave alone.
    let bytes: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(0x9E37_79B1) >> 24) as u8).collect();

    let crc32c = {
        let same = fast_crc32(&bytes) == crc32c_scalar(&bytes);
        let status = kernel("crc32c", crc32c_backend(), &[Sse42], "sse4.2", same);
        if cfg!(target_arch = "aarch64") {
            KernelStatus { implemented: &[ArmCrc], needs: "crc", ..status }
        } else {
            status
        }
    };
    let gf256 = {
        let (mut fast, mut portable) = (bytes.clone(), bytes.clone());
        gf256_mul_acc(&mut fast, &bytes, 0x53);
        gf256_mul_acc_scalar(&mut portable, &bytes, 0x53);
        fast == portable
    };
    let lthash = {
        let lanes: [u16; LTHASH_LANES] = std::array::from_fn(|i| (i as u16).wrapping_mul(0x9E37));
        let (mut fast, mut portable) = (lanes, lanes);
        lthash_add_assign(&mut fast, &lanes);
        lthash_add_assign_scalar(&mut portable, &lanes);
        fast == portable
    };
    let fastscan = {
        let tables: Vec<[u8; 16]> =
            (0..16).map(|t| std::array::from_fn(|i| bytes[t * 16 + i] % 32)).collect();
        let codes = &bytes[..tables.len() * 16];
        let (mut fast, mut portable) = ([0; 32], [0; 32]);
        fastscan_4bit_small_lut_32(codes, codes, &tables, &mut fast);
        fastscan_4bit_lut_32_scalar(codes, &tables, &mut portable);
        fast == portable
    };
    // Sums of small whole numbers are exact in any order.
    let numbers: Vec<f32> = bytes[..256].iter().map(|&b| f32::from(b) - 128.0).collect();
    let dot = dot_f32(&numbers, &numbers) == dot_f32_scalar(&numbers, &numbers);
    let fwht = {
        // Twice gives back the input, times its length.
        let mut twice = numbers.clone();
        fwht_in_place(&mut twice);
        fwht_in_place(&mut twice);
        twice.iter().zip(&numbers).all(|(twice, once)| *twice == once * 256.0)
    };

    #[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), allow(unused_mut))]
    let mut kernels = vec![
        kernel(
            "secret_scan",
            secret_scan::secret_scan_backend(),
            &[Avx2],
            "avx2 bmi1 bmi2 lzcnt popcnt",
            secret_scan::matches_scalar(),
        ),
        crc32c,
        kernel("gf256", gf256_backend(), &[Avx2, Avx2Gfni, Avx512Gfni], "avx2", gf256),
        kernel("lthash", lthash_backend(), &[Avx2, Avx512], "avx2", lthash),
        kernel("fastscan", fastscan_backend(), &[Avx2, Avx2Gfni], "avx2", fastscan),
        kernel("dot_f32", dot_f32_backend(), &[Avx2], "avx2 fma", dot),
        kernel("fwht", fwht_backend(), &[Avx2], "avx2", fwht),
        kernel("seismic", seismic_backend(), &[Avx2], "avx2", seismic_matches_scalar()),
    ];
    // The disk tier only exists here.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    kernels.push(kernel(
        "block_checksum",
        crate::db::block_checksum_backend(),
        &[Avx2],
        "avx2",
        crate::db::block_checksum_matches_scalar(&bytes),
    ));
    kernels
}

/// Fails if any of `kernels` runs as scalar code or gave a wrong result, and says which.
pub fn strict(kernels: &[KernelStatus]) -> Result<(), String> {
    let problems: Vec<_> = kernels
        .iter()
        .filter_map(|k| match k.matches_scalar {
            Some(false) => Some(format!("{}: {} differs from scalar", k.name, k.selected.as_str())),
            _ => k.fallback_reason().map(|why| format!("{}: scalar, {why}", k.name)),
        })
        .collect();
    if problems.is_empty() { Ok(()) } else { Err(problems.join("\n")) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_runs_a_version_that_exists_and_is_right() {
        let kernels = probe();
        assert!(kernels.len() >= 8);
        for k in kernels {
            assert_eq!(k.matches_scalar, Some(true), "{k:?}");
            assert!(k.selected == Scalar || k.implemented.contains(&k.selected), "{k:?}");
            // No kernel is ahead of what the CPU as a whole can do.
            assert!(k.selected <= SimdTier::detect(), "{k:?}");
            // The reports put these into JSON strings as they are.
            assert!(!format!("{}{}", k.name, k.needs).contains(['"', '\\']), "{k:?}");
        }
    }

    #[test]
    fn strict_names_every_kernel_that_is_slow_or_wrong() {
        let good = KernelStatus {
            name: "good",
            selected: Avx2,
            implemented: &[Avx2],
            needs: "avx2",
            matches_scalar: Some(true),
        };
        assert_eq!(strict(&[good]), Ok(()));
        let slow = KernelStatus { name: "slow", selected: Scalar, ..good };
        let missing = KernelStatus { name: "missing", implemented: &[], ..slow };
        let wrong = KernelStatus { name: "wrong", matches_scalar: Some(false), ..good };
        assert_eq!(
            strict(&[good, slow, missing, wrong]).unwrap_err(),
            "slow: scalar, this CPU does not have all of: avx2\n\
             missing: scalar, no accelerated version for this architecture\n\
             wrong: avx2 differs from scalar"
        );
    }
}
