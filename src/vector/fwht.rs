//! Fast Walsh–Hadamard Transform (FWHT) & Data-Oblivious Random Orthogonal Rotation.
//!
//! Computes `P x = H · D · x` in `O(d log d)` time with zero matrix memory, where:
//! - `D` is a deterministic `±1` diagonal sign flip seeded from a `u64` seed,
//! - `H` is the normalized Walsh–Hadamard matrix (`H^T H = I`),
//! - Arbitrary dimension `d` is zero-padded to `d_pad`, the next number of the form `2^k` or
//!   `3 * 2^k`. For the latter, `H` is one such matrix for each third, and a reflection that
//!   mixes the thirds.
//!
//! Because `P` is strictly orthogonal (`P^T P = I`), it preserves Euclidean norms
//! (`||P x||_2 == ||x||_2`) and inner products (`<P x, P y> == <x, y>`) while
//! spreading energy uniformly across all `d_pad` coordinates (marginal Beta /
//! Gaussian distribution with variance `||x||_2^2 / d_pad`), enabling zero-training
//! online scalar quantization (TurboQuant + QJL).

use crate::simd::SimdTier;

/// Deterministic `±1` sign bit for coordinate `i` under `seed`.
#[inline]
pub fn sign_bit(seed: u64, i: usize) -> bool {
    let mut x = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) & 1) != 0
}

/// What [`fwht_in_place`] runs on this CPU for 8 values or more.
#[inline]
pub(crate) fn fwht_backend() -> SimdTier {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return SimdTier::Avx2;
    }
    SimdTier::Scalar
}

/// In-place unnormalized Fast Walsh–Hadamard Transform.
///
/// # Panics
/// Panics if `buf.len()` is not a power of two.
#[inline]
pub fn fwht_in_place(buf: &mut [f32]) {
    let n = buf.len();
    assert!(n.is_power_of_two(), "FWHT length must be power of two, got {n}");
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && fwht_backend() == SimdTier::Avx2 {
        // SAFETY: AVX2 is there.
        return unsafe { fwht_avx2(buf) };
    }
    fwht_steps(buf, 1);
}

/// The steps from the one that combines neighbours `h` apart.
#[inline(always)]
fn fwht_steps(buf: &mut [f32], mut h: usize) {
    while h < buf.len() {
        for both in buf.chunks_exact_mut(h * 2) {
            let (left, right) = both.split_at_mut(h);
            for (l, r) in left.iter_mut().zip(right) {
                (*l, *r) = (*l + *r, *l - *r);
            }
        }
        h *= 2;
    }
}

/// The same additions in the same order. The first three steps stay within a register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fwht_avx2(buf: &mut [f32]) {
    use std::arch::x86_64::*;
    let minus = |negative: [bool; 8]| {
        let sign = |i: usize| if negative[i] { i32::MIN } else { 0 };
        let [a, b, c, d, e, f, g, h] = std::array::from_fn(sign);
        _mm256_castsi256_ps(_mm256_setr_epi32(a, b, c, d, e, f, g, h))
    };
    let ones = minus(std::array::from_fn(|i| i & 1 == 1));
    let twos = minus(std::array::from_fn(|i| i & 2 == 2));
    let fours = minus(std::array::from_fn(|i| i & 4 == 4));
    for eight in buf.as_chunks_mut::<8>().0 {
        // SAFETY: eight are there.
        unsafe {
            let x = _mm256_loadu_ps(eight.as_ptr());
            let y = _mm256_xor_ps(_mm256_movehdup_ps(x), ones);
            let x = _mm256_add_ps(_mm256_moveldup_ps(x), y);
            let y = _mm256_xor_ps(_mm256_permute_ps::<0b11_10_11_10>(x), twos);
            let x = _mm256_add_ps(_mm256_permute_ps::<0b01_00_01_00>(x), y);
            let y = _mm256_xor_ps(_mm256_permute2f128_ps::<0x11>(x, x), fours);
            let x = _mm256_add_ps(_mm256_permute2f128_ps::<0x00>(x, x), y);
            _mm256_storeu_ps(eight.as_mut_ptr(), x);
        }
    }
    fwht_steps(buf, 8);
}

/// Multiplies by a symmetric matrix whose square is `buf.len()`, or a third of that if the length
/// is not a power of two, times the identity.
fn transform(buf: &mut [f32]) {
    if buf.len().is_power_of_two() {
        return fwht_in_place(buf);
    }
    let third = buf.len() / 3;
    for part in buf.chunks_exact_mut(third) {
        fwht_in_place(part);
    }
    let (a, rest) = buf.split_at_mut(third);
    let (b, c) = rest.split_at_mut(third);
    for ((a, b), c) in a.iter_mut().zip(b).zip(c) {
        let mean = (*a + *b + *c) * (2.0 / 3.0);
        *a -= mean;
        *b -= mean;
        *c -= mean;
    }
}

/// Data-oblivious random orthogonal rotation `P = H * D`.
#[derive(Clone, Debug)]
pub struct RandomHadamardRotation {
    dim: usize,
    d_pad: usize,
    seed: u64,
    /// Makes [`transform`] keep lengths.
    scale: f32,
    /// Precomputed `+1.0` / `-1.0` diagonal signs of length `d_pad` for branchless hot loops.
    signs: Vec<f32>,
}

impl RandomHadamardRotation {
    /// Creates a deterministic random orthogonal rotation for input dimension `dim`.
    pub fn new(dim: usize, seed: u64) -> Self {
        Self::with_min_padding(dim, seed, 1)
    }

    pub(super) fn with_min_padding(dim: usize, seed: u64, min_dim: usize) -> Self {
        assert!(dim > 0, "vector dimension must be > 0");
        let mut d_pad = dim.max(min_dim).next_power_of_two();
        let mut square = d_pad;
        if d_pad >= 32 && dim.max(min_dim) <= d_pad / 4 * 3 {
            square = d_pad / 4;
            d_pad = square * 3;
        }
        let signs = (0..d_pad)
            .map(|i| if sign_bit(seed, i) { -1.0f32 } else { 1.0f32 })
            .collect();
        Self {
            dim,
            d_pad,
            seed,
            scale: 1.0 / (square as f32).sqrt(),
            signs,
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn padded_dim(&self) -> usize {
        self.d_pad
    }

    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Applies `out = P * x` where `out.len() == self.padded_dim()`.
    ///
    /// # Panics
    /// Panics if `x.len() != self.dim` or `out.len() != self.d_pad`.
    #[inline]
    pub fn rotate_into(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.dim);
        assert_eq!(out.len(), self.d_pad);
        out[..self.dim].copy_from_slice(x);
        out[self.dim..].fill(0.0);
        self.rotate_in_place(out);
    }

    /// The signs times the scale, for a rotation in `f64`.
    pub(super) fn scaled_signs(&self) -> Vec<f64> {
        let square = if self.d_pad.is_power_of_two() { self.d_pad } else { self.d_pad / 3 };
        let scale = 1.0 / (square as f64).sqrt();
        self.signs.iter().map(|&sign| f64::from(sign) * scale).collect()
    }

    /// Applies `P` to a vector that has all of the padded length.
    pub(super) fn rotate_in_place(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.d_pad);
        for (x, sign) in x.iter_mut().zip(&self.signs) {
            *x *= sign;
        }
        transform(x);
        for x in x {
            *x *= self.scale;
        }
    }

    /// Allocates and returns `P * x` of length `self.padded_dim()`.
    #[inline]
    pub fn rotate(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.d_pad];
        self.rotate_into(x, &mut out);
        out
    }

    /// Applies the exact inverse `P^T * y = D * H * y` into `out` (`len == d_pad`).
    /// The first `self.dim` coordinates recover the original `x`.
    #[inline]
    pub fn inverse_rotate_into(&self, y: &[f32], out: &mut [f32]) {
        assert_eq!(y.len(), self.d_pad);
        assert_eq!(out.len(), self.d_pad);
        out.copy_from_slice(y);
        transform(out);
        for (x, sign) in out.iter_mut().zip(&self.signs) {
            *x *= self.scale * sign;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    fn norm2(a: &[f32]) -> f32 {
        dot(a, a).sqrt()
    }

    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            ((x >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        }
    }

    #[test]
    fn property_fwht_exact_orthogonality_and_inverse() {
        let mut rng = Rng(0x5EED_CAFE_1234_5678);
        for &dim in &[1usize, 7, 16, 20, 24, 64, 90, 128, 384, 500, 512, 768, 1024, 1536] {
            let rot = RandomHadamardRotation::new(dim, 0xA1B2_C3D4 + dim as u64);
            let x: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
            let y: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

            let px = rot.rotate(&x);
            let py = rot.rotate(&y);

            let nx = norm2(&x);
            let npx = norm2(&px);
            assert!(
                (nx - npx).abs() < 1e-4 * nx.max(1.0),
                "norm mismatch at dim={dim}: {nx} vs {npx}"
            );

            let d_orig = dot(&x, &y);
            let d_rot = dot(&px, &py);
            assert!(
                (d_orig - d_rot).abs() < 1e-3 * (nx * norm2(&y)).max(1.0),
                "inner product mismatch at dim={dim}: {d_orig} vs {d_rot}"
            );

            let mut recovered = vec![0.0f32; rot.padded_dim()];
            rot.inverse_rotate_into(&px, &mut recovered);
            for i in 0..dim {
                assert!(
                    (recovered[i] - x[i]).abs() < 1e-4,
                    "inverse mismatch at dim={dim}, i={i}: {} vs {}",
                    recovered[i],
                    x[i]
                );
            }
        }
    }

    #[test]
    fn transform_with_registers_is_the_plain_one() {
        let mut rng = Rng(0x5EED_CAFE_1234_5678);
        for n in (0..12).map(|k| 1usize << k) {
            let x: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
            let (mut fast, mut plain) = (x.clone(), x);
            fwht_in_place(&mut fast);
            fwht_steps(&mut plain, 1);
            assert_eq!(fast, plain, "length {n}");
        }
    }

    #[test]
    fn padding_is_as_short_as_it_can_be() {
        for (dim, padded) in [(1, 1), (17, 24), (24, 24), (25, 32), (384, 384), (385, 512), (768, 768), (1000, 1024), (1536, 1536)] {
            assert_eq!(RandomHadamardRotation::new(dim, 1).padded_dim(), padded);
        }
        // Even if all of a vector is in one place, no coordinate gets much more of it than others.
        for dim in [768, 1024] {
            let rot = RandomHadamardRotation::new(dim, 5);
            for at in [0, 300, dim - 1] {
                let mut x = vec![0.0; dim];
                x[at] = 1.0;
                let most = rot.rotate(&x).iter().fold(0.0f32, |most, x| most.max(x.abs()));
                assert!(most * (dim as f32).sqrt() < 1.16, "{most}");
            }
        }
    }
}
