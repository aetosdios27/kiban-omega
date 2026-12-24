//! Fast Walsh–Hadamard Transform (FWHT) & Data-Oblivious Random Orthogonal Rotation.
//!
//! Computes `P x = H · D · x` in `O(d log d)` time with zero matrix memory, where:
//! - `D` is a deterministic `±1` diagonal sign flip seeded from a `u64` seed,
//! - `H` is the normalized Walsh–Hadamard matrix (`H^T H = I`),
//! - Arbitrary dimension `d` is zero-padded to `d_pad = d.next_power_of_two()`.
//!
//! Because `P` is strictly orthogonal (`P^T P = I`), it preserves Euclidean norms
//! (`||P x||_2 == ||x||_2`) and inner products (`<P x, P y> == <x, y>`) while
//! spreading energy uniformly across all `d_pad` coordinates (marginal Beta /
//! Gaussian distribution with variance `||x||_2^2 / d_pad`), enabling zero-training
//! online scalar quantization (TurboQuant + QJL).

/// Deterministic `±1` sign bit for coordinate `i` under `seed`.
#[inline]
pub fn sign_bit(seed: u64, i: usize) -> bool {
    let mut x = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) & 1) != 0
}

/// In-place unnormalized Fast Walsh–Hadamard Transform.
///
/// # Panics
/// Panics if `buf.len()` is not a power of two.
#[inline]
pub fn fwht_in_place(buf: &mut [f32]) {
    let n = buf.len();
    assert!(n.is_power_of_two(), "FWHT length must be power of two, got {n}");
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            // SAFETY-free bounds-checked inner loop; LLVM auto-vectorizes cleanly with AVX2.
            let (left, right) = buf[i..i + step].split_at_mut(h);
            for j in 0..h {
                let x = left[j];
                let y = right[j];
                left[j] = x + y;
                right[j] = x - y;
            }
            i += step;
        }
        h = step;
    }
}

/// Data-oblivious random orthogonal rotation `P = (1 / sqrt(d_pad)) * H * D`.
#[derive(Clone, Debug)]
pub struct RandomHadamardRotation {
    dim: usize,
    d_pad: usize,
    seed: u64,
    inv_sqrt_d: f32,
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
        let d_pad = dim.max(min_dim).next_power_of_two();
        let inv_sqrt_d = 1.0f32 / (d_pad as f32).sqrt();
        let signs = (0..d_pad)
            .map(|i| if sign_bit(seed, i) { -1.0f32 } else { 1.0f32 })
            .collect();
        Self {
            dim,
            d_pad,
            seed,
            inv_sqrt_d,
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
        for i in 0..self.dim {
            out[i] = x[i] * self.signs[i];
        }
        for slot in &mut out[self.dim..self.d_pad] {
            *slot = 0.0;
        }
        fwht_in_place(out);
        let scale = self.inv_sqrt_d;
        for v in out.iter_mut() {
            *v *= scale;
        }
    }

    /// Allocates and returns `P * x` of length `self.padded_dim()`.
    #[inline]
    pub fn rotate(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.d_pad];
        self.rotate_into(x, &mut out);
        out
    }

    /// Applies the exact inverse `P^T * y = D * (1 / sqrt(d_pad)) * H * y` into `out` (`len == d_pad`).
    /// The first `self.dim` coordinates recover the original `x`.
    #[inline]
    pub fn inverse_rotate_into(&self, y: &[f32], out: &mut [f32]) {
        assert_eq!(y.len(), self.d_pad);
        assert_eq!(out.len(), self.d_pad);
        out.copy_from_slice(y);
        fwht_in_place(out);
        let scale = self.inv_sqrt_d;
        for i in 0..self.d_pad {
            out[i] *= scale * self.signs[i];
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
        for &dim in &[1usize, 7, 16, 64, 128, 384, 512, 768, 1024] {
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
}
