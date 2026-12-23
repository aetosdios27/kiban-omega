/// Bijective 64-bit mixer (MurmurHash3 finalizer). Zero collisions across all u64.
#[inline]
pub fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

#[inline]
pub fn key_u64(id: u64) -> u64 {
    mix(id)
}

#[inline]
pub fn key_bytes(id: u64) -> [u8; 8] {
    key_u64(id).to_be_bytes()
}

/// Guaranteed never to collide with any id in 0..n as long as n + j < 2^50.
#[inline]
pub fn absent_key_bytes(j: u64, n: u64) -> [u8; 8] {
    mix(n.wrapping_add(j).wrapping_add(1u64 << 50)).to_be_bytes()
}

const GEN_MASK_SALT: u64 = 0x9e37_79b9_7f4a_7c15;
const GEN_MUL: u64 = 0x517c_c1b7_2722_0a95;

/// Fill `buf` with incompressible bytes uniquely derived from `(key_u64, ver)`.
/// First 8 bytes encode `ver` masked with `mix(key_u64 ^ GEN_MASK_SALT)` so concurrent
/// overwrites can be verified by readers without external coordination.
#[inline]
pub fn fill_value(key_u64: u64, ver: u64, buf: &mut [u8]) {
    if buf.len() >= 8 {
        let masked = ver ^ mix(key_u64 ^ GEN_MASK_SALT);
        buf[..8].copy_from_slice(&masked.to_le_bytes());
        let seed = key_u64 ^ ver.wrapping_mul(GEN_MUL);
        for (j, chunk) in buf[8..].chunks_mut(8).enumerate() {
            let word = mix(seed ^ (((j + 1) as u64) << 56)).to_le_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
    } else {
        let word = mix(key_u64 ^ ver.wrapping_mul(GEN_MUL)).to_le_bytes();
        buf.copy_from_slice(&word[..buf.len()]);
    }
}

/// Verify that `val` is a valid value for `key_bytes` of length `expected_len`.
/// If `require_gen0` is true, also requires `ver == 0` (no overwrites yet).
#[inline]
pub fn verify_value(key: &[u8], val: &[u8], expected_len: usize, require_gen0: bool) -> bool {
    if key.len() != 8 || val.len() != expected_len {
        return false;
    }
    let k = u64::from_be_bytes(key.try_into().unwrap());
    if expected_len >= 8 {
        let masked = u64::from_le_bytes(val[..8].try_into().unwrap());
        let ver = masked ^ mix(k ^ GEN_MASK_SALT);
        if require_gen0 && ver != 0 {
            return false;
        }
        let seed = k ^ ver.wrapping_mul(GEN_MUL);
        for (j, chunk) in val[8..].chunks(8).enumerate() {
            let word = mix(seed ^ (((j + 1) as u64) << 56)).to_le_bytes();
            if chunk != &word[..chunk.len()] {
                return false;
            }
        }
        true
    } else {
        let word = mix(k).to_le_bytes();
        val == &word[..expected_len]
    }
}

/// Fast deterministic PRNG (xoshiro/splitmix style).
#[derive(Clone, Copy)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(mix(seed | 1))
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.0)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1) with 53 bits of precision.
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// YCSB / Gray et al. Zipfian generator over `0..n` with exponent `theta` (0.99).
/// Since `key_bytes(id)` already hashes `id` via `mix`, rank `r` maps directly to
/// a key scattered uniformly across the keyspace.
#[derive(Clone, Copy)]
pub struct Zipf {
    n: u64,
    alpha: f64,
    eta: f64,
    zeta_n: f64,
    zeta_2: f64,
}

impl Zipf {
    pub fn new(n: u64, theta: f64) -> Self {
        assert!(n >= 2);
        let zeta_2 = 1.0 + 2.0f64.powf(-theta);
        let zeta_n = zeta(n, theta);
        let alpha = 1.0 / (1.0 - theta);
        let eta = (1.0 - (2.0 / n as f64).powf(1.0 - theta)) / (1.0 - zeta_2 / zeta_n);
        Self { n, alpha, eta, zeta_n, zeta_2 }
    }

    #[inline]
    pub fn sample(&self, rng: &mut Rng) -> u64 {
        let u = rng.next_f64();
        let uz = u * self.zeta_n;
        if uz < 1.0 {
            return 0;
        }
        if uz < self.zeta_2 {
            return 1;
        }
        let x = (self.n as f64) * (self.eta * u - self.eta + 1.0).powf(self.alpha);
        (x as u64).min(self.n - 1)
    }
}

/// Accurate generalized harmonic number H(n, theta) via direct sum up to M
/// plus Euler-Maclaurin tail, accurate to <1e-12 for all n up to 1e12.
fn zeta(n: u64, theta: f64) -> f64 {
    let m = n.min(100_000);
    let mut sum = 0.0f64;
    for i in 1..=m {
        sum += (i as f64).powf(-theta);
    }
    if n <= m {
        return sum;
    }
    let a = (m + 1) as f64;
    let b = n as f64;
    let om = 1.0 - theta;
    // Integral of x^(-theta) from a to b + trapezoidal + Bernoulli B2/B4 correction.
    let integral = (b.powf(om) - a.powf(om)) / om;
    let trap = 0.5 * (a.powf(-theta) + b.powf(-theta));
    let b2 = (theta / 12.0) * (a.powf(-theta - 1.0) - b.powf(-theta - 1.0));
    let b4 = -(theta * (theta + 1.0) * (theta + 2.0) / 720.0)
        * (a.powf(-theta - 3.0) - b.powf(-theta - 3.0));
    sum + integral + trap + b2 + b4
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_roundtrip_and_tamper() {
        let k = key_bytes(42);
        let ku = key_u64(42);
        let mut v = vec![0u8; 100];
        fill_value(ku, 0, &mut v);
        assert!(verify_value(&k, &v, 100, true));
        fill_value(ku, 7, &mut v);
        assert!(!verify_value(&k, &v, 100, true));
        assert!(verify_value(&k, &v, 100, false));
        v[50] ^= 1;
        assert!(!verify_value(&k, &v, 100, false));
    }

    #[test]
    fn zeta_matches_direct_sum() {
        let direct: f64 = (1..=500_000u64).map(|i| (i as f64).powf(-0.99)).sum();
        let approx = zeta(500_000, 0.99);
        assert!((direct - approx).abs() / direct < 1e-11, "direct={direct} approx={approx}");
    }
}
