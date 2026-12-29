//! 8-bit Binary Fuse Filter (`BinaryFuse8`, Graf & Lemire 2022).
//!
//! Achieves ~9.0 bits/key (~1.125× the 8-bit fingerprint entropy) at `< 0.5%`
//! false-positive rate (theoretical `1/256 ≈ 0.39%`) with a 3-probe branchless
//! XOR lookup: `(fp[h0] ^ fp[h1] ^ fp[h2]) == fingerprint(hash)`.

/// 8-bit 3-wise Binary Fuse Filter (Graf & Lemire, ACM JEA 2022).
#[derive(Clone, Debug)]
pub struct BinaryFuse8 {
    seed: u64,
    segment_length: u32,
    segment_length_mask: u32,
    segment_count_length: u32,
    fingerprints: Box<[u8]>,
}

/// 64-bit bijective mixer (MurmurHash3 finalizer).
#[inline]
const fn mix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^= k >> 33;
    k
}

/// Extracts an 8-bit fingerprint from a 64-bit mixed hash.
#[inline]
const fn fingerprint(hash: u64) -> u8 {
    (hash ^ (hash >> 32)) as u8
}

/// Computes the 3 distinct segment-strided probe indices `(h0, h1, h2)`.
///
/// Invariant: when `segment_length` is a power of two,
/// `segment_length_mask == segment_length - 1`, and
/// `array_length == segment_count_length + 2 * segment_length`,
/// all three indices are strictly `< array_length` and pairwise distinct.
#[inline]
const fn hash_batch_raw(
    hash: u64,
    segment_length: u32,
    segment_length_mask: u32,
    segment_count_length: u32,
) -> (usize, usize, usize) {
    let hi = ((hash as u128).wrapping_mul(segment_count_length as u128) >> 64) as u32;
    let h0 = hi;
    let mut h1 = h0 + segment_length;
    let mut h2 = h1 + segment_length;
    h1 ^= ((hash >> 18) as u32) & segment_length_mask;
    h2 ^= (hash as u32) & segment_length_mask;
    (h0 as usize, h1 as usize, h2 as usize)
}

/// Segment length for 3-wise binary fuse filters (Graf & Lemire 2022).
#[inline]
fn calculate_segment_length(size: u32) -> u32 {
    if size == 0 {
        return 4;
    }
    let log_val = (size as f64).ln() / 3.33_f64.ln() + 2.25;
    let shift = (log_val.floor() as u32).min(18);
    1u32 << shift
}

/// Space overhead factor for 3-wise binary fuse filters.
#[inline]
fn calculate_size_factor(size: u32) -> f64 {
    if size <= 1 {
        return 0.0;
    }
    (0.875 + 0.22 * 1_000_000.0_f64.ln() / (size as f64).ln()).max(1.125)
}

/// Overwrites `words` before their memory goes back to the allocator.
pub(crate) fn wipe(words: &mut [u64]) {
    words.fill(0);
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

impl BinaryFuse8 {
    /// Builds an 8-bit Binary Fuse Filter over `keys` via 3-wise XOR peeling.
    ///
    /// Handles empty sets, tiny sets, and duplicate keys cleanly. Retries with
    /// an incremented seed if a peeling attempt encounters a 2-core.
    pub fn build(keys: &[u64]) -> Self {
        if keys.is_empty() {
            return Self {
                seed: 0,
                segment_length: 1,
                segment_length_mask: 0,
                segment_count_length: 1,
                fingerprints: vec![0u8; 3].into_boxed_slice(),
            };
        }

        // Deduplicate keys so identical keys cannot form an unpeelable 2-cycle.
        let mut unique_keys = keys.to_vec();
        unique_keys.sort_unstable();
        unique_keys.dedup();

        let size = unique_keys.len();
        let size_u32 = u32::try_from(size).expect("BinaryFuse8 supports up to u32::MAX keys");

        let segment_length = calculate_segment_length(size_u32);
        let segment_length_mask = segment_length - 1;
        let capacity = if size_u32 <= 1 {
            0u32
        } else {
            ((size_u32 as f64) * calculate_size_factor(size_u32)).round() as u32
        };

        let mut total_segments = capacity.div_ceil(segment_length).max(3);
        let mut segment_count = total_segments - 2;
        let mut array_length = total_segments * segment_length;
        let mut segment_count_length = segment_count * segment_length;

        let mut t2count = vec![0u8; array_length as usize];
        let mut t2hash = vec![0u64; array_length as usize];
        let mut alone = vec![0u32; array_length as usize];
        let mut reverse_order = vec![0u64; size];
        let mut reverse_h = vec![0u8; size];

        let mut seed: u64 = 0x726b_2b9d_438b_9d4d;
        let mut attempts = 0u32;

        loop {
            t2count.fill(0);
            t2hash.fill(0);

            let mut overflow = false;
            for &key in &unique_keys {
                let hash = mix64(key.wrapping_add(seed));
                let (h0, h1, h2) = hash_batch_raw(
                    hash,
                    segment_length,
                    segment_length_mask,
                    segment_count_length,
                );
                t2count[h0] = t2count[h0].wrapping_add(1);
                t2hash[h0] ^= hash;
                t2count[h1] = t2count[h1].wrapping_add(1);
                t2hash[h1] ^= hash;
                t2count[h2] = t2count[h2].wrapping_add(1);
                t2hash[h2] ^= hash;
                if t2count[h0] == 0 || t2count[h1] == 0 || t2count[h2] == 0 {
                    overflow = true;
                    break;
                }
            }

            if !overflow {
                let mut alone_size = 0usize;
                for (idx, &count) in t2count.iter().enumerate() {
                    if count == 1 {
                        alone[alone_size] = idx as u32;
                        alone_size += 1;
                    }
                }

                let mut stack_size = 0usize;
                while alone_size > 0 {
                    alone_size -= 1;
                    let index = alone[alone_size] as usize;
                    if t2count[index] == 1 {
                        let hash = t2hash[index];
                        let (h0, h1, h2) = hash_batch_raw(
                            hash,
                            segment_length,
                            segment_length_mask,
                            segment_count_length,
                        );

                        let found = if index == h0 {
                            0u8
                        } else if index == h1 {
                            1u8
                        } else {
                            2u8
                        };

                        reverse_order[stack_size] = hash;
                        reverse_h[stack_size] = found;
                        stack_size += 1;

                        t2count[h0] -= 1;
                        t2hash[h0] ^= hash;
                        if t2count[h0] == 1 {
                            alone[alone_size] = h0 as u32;
                            alone_size += 1;
                        }

                        t2count[h1] -= 1;
                        t2hash[h1] ^= hash;
                        if t2count[h1] == 1 {
                            alone[alone_size] = h1 as u32;
                            alone_size += 1;
                        }

                        t2count[h2] -= 1;
                        t2hash[h2] ^= hash;
                        if t2count[h2] == 1 {
                            alone[alone_size] = h2 as u32;
                            alone_size += 1;
                        }
                    }
                }

                if stack_size == size {
                    break;
                }
            }

            seed = seed.wrapping_add(1);
            attempts += 1;
            if attempts >= 100 {
                total_segments += 1;
                segment_count = total_segments - 2;
                array_length = total_segments * segment_length;
                segment_count_length = segment_count * segment_length;
                t2count.resize(array_length as usize, 0);
                wipe(&mut t2hash);
                t2hash.resize(array_length as usize, 0);
                alone.resize(array_length as usize, 0);
                attempts = 0;
            }
        }

        let mut fingerprints = vec![0u8; array_length as usize].into_boxed_slice();
        for i in (0..size).rev() {
            let hash = reverse_order[i];
            let found = reverse_h[i];
            let (h0, h1, h2) = hash_batch_raw(
                hash,
                segment_length,
                segment_length_mask,
                segment_count_length,
            );
            let f = fingerprint(hash);
            match found {
                0 => fingerprints[h0] = f ^ fingerprints[h1] ^ fingerprints[h2],
                1 => fingerprints[h1] = f ^ fingerprints[h0] ^ fingerprints[h2],
                _ => fingerprints[h2] = f ^ fingerprints[h0] ^ fingerprints[h1],
            }
        }

        // The keys can be parts of secrets, and these hashes can be turned back into them.
        unique_keys.resize(keys.len(), 0); // The ones that `dedup` cut off too.
        wipe(&mut unique_keys);
        wipe(&mut t2hash);
        wipe(&mut reverse_order);

        debug_assert!(segment_length.is_power_of_two());
        debug_assert_eq!(segment_length_mask, segment_length - 1);
        debug_assert_eq!(
            fingerprints.len(),
            (segment_count_length + 2 * segment_length) as usize
        );

        Self {
            seed,
            segment_length,
            segment_length_mask,
            segment_count_length,
            fingerprints,
        }
    }

    /// 3-probe branchless membership test: `(fp[h0] ^ fp[h1] ^ fp[h2]) == fingerprint(hash)`.
    #[inline]
    pub fn contains(&self, key: u64) -> bool {
        let hash = mix64(key.wrapping_add(self.seed));
        let f = fingerprint(hash);
        let (h0, h1, h2) = hash_batch_raw(
            hash,
            self.segment_length,
            self.segment_length_mask,
            self.segment_count_length,
        );
        // SAFETY: `h0 < segment_count_length`, `segment_length` is a power of two,
        // `segment_length_mask == segment_length - 1`, and
        // `self.fingerprints.len() == segment_count_length + 2 * segment_length`,
        // so `h0`, `h1`, and `h2` are always strictly in bounds.
        let xor = unsafe {
            *self.fingerprints.get_unchecked(h0)
                ^ *self.fingerprints.get_unchecked(h1)
                ^ *self.fingerprints.get_unchecked(h2)
        };
        xor == f
    }

    /// Returns the storage cost in bits per key for `n` keys.
    #[inline]
    pub fn bits_per_key(&self, n: usize) -> f64 {
        if n == 0 {
            return 0.0;
        }
        (self.fingerprints.len() * 8) as f64 / (n as f64)
    }

    /// Returns the size of the fingerprint array in bytes.
    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.fingerprints.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generate_keys(start: u64, count: usize) -> Vec<u64> {
        (0..count as u64)
            .map(|i| mix64(start.wrapping_add(i)))
            .collect()
    }

    #[test]
    fn zero_false_negatives_and_fpr_100k() {
        const N: usize = 100_000;
        let keys = generate_keys(1, N);
        let filter = BinaryFuse8::build(&keys);

        // Zero false negatives across all 100,000 inserted keys.
        for &k in &keys {
            assert!(filter.contains(k), "false negative for key {k}");
        }

        // Empirical FPR across 100,000 absent keys (theoretical 1/256 ≈ 0.0039).
        let absent = generate_keys(10_000_000, N);
        let false_positives = absent.iter().filter(|&&k| filter.contains(k)).count();
        let fpr = false_positives as f64 / N as f64;
        assert!(
            fpr < 0.006,
            "empirical FPR too high: {fpr:.5} ({false_positives}/{N})"
        );

        // Space efficiency: < 9.5 bits/key on N = 100,000 (target ~9.0–9.2 bits/key).
        let bpk = filter.bits_per_key(N);
        assert!(
            bpk < 9.5,
            "bits_per_key too high: {bpk:.3} (size_bytes={})",
            filter.size_bytes()
        );
        assert_eq!(filter.size_bytes(), filter.fingerprints.len());
    }

    #[test]
    fn edge_case_empty() {
        let filter = BinaryFuse8::build(&[]);
        assert_eq!(filter.bits_per_key(0), 0.0);
        assert_eq!(filter.size_bytes(), 3);

        // Empty filter still executes branchless lookup without panicking,
        // with ~1/256 false positive rate.
        let fps = (0..10_000u64).filter(|&k| filter.contains(k)).count();
        let fpr = fps as f64 / 10_000.0;
        assert!(fpr < 0.01, "empty filter FPR unexpectedly high: {fpr:.5}");
    }

    #[test]
    fn edge_case_single_key() {
        let keys = [0xdead_beef_cafe_babe_u64];
        let filter = BinaryFuse8::build(&keys);
        assert!(filter.contains(keys[0]));
        assert!(filter.size_bytes() > 0);
    }

    #[test]
    fn edge_case_small_set() {
        let keys = generate_keys(42, 10);
        let filter = BinaryFuse8::build(&keys);
        for &k in &keys {
            assert!(filter.contains(k), "false negative for small-set key {k}");
        }
    }

    #[test]
    fn edge_case_duplicate_keys() {
        let mut keys = generate_keys(999, 500);
        // Repeat every key 3 times plus add an all-identical burst.
        let copy = keys.clone();
        keys.extend_from_slice(&copy);
        keys.extend_from_slice(&copy);
        keys.extend(std::iter::repeat_n(0x1234_5678_9abc_def0_u64, 50));

        let filter = BinaryFuse8::build(&keys);
        for &k in &keys {
            assert!(filter.contains(k), "false negative for duplicate key {k}");
        }
    }
}
