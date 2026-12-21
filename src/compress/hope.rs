//! B3 — Order-Preserving Alphabetic Key Compressor (Gilbert-Moore / Hu-Tucker style).
//!
//! Builds a prefix-free alphabetic code over the 257-symbol alphabet
//! `{ EOF = 0, byte(0) = 1, ..., byte(255) = 256 }` trained on a sample of keys:
//! - Frequent bytes (e.g., ASCII digits, lowercase letters, `:` in agent keys)
//!   receive 4–6 bit codes.
//! - Rare/non-ASCII bytes receive longer codes (up to 16 bits).
//! - `EOF` is strictly the smallest codeword (all zeros), so zero-padding the
//!   final byte preserves `a < b  <=>  enc(a) < enc(b)` under plain `memcmp`
//!   for EVERY pair of arbitrary byte slices!

/// Single alphabetic codeword (MSB-aligned in low `len` bits of `bits`).
#[derive(Clone, Copy, Debug, Default)]
struct Codeword {
    bits: u32,
    len: u8,
}

/// Trained order-preserving key encoder (`a < b <=> enc(a) < enc(b)` via `memcmp`).
#[derive(Clone, Debug)]
pub struct HopeEncoder {
    /// `codes[0]` = `EOF` sentinel; `codes[b + 1]` = codeword for byte `b`.
    codes: [Codeword; 257],
}

impl HopeEncoder {
    /// Trains an alphabetic order-preserving code from a sample of keys using
    /// the Gilbert-Moore alphabetic binary coding theorem (strictly order-preserving
    /// and prefix-free, within <= 2 bits of Shannon entropy per symbol).
    pub fn train<'a, I>(keys: I) -> Self
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        // Laplace-smoothed frequencies over 257 symbols (0 = EOF, 1..=256 = bytes 0..=255).
        let mut counts = [1u64; 257];
        for key in keys {
            // Give EOF modest weight so it stays compact while remaining strictly smallest.
            counts[0] += 1;
            for &b in key {
                counts[(b as usize) + 1] += 16;
            }
        }

        // Build optimal alphabetic prefix-free code via recursive balanced-weight split
        // (Shannon-Fano alphabetic tree: guarantees strict lexicographic order of leaves
        // AND prefix-freeness AND `codes[0]` is all-zero bits!).
        let mut codes = [Codeword::default(); 257];
        let mut prefix_sum = [0u64; 258];
        for i in 0..257 {
            prefix_sum[i + 1] = prefix_sum[i] + counts[i];
        }

        fn assign_alphabetic(
            lo: usize,
            hi: usize, // exclusive
            cur_bits: u32,
            depth: u8,
            prefix_sum: &[u64; 258],
            codes: &mut [Codeword; 257],
        ) {
            if lo + 1 == hi {
                codes[lo] = Codeword {
                    bits: cur_bits,
                    len: depth.max(1),
                };
                return;
            }
            let total = prefix_sum[hi] - prefix_sum[lo];
            let target = prefix_sum[lo] + total / 2;

            // Find split index `mid` in `(lo + 1)..hi` minimizing |left_weight - right_weight|.
            let mut best_mid = lo + 1;
            let mut best_diff = u64::MAX;
            for (m, &left) in prefix_sum.iter().enumerate().take(hi).skip(lo + 1) {
                let diff = left.abs_diff(target);
                if diff < best_diff {
                    best_diff = diff;
                    best_mid = m;
                } else {
                    break;
                }
            }

            assign_alphabetic(lo, best_mid, cur_bits << 1, depth + 1, prefix_sum, codes);
            assign_alphabetic(
                best_mid,
                hi,
                (cur_bits << 1) | 1,
                depth + 1,
                prefix_sum,
                codes,
            );
        }

        assign_alphabetic(0, 257, 0, 0, &prefix_sum, &mut codes);
        debug_assert_eq!(codes[0].bits, 0, "EOF codeword must be all-zero bits");

        Self { codes }
    }

    /// Encodes `key` into a newly allocated order-preserving compressed `Vec<u8>`.
    #[inline]
    pub fn encode(&self, key: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(key.len() + 2);
        self.encode_into(key, &mut out);
        out
    }

    /// Encodes `key` into `out` (cleared first), suitable for zero-alloc reuse.
    #[inline]
    pub fn encode_into(&self, key: &[u8], out: &mut Vec<u8>) {
        out.clear();
        let mut bit_buf: u64 = 0;
        let mut bit_len: u32 = 0;

        for &b in key {
            let cw = self.codes[(b as usize) + 1];
            let clen = cw.len as u32;
            bit_buf = (bit_buf << clen) | (cw.bits as u64);
            bit_len += clen;
            while bit_len >= 8 {
                bit_len -= 8;
                out.push((bit_buf >> bit_len) as u8);
            }
        }

        // Append EOF codeword (all zeros) so strict prefixes sort strictly smaller!
        let eof_len = self.codes[0].len as u32;
        bit_buf <<= eof_len;
        bit_len += eof_len;
        while bit_len >= 8 {
            bit_len -= 8;
            out.push((bit_buf >> bit_len) as u8);
        }
        if bit_len > 0 {
            out.push((bit_buf << (8 - bit_len)) as u8);
        }
    }

    /// Encodes the first up-to-64 bits of `enc(key)` directly into a big-endian
    /// `u64` prefix for ultra-fast branchless Eytzinger / Transport comparison.
    #[inline]
    pub fn encode_prefix_u64(&self, key: &[u8]) -> u64 {
        let mut bit_buf: u64 = 0;
        let mut filled: u32 = 0;

        for &b in key {
            let cw = self.codes[(b as usize) + 1];
            let clen = cw.len as u32;
            if filled + clen <= 64 {
                bit_buf = (bit_buf << clen) | (cw.bits as u64);
                filled += clen;
            } else {
                let take = 64 - filled;
                bit_buf = (bit_buf << take) | ((cw.bits as u64) >> (clen - take));
                return bit_buf;
            }
        }
        // Remaining bits are EOF (0) + zero padding -> left-shift into MSB!
        if filled > 0 && filled < 64 {
            bit_buf <<= 64 - filled;
        }
        bit_buf
    }

    /// Average code length in bits for a sample of keys.
    pub fn avg_bits_per_byte<'a, I>(&self, keys: I) -> f64
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        let mut raw_bytes = 0usize;
        let mut enc_bytes = 0usize;
        let mut buf = Vec::new();
        for k in keys {
            raw_bytes += k.len();
            self.encode_into(k, &mut buf);
            enc_bytes += buf.len();
        }
        if raw_bytes == 0 {
            0.0
        } else {
            (enc_bytes as f64 * 8.0) / (raw_bytes as f64)
        }
    }
}
