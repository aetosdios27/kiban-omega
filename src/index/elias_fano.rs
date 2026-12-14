//! B5 — Elias-Fano Succinct Monotone Locators with BMI2 `PDEP` + `TZCNT` `select1`.
//!
//! Encodes `n` monotonically non-decreasing `u64` offsets `0 <= v_0 <= ... <= v_{n-1} <= U`
//! in `~floor(log2(U/n)) + 2.125` bits per locator with `O(1)` random access.

/// Sampling stride for the `select1` directory (1 `u32` per 256 set bits = 0.125 bits/locator).
const SELECT_SAMPLE_STRIDE: usize = 256;

/// Portable scalar reference: returns the bit index (`0..64`) of the `rank`-th
/// (0-indexed) set bit in `word`. Panics if `rank >= word.count_ones()`.
#[inline]
pub fn select1_in_word_scalar(mut word: u64, mut rank: u32) -> u32 {
    debug_assert!(rank < word.count_ones());
    while rank > 0 {
        // Clear lowest set bit (Kernighan trick).
        word &= word - 1;
        rank -= 1;
    }
    word.trailing_zeros()
}

/// Hardware BMI2 `select1` using `PDEP` + `TZCNT` (2 instructions, ~4 cycles).
///
/// # Safety
/// Caller must ensure `bmi2` is supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
pub unsafe fn select1_in_word_bmi2(word: u64, rank: u32) -> u32 {
    use std::arch::x86_64::_pdep_u64;
    debug_assert!(rank < word.count_ones());
    let deposited = _pdep_u64(1u64 << rank, word);
    deposited.trailing_zeros()
}

/// Runtime-dispatched `select1` inside a single `u64` word.
#[inline]
pub fn select1_in_word(word: u64, rank: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            // SAFETY: `bmi2` verified at runtime.
            return unsafe { select1_in_word_bmi2(word, rank) };
        }
    }
    select1_in_word_scalar(word, rank)
}

/// Elias-Fano succinct encoding of a monotonically non-decreasing `u64` sequence.
#[derive(Clone, Debug)]
pub struct EliasFano {
    len: usize,
    lower_bits: u32,
    lower_mask: u64,
    /// Tightly packed `lower_bits`-wide integers.
    lower: Vec<u64>,
    /// Unary upper-bits bitvector (`len` 1-bits, at most `2 * len` total bits).
    upper: Vec<u64>,
    /// Exact bit position in `upper` of every `SELECT_SAMPLE_STRIDE`-th `1`-bit.
    select_samples: Vec<u32>,
}

impl EliasFano {
    /// Builds an Elias-Fano structure from a monotonically non-decreasing `values` slice.
    pub fn build(values: &[u64]) -> Self {
        let n = values.len();
        if n == 0 {
            return Self {
                len: 0,
                lower_bits: 0,
                lower_mask: 0,
                lower: Vec::new(),
                upper: Vec::new(),
                select_samples: Vec::new(),
            };
        }

        let max_val = *values.last().unwrap();
        let avg_gap = max_val / (n as u64);
        let lower_bits = if avg_gap == 0 {
            0
        } else {
            (63 - avg_gap.leading_zeros()).min(63)
        };
        let lower_mask = if lower_bits == 0 {
            0
        } else {
            (1u64 << lower_bits) - 1
        };

        // Allocate lower packed bit array (+1 guard word for branchless unaligned 64-bit reads).
        let total_lower_bits = n * (lower_bits as usize);
        let lower_words = total_lower_bits.div_ceil(64) + 1;
        let mut lower = vec![0u64; lower_words];

        // Allocate upper unary bitvector.
        let max_high = (max_val >> lower_bits) as usize;
        let total_upper_bits = max_high + n + 1;
        let upper_words = total_upper_bits.div_ceil(64);
        let mut upper = vec![0u64; upper_words];

        let num_samples = n.div_ceil(SELECT_SAMPLE_STRIDE);
        let mut select_samples = Vec::with_capacity(num_samples);

        for (i, &v) in values.iter().enumerate() {
            debug_assert!(i == 0 || v >= values[i - 1], "EliasFano requires monotone input");

            // Pack lower `lower_bits` bits.
            if lower_bits > 0 {
                let lo = v & lower_mask;
                let bit_pos = i * (lower_bits as usize);
                let word_idx = bit_pos >> 6;
                let bit_off = (bit_pos & 63) as u32;
                lower[word_idx] |= lo << bit_off;
                if bit_off + lower_bits > 64 {
                    lower[word_idx + 1] |= lo >> (64 - bit_off);
                }
            }

            // Set unary bit `(v >> lower_bits) + i` in `upper`.
            let high = (v >> lower_bits) as usize;
            let u_pos = high + i;
            upper[u_pos >> 6] |= 1u64 << (u_pos & 63);

            if i % SELECT_SAMPLE_STRIDE == 0 {
                select_samples.push(u_pos as u32);
            }
        }

        Self {
            len: n,
            lower_bits,
            lower_mask,
            lower,
            upper,
            select_samples,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total memory in bytes (`lower + upper + select_samples`).
    pub fn memory_bytes(&self) -> usize {
        self.lower.len() * 8 + self.upper.len() * 8 + self.select_samples.len() * 4
    }

    /// Average storage overhead in bits per locator.
    pub fn bits_per_locator(&self) -> f64 {
        if self.len == 0 {
            0.0
        } else {
            (self.memory_bytes() as f64 * 8.0) / (self.len as f64)
        }
    }

    /// Extracts the `i`-th lower `lower_bits` field in `O(1)`.
    #[inline]
    fn get_lower(&self, i: usize) -> u64 {
        if self.lower_bits == 0 {
            return 0;
        }
        let bit_pos = i * (self.lower_bits as usize);
        let word_idx = bit_pos >> 6;
        let bit_off = (bit_pos & 63) as u32;
        // SAFETY: `lower` has +1 guard word so `word_idx + 1` is always valid when needed.
        let mut lo = unsafe { *self.lower.get_unchecked(word_idx) } >> bit_off;
        if bit_off + self.lower_bits > 64 {
            lo |= unsafe { *self.lower.get_unchecked(word_idx + 1) } << (64 - bit_off);
        }
        lo & self.lower_mask
    }

    /// Random access `get(i)` in `O(1)` using BMI2 `PDEP`/`TZCNT` `select1`.
    #[inline]
    pub fn get(&self, i: usize) -> u64 {
        debug_assert!(i < self.len);
        let sample_idx = i / SELECT_SAMPLE_STRIDE;
        let mut rem = (i % SELECT_SAMPLE_STRIDE) as u32;
        let start_bit = unsafe { *self.select_samples.get_unchecked(sample_idx) } as usize;

        let mut word_idx = start_bit >> 6;
        let bit_off = start_bit & 63;

        // Mask off bits below `start_bit` in the first word.
        let mut word = unsafe { *self.upper.get_unchecked(word_idx) } & (!0u64 << bit_off);
        loop {
            let pop = word.count_ones();
            if rem < pop {
                let in_word = select1_in_word(word, rem) as usize;
                let u_pos = (word_idx << 6) + in_word;
                let high = (u_pos - i) as u64;
                return (high << self.lower_bits) | self.get_lower(i);
            }
            rem -= pop;
            word_idx += 1;
            word = unsafe { *self.upper.get_unchecked(word_idx) };
        }
    }
}
