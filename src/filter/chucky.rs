//! B2 — Chucky-Style Unified Level Oracle (Dayan & Twitto, SIGMOD 2021).
//!
//! Maps every key across all `L` levels (up to 4 levels: `0..4`) into a single
//! cuckoo filter where each 16-bit slot stores a **Huffman-coded level ID +
//! variable-width fingerprint**:
//! - Level 3 (largest bottom level): 1-bit Huffman code `1`   + 15-bit fingerprint
//! - Level 2:                        2-bit Huffman code `10`  + 14-bit fingerprint
//! - Level 1:                        3-bit Huffman code `100` + 13-bit fingerprint
//! - Level 0 (smallest top level):   3-bit Huffman code `000` + 13-bit fingerprint (non-zero)
//! - Empty slot:                     `0x0000`
//!
//! One probe (at most 2 buckets = 2 cache lines) identifies the exact candidate
//! level(s) across ALL `L` levels simultaneously.

use crate::filter::monkey::hash_key_64;

const BUCKET_SLOTS: usize = 4;
const MAX_KICKS: usize = 512;

/// Single 4-slot cuckoo bucket (8 bytes -> 8 buckets per 64B cache line).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Bucket {
    slots: [u16; BUCKET_SLOTS],
}

/// Encodes `(level: 0..4, raw_fp: u16)` into a non-zero 16-bit Huffman-coded slot.
#[inline]
const fn encode_slot(level: u8, raw_fp: u16) -> u16 {
    match level {
        3 => {
            // 1-bit code `1` in bit 0 + 15-bit fingerprint in bits 1..16 (always odd => non-zero)
            ((raw_fp & 0x7FFF) << 1) | 0b1
        }
        2 => {
            // 2-bit code `10` in bits 0..2 + 14-bit fingerprint in bits 2..16 (always non-zero)
            ((raw_fp & 0x3FFF) << 2) | 0b10
        }
        1 => {
            // 3-bit code `100` in bits 0..3 + 13-bit fingerprint in bits 3..16 (always non-zero)
            ((raw_fp & 0x1FFF) << 3) | 0b100
        }
        _ => {
            // Level 0: 3-bit code `000` in bits 0..3 + 13-bit non-zero fingerprint in bits 3..16
            let fp13 = raw_fp & 0x1FFF;
            let nz = if fp13 == 0 { 1 } else { fp13 };
            nz << 3
        }
    }
}

/// Decodes a non-zero 16-bit slot into `(level, fp_for_matching, mask_bits)`.
/// Returns `None` if `slot == 0` (empty).
#[inline]
const fn decode_slot(slot: u16) -> Option<(u8, u16, u16)> {
    if slot == 0 {
        return None;
    }
    if (slot & 0b1) != 0 {
        Some((3, slot >> 1, 0x7FFF))
    } else if (slot & 0b11) == 0b10 {
        Some((2, slot >> 2, 0x3FFF))
    } else if (slot & 0b111) == 0b100 {
        Some((1, slot >> 3, 0x1FFF))
    } else {
        Some((0, slot >> 3, 0x1FFF))
    }
}

/// Extracts the 13-bit base fingerprint used for cuckoo alternate-bucket hashing
/// (identical across all levels so kicking preserves invertibility!).
#[inline]
const fn base_fp13(slot: u16) -> u16 {
    match decode_slot(slot) {
        Some((_, fp, _)) => fp & 0x1FFF,
        None => 0,
    }
}

/// Unified Chucky-style cuckoo level oracle supporting up to 4 LSM levels (`0..4`).
#[derive(Clone, Debug)]
pub struct ChuckyOracle {
    buckets: Vec<Bucket>,
    bucket_mask: usize,
    count: usize,
    overflow_mask: u8,
}

impl ChuckyOracle {
    /// Allocates a Chucky oracle sized for `total_keys` (power-of-two buckets,
    /// ~88% target load factor -> ~18.2 bits/key including Huffman level IDs).
    pub fn with_capacity(total_keys: usize) -> Self {
        let min_slots = ((total_keys as f64) / 0.85).ceil() as usize;
        let min_buckets = min_slots.div_ceil(BUCKET_SLOTS).max(2);
        let num_buckets = min_buckets.next_power_of_two();
        Self {
            buckets: vec![Bucket::default(); num_buckets],
            bucket_mask: num_buckets - 1,
            count: 0,
            overflow_mask: 0,
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.buckets.len() * std::mem::size_of::<Bucket>()
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Number of overflowed levels (0 in normal operation; guarantees 0 false negatives).
    #[inline]
    pub const fn overflow_mask(&self) -> u8 {
        self.overflow_mask
    }

    #[inline]
    fn key_hashes(&self, key: &[u8]) -> (usize, u16) {
        let h = hash_key_64(key);
        let b1 = (h as usize) & self.bucket_mask;
        let raw_fp = ((h >> 32) as u16) & 0x7FFF;
        // Guarantee non-zero 13-bit base fingerprint so alt_bucket != b1.
        let fp = if (raw_fp & 0x1FFF) == 0 {
            raw_fp | 1
        } else {
            raw_fp
        };
        (b1, fp)
    }

    #[inline]
    fn alt_bucket(&self, b: usize, fp13: u16) -> usize {
        let h_fp = (fp13 as usize).wrapping_mul(0x5BD1_E995);
        (b ^ h_fp) & self.bucket_mask
    }

    /// Inserts `(key, level)` (`level in 0..4`).
    pub fn insert(&mut self, key: &[u8], level: u8) -> bool {
        debug_assert!(level < 4);
        let (b1, raw_fp) = self.key_hashes(key);
        let mut slot = encode_slot(level, raw_fp);
        let fp13 = base_fp13(slot);
        let b2 = self.alt_bucket(b1, fp13);

        // Try direct placement in b1 or b2.
        for s in &mut self.buckets[b1].slots {
            if *s == 0 {
                *s = slot;
                self.count += 1;
                return true;
            }
        }
        for s in &mut self.buckets[b2].slots {
            if *s == 0 {
                *s = slot;
                self.count += 1;
                return true;
            }
        }

        // Cuckoo eviction loop.
        let mut cur_b = if (self.count & 1) == 0 { b1 } else { b2 };
        let mut kick_rng = (b1 as u64) ^ ((raw_fp as u64) << 16) ^ (self.count as u64);
        for _ in 0..MAX_KICKS {
            kick_rng = kick_rng.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            let victim_idx = ((kick_rng >> 32) as usize) & (BUCKET_SLOTS - 1);
            std::mem::swap(&mut slot, &mut self.buckets[cur_b].slots[victim_idx]);
            let v_fp13 = base_fp13(slot);
            cur_b = self.alt_bucket(cur_b, v_fp13);
            for s in &mut self.buckets[cur_b].slots {
                if *s == 0 {
                    *s = slot;
                    self.count += 1;
                    return true;
                }
            }
        }

        // Rare table-full fallback: mark level in overflow_mask so false negatives remain 0!
        if let Some((lvl, _, _)) = decode_slot(slot) {
            self.overflow_mask |= 1u8 << lvl;
        }
        false
    }

    /// Probes both candidate buckets in one shot and returns a 4-bit mask of
    /// matching candidate levels (`bit i == 1` => key may exist in level `i`).
    #[inline]
    pub fn probe_levels(&self, key: &[u8]) -> u8 {
        let (b1, raw_fp) = self.key_hashes(key);
        let fp13 = raw_fp & 0x1FFF;
        let b2 = self.alt_bucket(b1, fp13);

        let mut mask = self.overflow_mask;
        for &slot in &self.buckets[b1].slots {
            if let Some((lvl, s_fp, f_mask)) = decode_slot(slot)
                && (raw_fp & f_mask) == s_fp
            {
                mask |= 1u8 << lvl;
            }
        }
        for &slot in &self.buckets[b2].slots {
            if let Some((lvl, s_fp, f_mask)) = decode_slot(slot)
                && (raw_fp & f_mask) == s_fp
            {
                mask |= 1u8 << lvl;
            }
        }
        mask
    }
}
