//! Part A (A5) — Language-Aware Value Coding (Order-1 Context rANS Entropy Coder),
//! Fast LZ77 Baseline, Per-Block Codec Selector, and Per-Value Model Surprise
//! Novelty Signal wired into A3 `DecayTopK`.

use std::mem::MaybeUninit;
use std::sync::Arc;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
const RANS_L: u32 = 1 << 16;
const RCP_SHIFT: u32 = 44;
const ENCODE_STACK_WORDS: usize = 1024;

/// Fixed-shift reciprocals `ceil(2^44 / f)` for exact division of any
/// `x < f << 20` (`1 <= f <= PROB_SCALE`) without `u64` overflow or `div`.
///
/// Proof: write `rcp * f = 2^44 + e` with `0 <= e < f <= 4096`.
/// - Overflow: `x * rcp <= (f * 2^20 - 1) * (2^44 + f - 1) / f < 2^64` because `f^2 <= 2^24`.
/// - Exactness: `x * e < f^2 * 2^20 <= 2^44`, so `floor(x * rcp / 2^44) == floor(x / f)`.
static RCP_TABLE: [u64; (PROB_SCALE as usize) + 1] = {
    let mut t = [0u64; (PROB_SCALE as usize) + 1];
    let mut f = 1usize;
    while f <= PROB_SCALE as usize {
        t[f] = (1u64 << RCP_SHIFT).div_ceil(f as u64);
        f += 1;
    }
    t
};

/// Codec identifier stored as the 1-byte header of every `AdaptiveBlockCodec` output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BlockCodecKind {
    Raw = 0,
    LzBaseline = 1,
    LangRans = 2,
}

/// Order-1 context rANS entropy coder trained on natural-language agent text.
///
/// For each previous-byte context `ctx in 0..256`, stores a Laplace-smoothed
/// frequency distribution summing to `PROB_SCALE = 4096` (every byte `0..=255`
/// has frequency `>= 1` so arbitrary UTF-8 or binary bytes encode losslessly).
#[derive(Clone)]
pub struct LangCodec {
    /// Packed `(freq << 16) | cdf` per `(ctx, sym)` (`256 × 256 × 4 B = 256 KiB`).
    /// Immutable after `train()`, shared via `Arc` so `clone()` is O(1).
    freq_cdf: Arc<[[u32; 256]]>,
    /// Single-lookup decode table (`256 × 4096 × 4 B = 4 MiB`), packed as
    /// `(freq << 20) | (sym << 12) | (slot - cdf)`.
    /// Placing `freq` in bits `20..32` and `rem = slot - cdf` in bits `0..12`
    /// keeps `freq` shift-only and `rem` mask-only on the serial decode path.
    decode_lut: Arc<[[u32; PROB_SCALE as usize]]>,
    /// Mean bits/char observed on the training corpus (used as surprise baseline).
    train_baseline_bpc: f64,
}

impl LangCodec {
    /// Trains an Order-1 context rANS model from a **training** corpus of text records.
    pub fn train<'a, I>(docs: I) -> Self
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        let mut counts = vec![[1u64; 256]; 256]; // Laplace smoothing (min count 1)
        let mut total_bytes = 0usize;

        for doc in docs {
            let mut ctx = 0usize;
            for &b in doc {
                counts[ctx][b as usize] += 16;
                ctx = b as usize;
                total_bytes += 1;
            }
        }

        let mut freq_cdf = vec![[0u32; 256]; 256];
        let mut decode_lut = vec![[0u32; PROB_SCALE as usize]; 256];

        for ctx in 0..256usize {
            let sum: u64 = counts[ctx].iter().sum();
            let mut scaled = [1u32; 256];
            let mut used = 256u32;
            let remaining = PROB_SCALE - 256; // 3840 slots to distribute proportionally

            for s in 0..256usize {
                let extra = ((counts[ctx][s] as u128 * remaining as u128) / sum as u128) as u32;
                scaled[s] += extra;
                used += extra;
            }

            // Distribute any rounding remainder to the highest-frequency symbols in `ctx`.
            let mut rem = PROB_SCALE - used;
            if rem > 0 {
                let mut order: Vec<usize> = (0..256).collect();
                order.sort_unstable_by(|&a, &b| counts[ctx][b].cmp(&counts[ctx][a]));
                let mut k = 0;
                while rem > 0 {
                    scaled[order[k % 256]] += 1;
                    rem -= 1;
                    k += 1;
                }
            }

            let mut acc = 0u32;
            for s in 0..256usize {
                let f = scaled[s];
                freq_cdf[ctx][s] = (f << 16) | acc;
                let base_entry = (f << 20) | ((s as u32) << 12);
                for slot in acc..(acc + f) {
                    decode_lut[ctx][slot as usize] = base_entry | (slot - acc);
                }
                acc += f;
            }
            debug_assert_eq!(acc, PROB_SCALE);
        }

        // Compute average training cross-entropy (bits/char) as the surprise baseline.
        let mut total_bits = 0.0f64;
        let train_baseline_bpc = if total_bytes > 0 {
            let mut weighted_n = 0.0f64;
            for ctx in 0..256usize {
                for s in 0..256usize {
                    let c = counts[ctx][s].saturating_sub(1) as f64 / 16.0;
                    if c > 0.0 {
                        let f = freq_cdf[ctx][s] >> 16;
                        let p = f as f64 / PROB_SCALE as f64;
                        total_bits += c * (-p.log2());
                        weighted_n += c;
                    }
                }
            }
            if weighted_n > 0.0 {
                total_bits / weighted_n
            } else {
                4.0
            }
        } else {
            8.0
        };

        Self {
            freq_cdf: Arc::from(freq_cdf),
            decode_lut: Arc::from(decode_lut),
            train_baseline_bpc,
        }
    }

    #[inline]
    pub const fn baseline_bits_per_char(&self) -> f64 {
        self.train_baseline_bpc
    }

    /// Computes per-value **model surprise** in bits/char:
    /// `-(1/N) Σ log2(P(b_i | b_{i-1}))`.
    ///
    /// Boilerplate / expected text has low surprise; novel anomalies, rare terms,
    /// or unexpected tool errors have high surprise.
    #[inline]
    pub fn surprise_bits_per_char(&self, data: &[u8]) -> f64 {
        if data.is_empty() {
            return 0.0;
        }
        let mut bits = 0.0f64;
        let mut ctx = 0usize;
        for &b in data {
            let f = (self.freq_cdf[ctx][b as usize] >> 16) as f64;
            bits += (PROB_BITS as f64) - f.log2();
            ctx = b as usize;
        }
        bits / (data.len() as f64)
    }

    /// Computes a novelty-boosted initial importance `s0` for A3 `DecayTopK`:
    /// memories with surprise above `train_baseline_bpc` get boosted proportionally.
    #[inline]
    pub fn novelty_boosted_s0(&self, base_s0: f64, data: &[u8]) -> f64 {
        let surprise = self.surprise_bits_per_char(data);
        let excess = (surprise - self.train_baseline_bpc).max(0.0);
        base_s0 * (1.0 + excess)
    }

    /// Encodes `data` losslessly using Order-1 rANS.
    pub fn encode(&self, data: &[u8]) -> Vec<u8> {
        let n = data.len();
        if n == 0 {
            let mut out = Vec::with_capacity(8);
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&RANS_L.to_le_bytes());
            return out;
        }

        let freq_cdf: &[[u32; 256]; 256] = self.freq_cdf.as_ref().try_into().unwrap();
        let mut state: u32 = RANS_L;

        // Fast path for short/medium payloads: emit at most 1 u16 word per input byte
        // backwards into a stack buffer so the encoded stream is already in on-disk order
        // with a single exact-sized output heap allocation.
        if n <= ENCODE_STACK_WORDS {
            let mut buf: [MaybeUninit<u16>; ENCODE_STACK_WORDS] =
                [const { MaybeUninit::uninit() }; ENCODE_STACK_WORDS];
            let mut widx = ENCODE_STACK_WORDS;

            // Encode in reverse order so forward decoding reads in natural order.
            // Carrying `sym` from the previous iteration's `ctx` loads 1 byte/step
            // and removes the `i == 0` branch from the loop body.
            let mut sym = data[n - 1] as usize;
            for i in (1..n).rev() {
                let ctx = data[i - 1] as usize;
                let fc = freq_cdf[ctx][sym];
                let f = fc >> 16;
                let start = fc & 0xFFFF;
                let x_max = f << 20;
                if state >= x_max {
                    widx -= 1;
                    // SAFETY: `n <= ENCODE_STACK_WORDS` and each byte emits at most 1 word.
                    unsafe {
                        buf.get_unchecked_mut(widx).write((state as u16).to_le());
                    }
                    state >>= 16;
                }
                let rcp = RCP_TABLE[f as usize];
                let q = ((state as u64).wrapping_mul(rcp) >> RCP_SHIFT) as u32;
                state = q
                    .wrapping_mul(PROB_SCALE - f)
                    .wrapping_add(state.wrapping_add(start));
                sym = ctx;
            }
            {
                let fc = freq_cdf[0][sym];
                let f = fc >> 16;
                let start = fc & 0xFFFF;
                let x_max = f << 20;
                if state >= x_max {
                    widx -= 1;
                    unsafe {
                        buf.get_unchecked_mut(widx).write((state as u16).to_le());
                    }
                    state >>= 16;
                }
                let rcp = RCP_TABLE[f as usize];
                let q = ((state as u64).wrapping_mul(rcp) >> RCP_SHIFT) as u32;
                state = q
                    .wrapping_mul(PROB_SCALE - f)
                    .wrapping_add(state.wrapping_add(start));
            }

            let word_count = ENCODE_STACK_WORDS - widx;
            let byte_len = word_count * 2;
            let mut out = Vec::with_capacity(8 + byte_len);
            #[cfg(target_endian = "little")]
            {
                // SAFETY: `out` has capacity `8 + byte_len`, and `buf[widx..ENCODE_STACK_WORDS]`
                // was initialized with `.to_le()` words above.
                unsafe {
                    let dst = out.as_mut_ptr();
                    std::ptr::copy_nonoverlapping((n as u32).to_le_bytes().as_ptr(), dst, 4);
                    std::ptr::copy_nonoverlapping(state.to_le_bytes().as_ptr(), dst.add(4), 4);
                    if byte_len > 0 {
                        let src = buf.as_ptr().add(widx) as *const u8;
                        std::ptr::copy_nonoverlapping(src, dst.add(8), byte_len);
                    }
                    out.set_len(8 + byte_len);
                }
            }
            #[cfg(not(target_endian = "little"))]
            {
                out.extend_from_slice(&(n as u32).to_le_bytes());
                out.extend_from_slice(&state.to_le_bytes());
                for j in widx..ENCODE_STACK_WORDS {
                    let w = unsafe { buf[j].assume_init() }.to_le();
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            return out;
        }

        self.encode_large(data, freq_cdf, state)
    }

    fn encode_large(&self, data: &[u8], freq_cdf: &[[u32; 256]; 256], mut state: u32) -> Vec<u8> {
        let n = data.len();
        let mut words: Vec<u16> = Vec::with_capacity(n / 2 + 8);
        let mut sym = data[n - 1] as usize;
        for i in (1..n).rev() {
            let ctx = data[i - 1] as usize;
            let fc = freq_cdf[ctx][sym];
            let f = fc >> 16;
            let start = fc & 0xFFFF;
            let x_max = f << 20;
            if state >= x_max {
                words.push(state as u16);
                state >>= 16;
            }
            let rcp = RCP_TABLE[f as usize];
            let q = ((state as u64).wrapping_mul(rcp) >> RCP_SHIFT) as u32;
            state = q
                .wrapping_mul(PROB_SCALE - f)
                .wrapping_add(state.wrapping_add(start));
            sym = ctx;
        }
        {
            let fc = freq_cdf[0][sym];
            let f = fc >> 16;
            let start = fc & 0xFFFF;
            let x_max = f << 20;
            if state >= x_max {
                words.push(state as u16);
                state >>= 16;
            }
            let rcp = RCP_TABLE[f as usize];
            let q = ((state as u64).wrapping_mul(rcp) >> RCP_SHIFT) as u32;
            state = q
                .wrapping_mul(PROB_SCALE - f)
                .wrapping_add(state.wrapping_add(start));
        }

        // Format: [orig_len: u32][final_state: u32][words reversed as u16 LE...]
        let byte_len = words.len() * 2;
        let mut out = Vec::with_capacity(8 + byte_len);
        // SAFETY: `out` has capacity `8 + byte_len`, every byte is written before `set_len`.
        unsafe {
            let dst = out.as_mut_ptr();
            std::ptr::copy_nonoverlapping((n as u32).to_le_bytes().as_ptr(), dst, 4);
            std::ptr::copy_nonoverlapping(state.to_le_bytes().as_ptr(), dst.add(4), 4);
            let mut p = dst.add(8);
            for &w in words.iter().rev() {
                std::ptr::copy_nonoverlapping(w.to_le_bytes().as_ptr(), p, 2);
                p = p.add(2);
            }
            out.set_len(8 + byte_len);
        }
        out
    }

    /// Decodes an Order-1 rANS buffer back to the exact original bytes.
    pub fn decode(&self, encoded: &[u8]) -> Option<Vec<u8>> {
        if encoded.len() < 8 {
            return None;
        }
        let orig_len = u32::from_le_bytes(encoded[0..4].try_into().ok()?) as usize;
        let mut state = u32::from_le_bytes(encoded[4..8].try_into().ok()?);
        if orig_len == 0 {
            return Some(Vec::new());
        }
        // The most frequent symbol can take at least 0.093 bits, so one encoded byte
        // yields at most ~86 output bytes. Reject claims above 128x before allocating.
        if orig_len > encoded.len().saturating_mul(128) {
            return None;
        }

        let lut: &[[u32; PROB_SCALE as usize]; 256] = self.decode_lut.as_ref().try_into().unwrap();
        if state < RANS_L {
            return Self::decode_low_state(lut, orig_len, state, encoded);
        }

        let mut cursor = 8usize;
        let end = encoded.len();
        let mut out: Vec<u8> = Vec::with_capacity(orig_len);
        let dst = out.as_mut_ptr();
        let mut ctx = 0usize;
        let mut i = 0usize;

        // With `initial_state >= RANS_L`, after each step `state >= 16`, so reading
        // at most one `u16` word restores `state >= 16 << 16 >= RANS_L`.
        while i < orig_len && cursor + 2 <= end {
            let slot = (state & (PROB_SCALE - 1)) as usize;
            let entry = lut[ctx][slot];
            let f = entry >> 20;
            let sym = ((entry >> 12) & 0xFF) as usize;
            let rem = entry & (PROB_SCALE - 1);

            state = f.wrapping_mul(state >> PROB_BITS).wrapping_add(rem);
            if state < RANS_L {
                let w = u16::from_le_bytes([encoded[cursor], encoded[cursor + 1]]) as u32;
                state = (state << 16) | w;
                cursor += 2;
            }
            // SAFETY: `i < orig_len` and `out` has capacity `orig_len`.
            unsafe {
                dst.add(i).write(sym as u8);
            }
            i += 1;
            ctx = sym;
        }
        // Tail: `cursor + 2 > end` is monotonic, so no more words can ever be read.
        while i < orig_len {
            let slot = (state & (PROB_SCALE - 1)) as usize;
            let entry = lut[ctx][slot];
            let f = entry >> 20;
            let sym = ((entry >> 12) & 0xFF) as usize;
            let rem = entry & (PROB_SCALE - 1);

            state = f.wrapping_mul(state >> PROB_BITS).wrapping_add(rem);
            // SAFETY: `i < orig_len` and `out` has capacity `orig_len`.
            unsafe {
                dst.add(i).write(sym as u8);
            }
            i += 1;
            ctx = sym;
        }
        // SAFETY: all `orig_len` bytes in `0..orig_len` were initialized above.
        unsafe {
            out.set_len(orig_len);
        }
        Some(out)
    }

    #[cold]
    fn decode_low_state(
        lut: &[[u32; PROB_SCALE as usize]; 256],
        orig_len: usize,
        mut state: u32,
        encoded: &[u8],
    ) -> Option<Vec<u8>> {
        let mut cursor = 8usize;
        let mut out = Vec::with_capacity(orig_len);
        let mut ctx = 0usize;
        for _ in 0..orig_len {
            let slot = (state & (PROB_SCALE - 1)) as usize;
            let entry = lut[ctx][slot];
            let f = entry >> 20;
            let sym = ((entry >> 12) & 0xFF) as usize;
            let rem = entry & (PROB_SCALE - 1);

            state = f.wrapping_mul(state >> PROB_BITS).wrapping_add(rem);
            while state < RANS_L && cursor + 2 <= encoded.len() {
                let w = u16::from_le_bytes([encoded[cursor], encoded[cursor + 1]]) as u32;
                state = (state << 16) | w;
                cursor += 2;
            }
            out.push(sym as u8);
            ctx = sym;
        }
        Some(out)
    }
}

/// Fast, zero-dependency LZ77 hash-chain baseline (matches standard LZ-family compression).
pub fn lz_encode(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() + 8);
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    if src.len() < 8 {
        if !src.is_empty() {
            out.push(0x00);
            out.extend_from_slice(&(src.len() as u16).to_le_bytes());
            out.extend_from_slice(src);
        }
        return out;
    }

    const TBL_BITS: usize = 12;
    const TBL_SIZE: usize = 1 << TBL_BITS;
    let mut head = [u32::MAX; TBL_SIZE];
    let mut lit_start = 0usize;
    let mut pos = 0usize;

    while pos + 4 <= src.len() {
        let s = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
        let slot = (s.wrapping_mul(0x9E37_79B1) >> (32 - TBL_BITS)) as usize;
        let prev = head[slot];
        head[slot] = pos as u32;

        if prev != u32::MAX {
            let p = prev as usize;
            let dist = pos - p;
            if dist <= u16::MAX as usize && src[p..p + 4] == src[pos..pos + 4] {
                let mut mlen = 4usize;
                let max_m = (src.len() - pos).min(255);
                while mlen < max_m && src[p + mlen] == src[pos + mlen] {
                    mlen += 1;
                }
                if mlen >= 5 {
                    if pos > lit_start {
                        emit_lz_lit(&mut out, &src[lit_start..pos]);
                    }
                    out.push(0x01);
                    out.extend_from_slice(&(dist as u16).to_le_bytes());
                    out.push(mlen as u8);
                    pos += mlen;
                    lit_start = pos;
                    continue;
                }
            }
        }
        pos += 1;
    }
    if lit_start < src.len() {
        emit_lz_lit(&mut out, &src[lit_start..]);
    }
    out
}

fn emit_lz_lit(out: &mut Vec<u8>, mut s: &[u8]) {
    while !s.is_empty() {
        let ch = s.len().min(u16::MAX as usize);
        out.push(0x00);
        out.extend_from_slice(&(ch as u16).to_le_bytes());
        out.extend_from_slice(&s[..ch]);
        s = &s[ch..];
    }
}

/// Decodes a buffer produced by `lz_encode`.
pub fn lz_decode(encoded: &[u8]) -> Option<Vec<u8>> {
    if encoded.len() < 4 {
        return None;
    }
    let orig_len = u32::from_le_bytes(encoded[0..4].try_into().ok()?) as usize;
    // A copy record spends 4 bytes and emits at most 255 bytes, so 64x is a hard upper bound.
    if orig_len > encoded.len().saturating_mul(64) {
        return None;
    }
    let mut out = Vec::with_capacity(orig_len);
    let mut c = 4usize;
    while c < encoded.len() {
        match encoded[c] {
            0x00 => {
                let header = encoded.get(c..c.checked_add(3)?)?;
                let len = u16::from_le_bytes([header[1], header[2]]) as usize;
                c += 3;
                let literal = encoded.get(c..c.checked_add(len)?)?;
                out.extend_from_slice(literal);
                c += len;
            }
            0x01 => {
                let header = encoded.get(c..c.checked_add(4)?)?;
                let dist = u16::from_le_bytes([header[1], header[2]]) as usize;
                let len = header[3] as usize;
                c += 4;
                let start = out.len().checked_sub(dist)?;
                if dist == 0 {
                    return None;
                }
                for i in 0..len {
                    let b = *out.get(start.checked_add(i)?)?;
                    out.push(b);
                }
            }
            _ => return None,
        }
        if out.len() > orig_len {
            return None;
        }
    }
    if out.len() == orig_len {
        Some(out)
    } else {
        None
    }
}

/// Per-block adaptive codec choosing the smallest representation among
/// `{ Raw, LzBaseline, LangRans }`.
pub struct AdaptiveBlockCodec {
    lang: LangCodec,
}

impl AdaptiveBlockCodec {
    pub fn new(lang: LangCodec) -> Self {
        Self { lang }
    }

    pub fn lang(&self) -> &LangCodec {
        &self.lang
    }

    /// Encodes `data`, picking the smallest of Raw, LZ77, or Order-1 rANS.
    pub fn encode(&self, data: &[u8]) -> (Vec<u8>, BlockCodecKind) {
        let rans = self.lang.encode(data);
        let lz = lz_encode(data);

        let raw_size = 1 + data.len();
        let lz_size = 1 + lz.len();
        let rans_size = 1 + rans.len();

        if rans_size <= lz_size && rans_size < raw_size {
            let mut out = Vec::with_capacity(rans_size);
            out.push(BlockCodecKind::LangRans as u8);
            out.extend_from_slice(&rans);
            (out, BlockCodecKind::LangRans)
        } else if lz_size < raw_size {
            let mut out = Vec::with_capacity(lz_size);
            out.push(BlockCodecKind::LzBaseline as u8);
            out.extend_from_slice(&lz);
            (out, BlockCodecKind::LzBaseline)
        } else {
            let mut out = Vec::with_capacity(raw_size);
            out.push(BlockCodecKind::Raw as u8);
            out.extend_from_slice(data);
            (out, BlockCodecKind::Raw)
        }
    }

    /// Decodes any block encoded by `AdaptiveBlockCodec::encode`.
    pub fn decode(&self, buf: &[u8]) -> Option<Vec<u8>> {
        let (&tag, body) = buf.split_first()?;
        match tag {
            0 => Some(body.to_vec()),
            1 => lz_decode(body),
            2 => self.lang.decode(body),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AdaptiveBlockCodec, LangCodec, lz_decode, lz_encode};
    use crate::algebra::{CoreHlc, ValueLocator};
    use crate::crystal::{DecayNamespace, DecayTopK};

    #[test]
    fn a5_lang_rans_and_lz_exact_roundtrip_plus_novelty_outranks_boilerplate() {
        let train = [
            b"Agent memory: user is building a Rust storage engine with WAL durability and SIMD kernels.".as_slice(),
            b"Agent memory: user prefers concise replies, zero stubs, and real benchmark tables.".as_slice(),
            b"Agent memory: compaction verified via LtHash and CRC32C checksums on NVMe.".as_slice(),
            b"Agent memory: user asked to keep negative results honestly documented in BENCHMARKS.md.".as_slice(),
        ];
        let codec = LangCodec::train(train.iter().copied());
        let adaptive = AdaptiveBlockCodec::new(codec.clone());

        // Exact roundtrip on held-out text, empty slice, 1-byte slice, and arbitrary binary.
        let cases: &[&[u8]] = &[
            b"",
            b"x",
            b"Agent memory: user confirmed light-cone commit reduced put p999 by 62x on btrfs.",
            &[0u8, 1, 2, 128, 254, 255, 0, 255, 42, 42, 42],
        ];
        for &c in cases {
            let enc = codec.encode(c);
            assert_eq!(codec.decode(&enc).as_deref(), Some(c));

            let lz = lz_encode(c);
            assert_eq!(lz_decode(&lz).as_deref(), Some(c));

            let (ad, _) = adaptive.encode(c);
            assert_eq!(adaptive.decode(&ad).as_deref(), Some(c));
        }

        // Novelty signal wired into A3 DecayTopK: a surprising anomaly must outrank boilerplate!
        let boilerplate = b"Agent memory: user is building a Rust storage engine with WAL durability.";
        let novel_alert = b"CRITICAL_FAULT_0xDEADBEEF: NVMe sector LBA#9948217 CRC mismatch!";

        let s_boiler = codec.surprise_bits_per_char(boilerplate);
        let s_novel = codec.surprise_bits_per_char(novel_alert);
        assert!(
            s_novel > s_boiler + 1.0,
            "expected novel alert surprise ({s_novel:.2}) > boilerplate ({s_boiler:.2})"
        );

        let ns = DecayNamespace::from_half_life(86_400.0, 0.0);
        let mut topk = DecayTopK::<4>::new(ns);
        let mut hlc = CoreHlc::new(0);

        let loc_boiler = ValueLocator::new(0, 100);
        let loc_novel = ValueLocator::new(0, 200);
        // Same base_s0 = 1.0, same timestamp t0 = 1000.0; novelty boost makes novel rank #1!
        topk.insert(
            codec.novelty_boosted_s0(1.0, boilerplate),
            1000.0,
            hlc.next(1),
            loc_boiler,
        );
        topk.insert(
            codec.novelty_boosted_s0(1.0, novel_alert),
            1000.0,
            hlc.next(2),
            loc_novel,
        );
        assert_eq!(topk.top_k()[0].locator, loc_novel);
    }

    struct RefLangCodec {
        freq: Box<[[u16; 256]; 256]>,
        cdf: Box<[[u16; 256]; 256]>,
        slot_to_sym: Box<[[u8; super::PROB_SCALE as usize]; 256]>,
    }

    impl RefLangCodec {
        fn train(docs: &[&[u8]]) -> Self {
            let mut counts = vec![[1u64; 256]; 256];
            for doc in docs {
                let mut ctx = 0usize;
                for &b in *doc {
                    counts[ctx][b as usize] += 16;
                    ctx = b as usize;
                }
            }
            let mut freq = vec![[0u16; 256]; 256].into_boxed_slice();
            let mut cdf = vec![[0u16; 256]; 256].into_boxed_slice();
            let mut slot_to_sym =
                vec![[0u8; super::PROB_SCALE as usize]; 256].into_boxed_slice();
            for ctx in 0..256usize {
                let sum: u64 = counts[ctx].iter().sum();
                let mut scaled = [1u32; 256];
                let mut used = 256u32;
                let remaining = super::PROB_SCALE - 256;
                for s in 0..256usize {
                    let extra =
                        ((counts[ctx][s] as u128 * remaining as u128) / sum as u128) as u32;
                    scaled[s] += extra;
                    used += extra;
                }
                let mut rem = super::PROB_SCALE - used;
                if rem > 0 {
                    let mut order: Vec<usize> = (0..256).collect();
                    order.sort_unstable_by(|&a, &b| counts[ctx][b].cmp(&counts[ctx][a]));
                    let mut k = 0;
                    while rem > 0 {
                        scaled[order[k % 256]] += 1;
                        rem -= 1;
                        k += 1;
                    }
                }
                let mut acc = 0u32;
                for s in 0..256usize {
                    freq[ctx][s] = scaled[s] as u16;
                    cdf[ctx][s] = acc as u16;
                    for slot in acc..(acc + scaled[s]) {
                        slot_to_sym[ctx][slot as usize] = s as u8;
                    }
                    acc += scaled[s];
                }
            }
            Self {
                freq: freq.try_into().ok().unwrap(),
                cdf: cdf.try_into().ok().unwrap(),
                slot_to_sym: slot_to_sym.try_into().ok().unwrap(),
            }
        }

        fn encode(&self, data: &[u8]) -> Vec<u8> {
            let n = data.len();
            let mut words: Vec<u16> = Vec::with_capacity(n / 2 + 8);
            let mut state: u32 = super::RANS_L;
            for i in (0..n).rev() {
                let ctx = if i == 0 { 0 } else { data[i - 1] as usize };
                let sym = data[i] as usize;
                let f = self.freq[ctx][sym] as u32;
                let start = self.cdf[ctx][sym] as u32;
                let x_max = f << (16 + 16 - super::PROB_BITS);
                while state >= x_max {
                    words.push((state & 0xFFFF) as u16);
                    state >>= 16;
                }
                state = ((state / f) << super::PROB_BITS) + (state % f) + start;
            }
            let mut out = Vec::with_capacity(8 + words.len() * 2);
            out.extend_from_slice(&(n as u32).to_le_bytes());
            out.extend_from_slice(&state.to_le_bytes());
            for &w in words.iter().rev() {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        }

        fn decode(&self, encoded: &[u8]) -> Option<Vec<u8>> {
            if encoded.len() < 8 {
                return None;
            }
            let orig_len = u32::from_le_bytes(encoded[0..4].try_into().ok()?) as usize;
            let mut state = u32::from_le_bytes(encoded[4..8].try_into().ok()?);
            let mut cursor = 8usize;
            let mut out = Vec::with_capacity(orig_len);
            let mut ctx = 0usize;
            for _ in 0..orig_len {
                let slot = (state & (super::PROB_SCALE - 1)) as usize;
                let sym = self.slot_to_sym[ctx][slot] as usize;
                let f = self.freq[ctx][sym] as u32;
                let start = self.cdf[ctx][sym] as u32;
                state = f * (state >> super::PROB_BITS) + (slot as u32) - start;
                while state < super::RANS_L && cursor + 2 <= encoded.len() {
                    let w = u16::from_le_bytes([encoded[cursor], encoded[cursor + 1]]) as u32;
                    state = (state << 16) | w;
                    cursor += 2;
                }
                out.push(sym as u8);
                ctx = sym;
            }
            Some(out)
        }
    }

    #[test]
    fn rcp_table_exact_and_no_overflow() {
        for f in 1..=super::PROB_SCALE {
            let rcp = super::RCP_TABLE[f as usize];
            let x_max = (f as u64) << 20;
            // Check boundaries and strided samples covering the full `[0, f << 20)` domain.
            let checks = [
                0u64,
                1,
                (f - 1) as u64,
                f as u64,
                (f + 1) as u64,
                (super::RANS_L - 1) as u64,
                super::RANS_L as u64,
                (super::RANS_L + 1) as u64,
                x_max / 2 - 1,
                x_max / 2,
                x_max - f as u64 - 1,
                x_max - f as u64,
                x_max - 2,
                x_max - 1,
            ];
            for x in checks {
                if x < x_max && x <= u32::MAX as u64 {
                    let x32 = x as u32;
                    let prod = x
                        .checked_mul(rcp)
                        .expect("rcp multiply must not overflow u64");
                    let q = (prod >> super::RCP_SHIFT) as u32;
                    assert_eq!(q, x32 / f, "mismatch for x={x32}, f={f}");
                    let recomputed = q
                        .wrapping_mul(super::PROB_SCALE - f)
                        .wrapping_add(x32);
                    let expected = ((x32 / f) << super::PROB_BITS) + (x32 % f);
                    assert_eq!(recomputed, expected, "rans state mismatch for x={x32}, f={f}");
                }
            }
        }
    }

    #[test]
    fn differential_encode_decode_boundaries_and_models() {
        let prose: &[&[u8]] = &[
            b"Agent memory: user is building a Rust storage engine with WAL durability and SIMD kernels.",
            b"Agent memory: user prefers concise replies, zero stubs, and real benchmark tables.",
            b"Agent memory: compaction verified via LtHash and CRC32C checksums on NVMe.",
        ];
        let single_byte_corpus: &[&[u8]] = &[&[b'A'; 4096]];
        let empty_corpus: &[&[u8]] = &[];
        let binary_corpus: &[&[u8]] = &[&(0u8..=255).collect::<Vec<u8>>()];

        let lengths = [
            0usize,
            1,
            2,
            3,
            7,
            63,
            64,
            65,
            128,
            255,
            256,
            257,
            511,
            512,
            513,
            super::ENCODE_STACK_WORDS - 1,
            super::ENCODE_STACK_WORDS,
            super::ENCODE_STACK_WORDS + 1,
            2048,
            4096,
        ];

        for (model_name, corpus) in [
            ("prose", prose),
            ("skewed_single", single_byte_corpus),
            ("empty", empty_corpus),
            ("uniform_binary", binary_corpus),
        ] {
            let opt = LangCodec::train(corpus.iter().copied());
            let opt_clone = opt.clone();
            let ref_c = RefLangCodec::train(corpus);
            let pattern = b"Agent memory: compaction ok 0123456789 \x00\x01\x7f\x80\xfe\xff! ";

            for &len in &lengths {
                let mut cases: Vec<Vec<u8>> = vec![
                    (0..len).map(|i| pattern[i % pattern.len()]).collect(),
                    vec![0x00; len],
                    vec![0xFF; len],
                ];
                if len > 0 {
                    cases.push(vec![b'A'; len]);
                    let mut lfsr = 0x9E37_79B9_7F4A_7C15u64 ^ len as u64;
                    let rand_buf: Vec<u8> = (0..len)
                        .map(|_| {
                            lfsr ^= lfsr << 13;
                            lfsr ^= lfsr >> 7;
                            lfsr ^= lfsr << 17;
                            (lfsr >> 32) as u8
                        })
                        .collect();
                    cases.push(rand_buf);
                }
                for case in &cases {
                    let enc_opt = opt.encode(case);
                    let enc_clone = opt_clone.encode(case);
                    let enc_ref = ref_c.encode(case);
                    assert_eq!(enc_opt, enc_ref, "encode mismatch model={model_name} len={len}");
                    assert_eq!(enc_opt, enc_clone, "clone encode mismatch model={model_name} len={len}");
                    assert_eq!(opt.decode(&enc_opt).as_deref(), Some(case.as_slice()));
                    assert_eq!(opt_clone.decode(&enc_opt).as_deref(), Some(case.as_slice()));
                    assert_eq!(ref_c.decode(&enc_opt).as_deref(), Some(case.as_slice()));
                }
            }
        }
    }

    #[test]
    fn differential_corrupted_and_truncated_streams() {
        let corpus: &[&[u8]] = &[
            b"Agent memory: user confirmed light-cone commit reduced put p999 by 62x on btrfs.",
            b"Agent memory: compaction verified via LtHash and CRC32C checksums on NVMe.",
        ];
        let opt = LangCodec::train(corpus.iter().copied());
        let ref_c = RefLangCodec::train(corpus);

        // Short buffers (< 8 bytes) and empty orig_len.
        for len in 0..12usize {
            let buf = vec![0u8; len];
            assert_eq!(opt.decode(&buf), ref_c.decode(&buf));
        }

        // Valid stream: check every truncation prefix, trailing bytes, and header state mutations.
        let payload =
            b"Agent memory: compaction verified via LtHash and CRC32C checksums on NVMe. ";
        let valid = opt.encode(payload);
        for cut in 0..=valid.len() {
            assert_eq!(
                opt.decode(&valid[..cut]),
                ref_c.decode(&valid[..cut]),
                "truncation mismatch at cut={cut}"
            );
        }

        let mut with_tail = valid.clone();
        with_tail.extend_from_slice(&[0xAB, 0xCD, 0xEF]);
        assert_eq!(opt.decode(&with_tail), ref_c.decode(&with_tail));

        for bad_state in [0u32, 1, 15, 16, super::RANS_L - 1, super::RANS_L, u32::MAX] {
            let mut mutated = valid.clone();
            mutated[4..8].copy_from_slice(&bad_state.to_le_bytes());
            assert_eq!(
                opt.decode(&mutated),
                ref_c.decode(&mutated),
                "bad_state mismatch for {bad_state:#x}"
            );
        }

        // Low-state header with trailing zero words to force multiple `while` iterations.
        let mut low_zero = Vec::new();
        low_zero.extend_from_slice(&64u32.to_le_bytes());
        low_zero.extend_from_slice(&0u32.to_le_bytes());
        low_zero.extend_from_slice(&[0u8; 40]);
        assert_eq!(opt.decode(&low_zero), ref_c.decode(&low_zero));

        // Flip every byte position in valid stream and compare against reference.
        for pos in 0..valid.len() {
            // Skip mutating orig_len bytes upward into multi-gigabyte allocations.
            if pos >= 4 {
                let mut flipped = valid.clone();
                flipped[pos] ^= 0x5A;
                assert_eq!(
                    opt.decode(&flipped),
                    ref_c.decode(&flipped),
                    "bitflip mismatch at pos={pos}"
                );
            }
        }
    }

    #[test]
    fn adaptive_codec_preserves_selection_policy() {
        let train = [
            b"Agent memory: user is building a Rust storage engine with WAL durability.".as_slice(),
            b"Agent memory: user prefers concise replies and real benchmark tables.".as_slice(),
        ];
        let lang = LangCodec::train(train.iter().copied());
        let adaptive = AdaptiveBlockCodec::new(lang.clone());
        let ref_c = RefLangCodec::train(&train);

        for case in [
            b"".as_slice(),
            b"hi".as_slice(),
            b"Agent memory: user is building a Rust storage engine with WAL durability and SIMD.".as_slice(),
            &[b'Z'; 256],
        ] {
            let (enc, kind) = adaptive.encode(case);
            assert_eq!(adaptive.decode(&enc).as_deref(), Some(case));
            if kind == super::BlockCodecKind::LangRans {
                assert_eq!(&enc[1..], ref_c.encode(case).as_slice());
            }
        }
    }

    #[test]
    fn malformed_streams_return_none_without_panicking_or_huge_allocation() {
        let codec = LangCodec::train([b"the agent deployed the service to production".as_slice()]);
        // Fuzzer reproducer for the lz_decode bounds panic (selector byte stripped).
        let lz_payload = vec![0u8; 200];
        assert_eq!(lz_decode(&lz_payload), None);
        // Untrusted orig_len must not preallocate a huge vector.
        assert_eq!(lz_decode(&[0xff; 4]), None);

        // Fuzzer reproducer for LangCodec::decode low-state allocation.
        let mut rans_low = vec![0u8; 109];
        rans_low[1] = 0x01;
        rans_low[2] = 0xfe;
        rans_low[3..10].fill(0xff);
        rans_low[90] = 0x04;
        rans_low[100] = 0xf8;
        rans_low[101..108].fill(0xff);
        assert_eq!(codec.decode(&rans_low), None);

        // Fuzzer reproducer for LangCodec::decode main-path allocation.
        let mut rans_high = vec![0u8; 189];
        rans_high[..61].fill(0xff);
        rans_high[65] = 0x2e;
        rans_high[123] = 0x10;
        rans_high[154] = 0x01;
        assert_eq!(codec.decode(&rans_high), None);
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig {
            cases: 512,
            .. proptest::prelude::ProptestConfig::default()
        })]

        #[test]
        fn proptest_differential_lang_rans(
            data in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..=1500),
        ) {
            static MODELS: std::sync::OnceLock<(LangCodec, RefLangCodec)> =
                std::sync::OnceLock::new();
            let (opt, ref_c) = MODELS.get_or_init(|| {
                let corpus: &[&[u8]] = &[
                    b"Agent memory: user is building a Rust storage engine with WAL durability and SIMD kernels.",
                    b"Agent memory: user prefers concise replies, zero stubs, and real benchmark tables.",
                    b"Agent memory: compaction verified via LtHash and CRC32C checksums on NVMe.",
                ];
                (
                    LangCodec::train(corpus.iter().copied()),
                    RefLangCodec::train(corpus),
                )
            });

            let enc_opt = opt.encode(&data);
            let enc_ref = ref_c.encode(&data);
            let dec_opt = opt.decode(&enc_opt);
            let dec_ref = ref_c.decode(&enc_opt);
            proptest::prop_assert_eq!(&enc_opt, &enc_ref);
            proptest::prop_assert_eq!(dec_opt.as_deref(), Some(data.as_slice()));
            proptest::prop_assert_eq!(dec_ref.as_deref(), Some(data.as_slice()));
        }
    }
}
