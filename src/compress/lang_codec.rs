//! Part A (A5) — Language-Aware Value Coding (Order-1 Context rANS Entropy Coder),
//! Fast LZ77 Baseline, Per-Block Codec Selector, and Per-Value Model Surprise
//! Novelty Signal wired into A3 `DecayTopK`.

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
const RANS_L: u32 = 1 << 16;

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
    freq: Box<[[u16; 256]; 256]>,
    cdf: Box<[[u16; 256]; 256]>,
    /// Precomputed `slot -> sym` table (`256 × 4096 = 1 MiB`) for `O(1)` rANS decode.
    slot_to_sym: Box<[[u8; PROB_SCALE as usize]; 256]>,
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

        let mut freq = Box::new([[0u16; 256]; 256]);
        let mut cdf = Box::new([[0u16; 256]; 256]);
        let mut slot_to_sym = Box::new([[0u8; PROB_SCALE as usize]; 256]);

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
                freq[ctx][s] = scaled[s] as u16;
                cdf[ctx][s] = acc as u16;
                for slot in acc..(acc + scaled[s]) {
                    slot_to_sym[ctx][slot as usize] = s as u8;
                }
                acc += scaled[s];
            }
            debug_assert_eq!(acc, PROB_SCALE);
        }

        // Compute average training cross-entropy (bits/char) as the surprise baseline.
        let mut total_bits = 0.0f64;
        if total_bytes > 0 {
            let mut weighted_n = 0.0f64;
            for ctx in 0..256usize {
                for s in 0..256usize {
                    let c = counts[ctx][s].saturating_sub(1) as f64 / 16.0;
                    if c > 0.0 {
                        let p = freq[ctx][s] as f64 / PROB_SCALE as f64;
                        total_bits += c * (-p.log2());
                        weighted_n += c;
                    }
                }
            }
            let baseline = if weighted_n > 0.0 {
                total_bits / weighted_n
            } else {
                4.0
            };
            Self {
                freq,
                cdf,
                slot_to_sym,
                train_baseline_bpc: baseline,
            }
        } else {
            Self {
                freq,
                cdf,
                slot_to_sym,
                train_baseline_bpc: 8.0,
            }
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
            let f = self.freq[ctx][b as usize] as f64;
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
        let mut words: Vec<u16> = Vec::with_capacity(n / 2 + 8);
        let mut state: u32 = RANS_L;

        // Encode in reverse order so forward decoding reads in natural order.
        for i in (0..n).rev() {
            let ctx = if i == 0 { 0 } else { data[i - 1] as usize };
            let sym = data[i] as usize;
            let f = self.freq[ctx][sym] as u32;
            let start = self.cdf[ctx][sym] as u32;

            // Renormalize: max state before encoding sym is `((RANS_L >> PROB_BITS) << 16) * f`.
            let x_max = f << (16 + 16 - PROB_BITS); // f << 20
            while state >= x_max {
                words.push((state & 0xFFFF) as u16);
                state >>= 16;
            }
            state = ((state / f) << PROB_BITS) + (state % f) + start;
        }

        // Format: [orig_len: u32][final_state: u32][words reversed as u16 LE...]
        let mut out = Vec::with_capacity(8 + words.len() * 2);
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out.extend_from_slice(&state.to_le_bytes());
        for &w in words.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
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
        let mut cursor = 8usize;

        let mut out = Vec::with_capacity(orig_len);
        let mut ctx = 0usize;

        for _ in 0..orig_len {
            let slot = (state & (PROB_SCALE - 1)) as usize;
            let sym = self.slot_to_sym[ctx][slot] as usize;
            let f = self.freq[ctx][sym] as u32;
            let start = self.cdf[ctx][sym] as u32;

            state = f * (state >> PROB_BITS) + (slot as u32) - start;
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
    let mut out = Vec::with_capacity(orig_len);
    let mut c = 4usize;
    while c < encoded.len() {
        match encoded[c] {
            0x00 => {
                let len = u16::from_le_bytes([encoded[c + 1], encoded[c + 2]]) as usize;
                c += 3;
                out.extend_from_slice(&encoded[c..c + len]);
                c += len;
            }
            0x01 => {
                let dist = u16::from_le_bytes([encoded[c + 1], encoded[c + 2]]) as usize;
                let len = encoded[c + 3] as usize;
                c += 4;
                let start = out.len().checked_sub(dist)?;
                for i in 0..len {
                    let b = out[start + i];
                    out.push(b);
                }
            }
            _ => return None,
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
}
