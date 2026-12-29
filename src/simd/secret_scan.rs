//! Vector scan behind the pre-WAL secret scrubber (`src/security/secret_scrub.rs`).
//!
//! [`scan`] walks a text once, 64 bytes at a time on AVX2, and reports the few places where a
//! built-in secret rule could match. The caller checks those places with the real rules. A place
//! reported for nothing costs time, a place left out is a missed secret, so everything here may
//! only ever err towards reporting.
//!
//! What gets reported follows from the rules:
//!
//! - **Marks**, see [`Visitor::mark`]. Every provider prefix except three contains `_` or `-`
//!   within its first seven bytes, `KEY=value` has a `=`, `scheme://user:pass@host` has a `@` and
//!   a PEM header starts with dashes. Those four bytes are far too common in code and URLs to
//!   check one by one, so the bytes one and three places before them are looked up at the same
//!   time (`BEFORE_1`, `BEFORE_3`). `AKIA`, `ASIA` and `AIza` have no such byte and are found by an
//!   `A` three places before an `A` or `a`.
//! - **Runs**, see [`Visitor::run`]. A random-looking token is 24 or more bytes of
//!   `[A-Za-z0-9_+/=.-]` between delimiters. Runs that long are reported unless their mix of
//!   letters and digits already rules them out.
//!
//! [`KnownFilter`] does the same for secrets the caller registered. It looks up four bytes of the
//! text at every eighth place in a small hash table (a Bloom filter with both bits in one word),
//! which has the bytes of every needle for each way it can lie across those places. Only where
//! that hits, and at masks like `...`, the needle itself is compared.

use crate::{
    filter::binary_fuse::{BinaryFuse8, wipe},
    hardware::{ComputeGeometry, HardwareProfile, SimdTier},
};

/// Shortest token the high-entropy rule looks at (`RANDOM_MIN_LEN` in `secret_scrub`).
pub(crate) const MIN_RUN: usize = 24;

/// Receives the places that need a closer look. Returning `true` ends the scan, though the rest
/// of the current 64-byte block is still reported, so that the earliest match can be found.
pub(crate) trait Visitor {
    /// `at` holds one of:
    /// - `_` or `-`: perhaps the first one in a provider prefix, or the last dash before `BEGIN`
    /// - `=`: perhaps the one after an environment variable
    /// - `@`: perhaps the end of a URL's credentials
    /// - `A` or `a`: perhaps the end of `AKIA`, `ASIA` or `AIza`
    ///
    /// Any other byte is noise.
    fn mark(&mut self, at: usize) -> bool;

    /// Perhaps the start of a random token: at least [`MIN_RUN`] bytes from here on are none of
    /// those that rule one out, and there is a delimiter or nothing before them.
    fn run(&mut self, start: usize) -> bool;

    /// The bytes that separate tokens. All of them have to be breaks in [`CLASS`], or runs would
    /// be taken for longer than they are.
    const DELIMITER: &'static [bool; 256];

    /// Whether the visitor only wants to know if there is any secret. Such a visitor can look at
    /// marks before runs and stop as soon as it confirms one.
    const ANY: bool = false;
}

/// Nibble tables for `lo[b & 15] & hi[b >> 4]`. Each bit stands for one set of bytes. A set comes
/// out exactly if it is a rectangle of low times high nibbles, otherwise some bytes are added.
#[derive(Clone, Copy)]
struct Nibbles {
    lo: [u8; 16],
    hi: [u8; 16],
}

impl Nibbles {
    const EMPTY: Self = Self {
        lo: [0; 16],
        hi: [0; 16],
    };

    const fn with(mut self, bit: u8, bytes: &[u8]) -> Self {
        let mut i = 0;
        while i < bytes.len() {
            self.lo[(bytes[i] & 15) as usize] |= bit;
            self.hi[(bytes[i] >> 4) as usize] |= bit;
            i += 1;
        }
        self
    }

    /// Adds every byte whose high nibble is in `highs`.
    const fn with_highs(mut self, bit: u8, highs: &[u8]) -> Self {
        let mut i = 0;
        while i < 16 {
            self.lo[i] |= bit;
            i += 1;
        }
        i = 0;
        while i < highs.len() {
            self.hi[highs[i] as usize] |= bit;
            i += 1;
        }
        self
    }

    const fn get(&self, b: u8) -> u8 {
        self.lo[(b & 15) as usize] & self.hi[(b >> 4) as usize]
    }

    const fn table(&self) -> [u8; 256] {
        let mut out = [0; 256];
        let mut b = 0;
        while b < 256 {
            out[b] = self.get(b as u8);
            b += 1;
        }
        out
    }
}

const NON_ASCII: [u8; 8] = [8, 9, 10, 11, 12, 13, 14, 15];

/// Bits of [`CLASS`] for bytes that cannot be part of a random token.
const BREAK: u8 = 0x1F;
/// Bits of [`CLASS`] for the bytes that [`Visitor::mark`] is about, without `A` and `a`.
const TRIGGER: u8 = 0xE0;

/// The breaks are exact, except that DEL is not among them.
const CLASS: Nibbles = Nibbles::EMPTY
    .with(0x01, b" !\"#$%&'()*,")
    .with(0x02, b":;<>?")
    .with_highs(0x04, &[0, 1])
    .with_highs(0x04, &NON_ASCII)
    .with(0x08, b"[\\]^{|}~")
    .with(0x10, b"@`")
    .with(0x20, b"-=")
    .with(0x40, b"_")
    // In the top bit, where `movemask` finds it.
    .with(0x80, b"@");

const KEY: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";

// One bit per row, which a mark has to match in all three tables:
//
//   3 before   1 before   mark
//   boundary   k e f      _ -    sk_ sk- rk_ pk_ re_ hf_ (twice: below 0x40, and brackets and `)
//   g          p o s u    _      ghp_ gho_ ghs_ ghu_
//   key        key        =      KEY= (the shortest one that counts is DSN)
//   key space  space      =      KEY =
//   h n        b p m      _      git(hub_) hyp_ npm_
//   s k        p c n      _      sbp_ wh(sec_) kbn_
//   o p y -    b p a t i - -     x(oxb-) x(oxp-) x(oxa-) gl(pat-) p(ypi-) --(---)
const BEFORE_3: Nibbles = Nibbles::EMPTY
    .with_highs(0x01, &[0, 1, 2, 3])
    .with(0x02, b"[]{}`")
    .with(0x04, b"g")
    .with(0x08, KEY)
    .with_highs(0x10, &[0, 2, 3, 4, 5])
    .with_highs(0x10, &NON_ASCII)
    .with(0x20, b"hn")
    .with(0x40, b"sk")
    .with(0x80, b"opy-");
const BEFORE_1: Nibbles = Nibbles::EMPTY
    .with(0x01, b"kef")
    .with(0x02, b"kef")
    .with(0x04, b"posu")
    .with(0x08, KEY)
    .with_highs(0x10, &[0, 2])
    .with_highs(0x10, &NON_ASCII)
    .with(0x20, b"bpm")
    .with(0x40, b"pcn")
    .with(0x80, b"bpati-");
const MARK: Nibbles = Nibbles::EMPTY
    .with(0x01, b"_-")
    .with(0x02, b"_-")
    .with(0x04, b"_")
    .with(0x08, b"=")
    .with(0x10, b"=")
    .with(0x20, b"_")
    .with(0x40, b"_")
    .with(0x80, b"-");

const CLASS_OF: [u8; 256] = CLASS.table();
const BEFORE_3_OF: [u8; 256] = BEFORE_3.table();
const BEFORE_1_OF: [u8; 256] = BEFORE_1.table();
const MARK_OF: [u8; 256] = MARK.table();

/// Reports every place in `bytes` where a built-in rule could match. Returns whether the visitor
/// ended the scan.
#[inline]
pub(crate) fn scan<V: Visitor>(bytes: &[u8], visitor: &mut V) -> bool {
    const {
        let mut b = 0;
        while b < 256 {
            assert!(!V::DELIMITER[b] || CLASS_OF[b] & BREAK != 0);
            b += 1;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if avx2::available() {
        // SAFETY: every feature `avx2::scan` is compiled for was just detected.
        return unsafe { avx2::scan(bytes, visitor) };
    }
    scan_portable(bytes, visitor)
}

/// [`scan`] without vector instructions.
pub(crate) fn scan_portable<V: Visitor>(bytes: &[u8], visitor: &mut V) -> bool {
    let mut run = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let class = CLASS_OF[usize::from(b)];
        if class & BREAK != 0 {
            run = 0;
        } else {
            run += 1;
            if run == MIN_RUN {
                let start = i + 1 - MIN_RUN;
                let whole = start == 0 || V::DELIMITER[usize::from(bytes[start - 1])];
                if whole && visitor.run(start) {
                    return true;
                }
            }
        }
        // Bytes before the start count as NUL, like the zeros shifted in by the vector code.
        let before = |n: usize| usize::from(i.checked_sub(n).map_or(0, |j| bytes[j]));
        let marked = if class & TRIGGER != 0 {
            b == b'@'
                || MARK_OF[usize::from(b)] & BEFORE_1_OF[before(1)] & BEFORE_3_OF[before(3)] != 0
        } else {
            matches!(b, b'A' | b'a') && before(3) == usize::from(b'A')
        };
        if marked && visitor.mark(i) {
            return true;
        }
    }
    false
}

/// Finds the places in a text where one of many registered needles may be, in one pass that takes
/// about as long for one needle as for hundreds.
///
/// It does not look at every byte. The text is sampled: four bytes from every `stride`-th byte
/// on. A needle of `stride + 3` bytes or more always has one of these samples fully inside it, so
/// for each of the `stride` ways it can lie across them, one sample of it is remembered.
///
/// Masked needles (`abcd...wxyz`) are too short for that, and share what little they have with a
/// lot of ordinary text. They are found by their masks: `••••` is long enough to have a sample in
/// it, `...` and `***` always have two bytes that start at an even place.
///
/// Texts have to be UTF-8.
pub(crate) struct KnownFilter {
    samples: Grams,
    /// 8, 4 or 2.
    stride: usize,
    masked: Grams,
    /// Whether one of the masked ones is nothing but `.` and `*`. If not, the inside of a longer
    /// row of them does not need a look.
    rows: bool,
}

/// A needle to look for.
#[derive(Clone, Copy)]
pub(crate) enum Form<'a> {
    /// At least [`MIN_FORM`] bytes.
    Plain(&'a [u8]),
    /// `abcd...wxyz`, with the place of the mask. There is at least one byte before and after it,
    /// and it is `...`, `***`, `****` or `••••`.
    Masked(&'a [u8], usize),
}

pub(crate) const MIN_FORM: usize = 6;

/// Bytes of a masked needle that are looked up: the one before the mask and four more.
const MASKED: usize = 5;

const BULLET: &[u8; 3] = "•".as_bytes().first_chunk().unwrap();
/// In place of a needle, for samples of `••••`.
const BULLETS: u32 = u32::MAX;

/// Some bytes of a needle.
struct Gram {
    bytes: u64,
    offset: u32,
    needle: u32,
}

/// The grams of many needles, by hash.
struct Grams {
    /// For each gram two bits of one word. The top bits of its hash say which word, the next five
    /// how far down from the top the first bit is, and five more the same for the second.
    ///
    /// There are one or two words for each gram, as long as the table stays within its share of
    /// the L2 cache. Fewer words are slower even where that keeps them in the L1d: with 5000
    /// secrets, a cap of 32 KiB took 1.3 times as long on cores with 48 KiB, and 1.2 times as long
    /// on those with 32 KiB. False hits cost more than the way to the L2.
    words: Vec<u32>,
    word_bits: u32,
    /// A second look at what `words` let through, if there are more grams than words.
    fuse: Option<BinaryFuse8>,
    /// Sorted by hash, so that equal ones are next to each other.
    grams: Vec<Gram>,
    /// Where in `grams` the hashes begin whose top bits are the index.
    first: Vec<u32>,
}

const HASH: u32 = 0x9E37_79B1;

fn hash(gram: u64) -> u32 {
    // The high half is zero for samples, whose hash has to be one 32-bit multiplication.
    (gram as u32 ^ (gram >> 32) as u32).wrapping_mul(HASH)
}

impl Grams {
    /// `words` get up to `most` bytes, a power of two, and all that a scan reads up to `room`.
    fn new(mut grams: Vec<Gram>, most: usize, room: usize) -> Self {
        grams.sort_unstable_by_key(|g| (hash(g.bytes), g.bytes));
        let equal = grams.windows(2).filter(|w| w[0].bytes == w[1].bytes);
        let different = grams.len() - equal.count();
        let wanted = (different + 1).next_power_of_two().trailing_zeros().max(6);
        // `bits` takes ten more bits of the hash.
        let word_bits = wanted.min((most / size_of::<u32>()).ilog2()).min(22);
        let room = room.saturating_sub(size_of::<u32>() << word_bits);
        let fuse = (word_bits < wanted)
            .then(|| {
                let mut keys: Vec<_> = grams.iter().map(|g| g.bytes).collect();
                let fuse = BinaryFuse8::build(&keys);
                wipe(&mut keys);
                fuse
            })
            .filter(|fuse| fuse.size_bytes() <= room);
        let mut out = Self {
            words: vec![0; 1 << word_bits],
            word_bits,
            fuse,
            first: Vec::with_capacity((1 << word_bits) + 1),
            grams,
        };
        for (i, g) in out.grams.iter().enumerate() {
            let hash = hash(g.bytes);
            let word = (hash >> (32 - word_bits)) as usize;
            let [a, b] = out.bits(hash);
            out.words[word] |= 1 << 31 >> a | 1 << 31 >> b;
            while out.first.len() <= word {
                out.first.push(i as u32);
            }
        }
        out.first
            .resize((1 << word_bits) + 1, out.grams.len() as u32);
        out
    }

    /// How much a scan reads of this for text without any of the needles.
    fn hot_bytes(&self) -> usize {
        size_of_val(&self.words[..]) + self.fuse.as_ref().map_or(0, BinaryFuse8::size_bytes)
    }

    #[inline]
    fn bits(&self, hash: u32) -> [u32; 2] {
        [27, 22].map(|shift| hash >> (shift - self.word_bits) & 31)
    }

    /// Calls `found` with every needle that has `gram`, and where it starts if `gram` is at `at`.
    #[inline]
    fn look_up(&self, gram: u64, at: usize, found: &mut impl FnMut(usize, usize) -> bool) -> bool {
        let hash = hash(gram);
        let word = self.words[(hash >> (32 - self.word_bits)) as usize];
        let [a, b] = self.bits(hash);
        (word << a & word << b) >> 31 != 0 && self.compare(gram, at, found)
    }

    #[inline]
    fn compare(&self, gram: u64, at: usize, found: &mut impl FnMut(usize, usize) -> bool) -> bool {
        if let Some(ref fuse) = self.fuse
            && !fuse.contains(gram)
        {
            return false;
        }
        let list = (hash(gram) >> (32 - self.word_bits)) as usize;
        let list = self.first[list] as usize..self.first[list + 1] as usize;
        self.grams[list].iter().any(|g| {
            g.bytes == gram
                && at
                    .checked_sub(g.offset as usize)
                    .is_some_and(|start| found(g.needle as usize, start))
        })
    }
}

impl Drop for Grams {
    fn drop(&mut self) {
        // They are parts of secrets.
        self.grams.iter_mut().for_each(|g| g.bytes = 0);
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// How rare a byte is in prose, code, URLs and JSON, roughly in quarters of a bit.
const fn rarity(b: u8) -> u32 {
    match b {
        b' ' | b'e' => 12,
        b't' | b'a' | b'o' | b'i' | b'n' | b's' | b'r' => 17,
        b'l' | b'c' | b'd' | b'u' | b'm' | b'p' | b'h' => 21,
        b'_' | b'.' | b'"' | b'\n' => 22,
        b'g' | b'b' | b'f' | b'y' | b'w' | b'v' => 25,
        b'0'..=b'2' | b',' | b'/' | b':' | b'-' => 25,
        b'k' | b'3'..=b'9' | b'=' | b'(' | b')' => 28,
        b'J' | b'K' | b'Q' | b'V'..=b'Z' => 36,
        b'x' | b'j' | b'q' | b'z' => 33,
        b'A'..=b'Z' => 31,
        _ => 32,
    }
}

/// For each first letter, a bit for every second one that often follows it in English. Random
/// letters rarely have such pairs, words have little else.
const COMMON_PAIRS: [u32; 26] = {
    let pairs = b"thheineranreonatennditesorteofedisitalarsttontngsehaasouioleve\
        comedehiriroicneearacelichllbemasiomurliusutlaelecposstrcoreseonanpromestporunpeca";
    let mut out = [0; 26];
    let mut i = 0;
    while i < pairs.len() {
        out[(pairs[i] - b'a') as usize] |= 1 << (pairs[i + 1] - b'a');
        i += 2;
    }
    out
};

/// Higher for bytes that ordinary text is less likely to have in this order.
fn oddness(bytes: &[u8]) -> u32 {
    let rare: u32 = bytes.iter().map(|&b| rarity(b)).sum();
    let common = bytes.windows(2).filter(|pair| {
        pair.iter().all(u8::is_ascii_lowercase)
            && COMMON_PAIRS[usize::from(pair[0] - b'a')] >> (pair[1] - b'a') & 1 != 0
    });
    100 + rare - 12 * common.count() as u32
}

#[inline]
fn four(bytes: &[u8], at: usize) -> Option<u64> {
    let four = bytes.get(at..)?.first_chunk()?;
    Some(u64::from(u32::from_le_bytes(*four)))
}

#[inline]
fn five(bytes: &[u8], at: usize) -> Option<u64> {
    let [a, b, c, d, e] = *bytes.get(at..)?.first_chunk::<MASKED>()?;
    Some(u64::from_le_bytes([a, b, c, d, e, 0, 0, 0]))
}

impl KnownFilter {
    pub(crate) fn new<'a>(needles: impl Iterator<Item = Form<'a>> + Clone) -> Self {
        Self::for_caches(needles, &HardwareProfile::get().geometry)
    }

    /// Together the tables stay within [`ComputeGeometry::l2_hot_bytes`].
    fn for_caches<'a>(
        needles: impl Iterator<Item = Form<'a>> + Clone,
        geometry: &ComputeGeometry,
    ) -> Self {
        let shortest = needles.clone().filter_map(|n| match n {
            Form::Plain(needle) => Some(needle.len()),
            Form::Masked(..) => None,
        });
        let stride = match shortest.min().unwrap_or(usize::MAX) {
            0..7 => 2,
            7..11 => 4,
            _ => 8,
        };
        // Large enough from the start, or growing would leave copies of parts of secrets behind.
        let count = needles.clone().count();
        let mut samples = Vec::with_capacity(count * stride + 3);
        let mut masked = Vec::with_capacity(count);
        for (i, needle) in needles.enumerate() {
            match needle {
                Form::Plain(needle) => samples.extend((0..stride).filter_map(|first| {
                    // Each of these is a sample if any of them is. Take the one that ordinary
                    // text is least likely to have.
                    let (_, offset, bytes) = (first..needle.len())
                        .step_by(stride)
                        .filter_map(|at| {
                            let bytes = four(needle, at)?;
                            let score = oddness(&needle[at..at + 4]);
                            Some((score, at, bytes))
                        })
                        .max_by_key(|(score, ..): &(u32, _, _)| *score)?;
                    Some(Gram {
                        bytes,
                        offset: offset as u32,
                        needle: i as u32,
                    })
                })),
                Form::Masked(needle, mask) => {
                    masked.extend(five(needle, mask - 1).map(|bytes| Gram {
                        bytes,
                        offset: mask as u32 - 1,
                        needle: i as u32,
                    }))
                }
            }
        }
        // The sample can start at any byte of a `•`.
        let bullets = [*BULLET, *BULLET].concat();
        samples.extend((0..3).filter_map(|offset| {
            Some(Gram {
                bytes: four(&bullets, offset)?,
                offset: offset as u32,
                needle: BULLETS,
            })
        }));
        let in_row = |g: &Gram| {
            g.bytes.to_le_bytes()[..MASKED]
                .iter()
                .all(|b| b"*.".contains(b))
        };
        let rows = masked.iter().any(in_row);
        // Every needle has several samples and at most one mask, and masks are looked up less.
        let (most, room) = (geometry.l2_tile_bytes, geometry.l2_hot_bytes);
        let masked = Grams::new(masked, most / 4, room - most);
        let samples = Grams::new(samples, most, room - masked.hot_bytes());
        Self { samples, stride, masked, rows }
    }

    /// How much of the filter a scan reads for text without any of the needles.
    #[cfg(test)]
    fn hot_bytes(&self) -> usize {
        self.samples.hot_bytes() + self.masked.hot_bytes()
    }

    /// Calls `found` with a needle and where it would have to start, for every place that has the
    /// looked up bytes of it. Ends and returns `true` when `found` does.
    #[inline]
    pub(crate) fn scan(&self, bytes: &[u8], mut found: impl FnMut(usize, usize) -> bool) -> bool {
        #[cfg(target_arch = "x86_64")]
        if avx2::available() {
            // SAFETY: every feature `avx2::scan_known` is compiled for was just detected.
            return unsafe { avx2::scan_known(self, bytes, found) };
        }
        self.scan_portable(bytes, &mut found)
    }

    /// [`KnownFilter::scan`] without vector instructions.
    pub(crate) fn scan_portable(
        &self,
        bytes: &[u8],
        found: &mut impl FnMut(usize, usize) -> bool,
    ) -> bool {
        self.sample_from(0, bytes, found) || self.masks_from(0, bytes, found)
    }

    /// Looks up the samples from `at` on, which has to be the place of one.
    #[inline]
    fn sample_from(
        &self,
        at: usize,
        bytes: &[u8],
        found: &mut impl FnMut(usize, usize) -> bool,
    ) -> bool {
        (at..bytes.len().saturating_sub(3))
            .step_by(self.stride)
            .any(|at| self.sample_at(at, bytes, found))
    }

    #[inline]
    fn sample_at(
        &self,
        at: usize,
        bytes: &[u8],
        found: &mut impl FnMut(usize, usize) -> bool,
    ) -> bool {
        let Some(gram) = four(bytes, at) else {
            return false;
        };
        self.samples.look_up(gram, at, &mut |needle, start| {
            if needle == BULLETS as usize {
                // The mask starts here or up to two `•` earlier. This is the first sample in it, so
                // there cannot be more.
                [1, 4, 7]
                    .iter()
                    .any(|before| self.masked_at(start.checked_sub(*before), bytes, found))
            } else {
                found(needle, start)
            }
        })
    }

    /// Looks for masks that have two of their bytes at `at` or later.
    #[inline]
    fn masks_from(
        &self,
        at: usize,
        bytes: &[u8],
        found: &mut impl FnMut(usize, usize) -> bool,
    ) -> bool {
        (at + 1..bytes.len()).any(|i| {
            matches!([bytes[i - 1], bytes[i]], [b'.', b'.'] | [b'*', b'*'])
                && self.mask_at(i - 1, bytes, found)
        })
    }

    /// Looks up the masks that have the `..` or `**` at `at`, if it is one of the first two pairs in
    /// them.
    #[inline]
    fn mask_at(
        &self,
        at: usize,
        bytes: &[u8],
        found: &mut impl FnMut(usize, usize) -> bool,
    ) -> bool {
        self.masked_at(at.checked_sub(1), bytes, found)
            || self.masked_at(at.checked_sub(2), bytes, found)
    }

    /// Looks up the needles whose mask starts one byte after `at`.
    #[inline]
    fn masked_at(
        &self,
        at: Option<usize>,
        bytes: &[u8],
        found: &mut impl FnMut(usize, usize) -> bool,
    ) -> bool {
        at.and_then(|at| Some((at, five(bytes, at)?)))
            .is_some_and(|(at, gram)| self.masked.look_up(gram, at, found))
    }
}

/// What [`scan`] and [`KnownFilter::scan`] run on this CPU.
pub(crate) fn secret_scan_backend() -> SimdTier {
    #[cfg(target_arch = "x86_64")]
    if avx2::available() {
        return SimdTier::Avx2;
    }
    SimdTier::Scalar
}

/// For the report of [`crate::simd::manifest`]: whether [`KnownFilter::scan`] finds what the
/// portable code does.
pub(crate) fn matches_scalar() -> bool {
    let needles = ["kestrel-4417", "q7Rt9w", "zz...yy"];
    let [long, short, masked] = needles.map(str::as_bytes);
    let forms = [Form::Plain(long), Form::Plain(short), Form::Masked(masked, 2)];
    let filter = KnownFilter::new(forms.into_iter());
    let text = "some words, then kestrel-4417 and q7Rt9w, and a mask zz...yy at the end. ".repeat(3);
    let places = |portable: bool| {
        let mut places = Vec::new();
        let mut found = |needle: usize, at: usize| {
            if text.as_bytes()[at..].starts_with(needles[needle].as_bytes()) {
                places.push((needle, at));
            }
            false
        };
        if portable {
            filter.scan_portable(text.as_bytes(), &mut found);
        } else {
            filter.scan(text.as_bytes(), found);
        }
        places.sort_unstable();
        places.dedup();
        places
    };
    let fast = places(false);
    fast.len() == 9 && fast == places(true)
}

/// Moves bit `i` of the lowest 16 to bit `4 * i`, like `pdep` with `0x1111_1111_1111_1111`.
#[cfg(any(target_arch = "x86_64", test))]
#[inline]
const fn spread_fours(m: u64) -> u64 {
    let m = (m | m << 24) & 0x0000_00FF_0000_00FF;
    let m = (m | m << 12) & 0x000F_000F_000F_000F;
    let m = (m | m << 6) & 0x0303_0303_0303_0303;
    (m | m << 3) & 0x1111_1111_1111_1111
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::hardware::has_fast_bmi2;
    use std::{
        arch::x86_64::*,
        sync::atomic::{AtomicU8, Ordering},
    };

    /// Whether the CPU has everything the functions here are compiled for.
    #[inline]
    pub(super) fn available() -> bool {
        // One load instead of five for the features.
        static STATE: AtomicU8 = AtomicU8::new(0);
        match STATE.load(Ordering::Relaxed) {
            0 => {
                let all = is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("bmi1")
                    && is_x86_feature_detected!("bmi2")
                    && is_x86_feature_detected!("lzcnt")
                    && is_x86_feature_detected!("popcnt");
                STATE.store(1 + u8::from(all), Ordering::Relaxed);
                all
            }
            state => state == 2,
        }
    }

    /// Loads 32 bytes from `at`.
    ///
    /// # Safety
    /// `at + 32 <= bytes.len()`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load(bytes: &[u8], at: usize) -> __m256i {
        debug_assert!(at + 32 <= bytes.len());
        // SAFETY: the caller keeps the load in bounds, and it needs no alignment.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().add(at).cast()) }
    }

    #[derive(Clone, Copy)]
    struct Tables {
        lo: __m256i,
        hi: __m256i,
    }

    impl Tables {
        #[inline]
        #[target_feature(enable = "avx2")]
        fn new(n: &Nibbles) -> Self {
            // SAFETY: both arrays are 16 bytes long.
            let (lo, hi) = unsafe {
                (
                    _mm_loadu_si128(n.lo.as_ptr().cast()),
                    _mm_loadu_si128(n.hi.as_ptr().cast()),
                )
            };
            Self {
                lo: _mm256_broadcastsi128_si256(lo),
                hi: _mm256_broadcastsi128_si256(hi),
            }
        }

        /// Looks up every byte of `v`.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn get(&self, v: __m256i) -> __m256i {
            self.get_ascii(_mm256_and_si256(v, _mm256_set1_epi8(15)), high(v))
        }

        /// The same, but bytes above 0x7F come out as 0. `high` holds the high nibbles of `v`.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn get_ascii(&self, v: __m256i, high: __m256i) -> __m256i {
            _mm256_and_si256(
                _mm256_shuffle_epi8(self.lo, v),
                _mm256_shuffle_epi8(self.hi, high),
            )
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn high(v: __m256i) -> __m256i {
        _mm256_and_si256(_mm256_srli_epi16::<4>(v), _mm256_set1_epi8(15))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn bits(v: __m256i) -> u32 {
        _mm256_movemask_epi8(v) as u32
    }

    /// The first 32 bytes of a text moved up by `16 - N` places, with zeros before them.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn moved_up<const N: i32>(first: __m256i) -> __m256i {
        _mm256_alignr_epi8::<N>(first, _mm256_permute2x128_si256::<0x08>(first, first))
    }

    /// 64 bytes of text as two halves, with the halves one and three bytes before them.
    struct Block {
        v: [__m256i; 2],
        before_1: [__m256i; 2],
        before_3: [__m256i; 2],
    }

    struct Scanner {
        class: Tables,
        before_3: Tables,
        before_1: Tables,
        mark: Tables,
        a_before_1: __m256i,
    }

    impl Scanner {
        #[inline]
        #[target_feature(enable = "avx2")]
        fn new() -> Self {
            Self {
                class: Tables::new(&CLASS),
                before_3: Tables::new(&BEFORE_3),
                before_1: Tables::new(&BEFORE_1),
                mark: Tables::new(&MARK),
                // An `A` for every byte that ends in 1, which `A` and `a` do. The 1 for all the
                // others is a control character, which would only add a mark.
                #[rustfmt::skip]
                a_before_1: _mm256_setr_epi8(
                    1, 65, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                    1, 65, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                ),
            }
        }

        /// What a block has of breaks, with bits other than [`BREAK`] cleared, and its marks as a
        /// mask for each half.
        ///
        /// Bytes above 0x7F are breaks, but not seen as such here.
        #[inline]
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        fn look(&self, b: &Block) -> ([__m256i; 2], [u32; 2]) {
            let high = [high(b.v[0]), high(b.v[1])];
            let class = [
                self.class.get_ascii(b.v[0], high[0]),
                self.class.get_ascii(b.v[1], high[1]),
            ];
            // `A` three places before `A` or `a`.
            let a = [
                _mm256_cmpeq_epi8(b.before_3[0], _mm256_shuffle_epi8(self.a_before_1, b.v[0])),
                _mm256_cmpeq_epi8(b.before_3[1], _mm256_shuffle_epi8(self.a_before_1, b.v[1])),
            ];
            let any = _mm256_or_si256(
                _mm256_or_si256(class[0], class[1]),
                _mm256_or_si256(a[0], a[1]),
            );
            if _mm256_testz_si256(any, _mm256_set1_epi8(TRIGGER as i8)) != 0 {
                return (class, [0; 2]);
            }
            let breaks = _mm256_set1_epi8(BREAK as i8);
            let half = |i: usize| {
                let hit = _mm256_and_si256(
                    self.mark.get_ascii(b.v[i], high[i]),
                    _mm256_and_si256(
                        self.before_1.get(b.before_1[i]),
                        self.before_3.get(b.before_3[i]),
                    ),
                );
                let none = _mm256_cmpeq_epi8(_mm256_or_si256(hit, a[i]), _mm256_setzero_si256());
                // `@` has the top bit, and needs nothing before it.
                let mut marks = !bits(none) | bits(class[i]);
                // Of a line of dashes only the last few can be followed by `BEGIN`.
                let dashes = bits(hit);
                marks &= !(dashes & (dashes << 1) & (dashes >> 1));
                (_mm256_and_si256(class[i], breaks), marks)
            };
            let (first, second) = (half(0), half(1));
            ([first.0, second.0], [first.1, second.1])
        }
    }

    /// A bit for each of the eight-byte words that has no break.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn plain_words([a, b]: [__m256i; 2]) -> u32 {
        let word = |v| {
            let plain = _mm256_cmpeq_epi64(v, _mm256_setzero_si256());
            _mm256_movemask_pd(_mm256_castsi256_pd(plain)) as u32
        };
        word(a) | word(b) << 4
    }

    /// The same, but the words count from byte `skip` on and halves start `apart` bytes from each
    /// other. The bytes after the end count as breaks.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn plain_words_from([a, b]: [__m256i; 2], apart: usize, skip: usize) -> u32 {
        let breaks = |v| !bits(_mm256_cmpeq_epi8(v, _mm256_setzero_si256()));
        // Overlapping halves agree on what is a break.
        let breaks = u64::from(breaks(a)) | u64::from(breaks(b)) << apart;
        let end = u64::MAX.checked_shl(32 + apart as u32).unwrap_or(0);
        let after = if skip == 0 {
            0
        } else {
            u64::MAX << (64 - skip)
        };
        let breaks = (breaks | end) >> skip | after;
        (0..8).fold(0, |words, i| {
            words | u32::from(breaks >> (8 * i) & 0xFF == 0) << i
        })
    }

    /// Reports the marks and runs of the 64 bytes from `base` on.
    ///
    /// 24 bytes without a break always cover two of the words that start at multiples of 8.
    /// `before` has the bits of the two words before `base`.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn report<V: Visitor>(
        words: u32,
        marks: u64,
        base: usize,
        before: &mut u32,
        bytes: &[u8],
        visitor: &mut V,
    ) -> bool {
        let words = words << 2 | *before;
        *before = words >> 8;
        // The first of two such words, only where the word before has a break. Otherwise the run was
        // already looked at. The two words before `base` were seen with the last block.
        let runs = words & (words >> 1) & !(words << 1) & !1;
        if V::ANY {
            if marks != 0 && report_marks(marks, base, visitor) {
                return true;
            }
            return runs != 0 && report_runs(runs, base, bytes, visitor);
        }
        // Out of line, to keep the registers of the loop for what is there in every block.
        if runs != 0 && report_runs(runs, base, bytes, visitor) {
            // The caller wants all of this block.
            report_marks(marks, base, visitor);
            return true;
        }
        marks != 0 && report_marks(marks, base, visitor)
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn report_marks<V: Visitor>(mut marks: u64, base: usize, visitor: &mut V) -> bool {
        let mut stop = false;
        while marks != 0 {
            let hit = visitor.mark(base + marks.trailing_zeros() as usize);
            if V::ANY {
                if hit {
                    return true;
                }
            } else {
                stop |= hit;
            }
            marks &= marks - 1;
        }
        stop
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn report_runs<V: Visitor>(mut runs: u32, base: usize, bytes: &[u8], visitor: &mut V) -> bool {
        let mut stop = false;
        while runs != 0 {
            let word = base + 8 * runs.trailing_zeros() as usize - 16;
            if V::ANY {
                if may_be_random::<V>(bytes, word)
                    && let Some(start) = random_run(bytes, word, V::DELIMITER)
                    && visitor.run(start)
                {
                    return true;
                }
            } else if may_be_random::<V>(bytes, word)
                && let Some(start) = random_run(bytes, word, V::DELIMITER)
            {
                stop |= visitor.run(start);
            }
            runs &= runs - 1;
        }
        stop
    }

    /// A first look at the run around the eight bytes at `word`. Most end here, because they are
    /// too short, or are what follows the `https:` of a URL.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn may_be_random<V: Visitor>(bytes: &[u8], word: usize) -> bool {
        if word == 0 || word + 24 > bytes.len() {
            return true;
        }
        // SAFETY: `word` is a multiple of 8, so at least 8 here, and `word + 24` is not past the
        // end.
        let v = unsafe { load(bytes, word - 8) };
        let class = Tables::new(&CLASS).get_ascii(v, high(v));
        let breaks = _mm256_and_si256(class, _mm256_set1_epi8(BREAK as i8));
        let plain = bits(_mm256_cmpeq_epi8(breaks, _mm256_setzero_si256()));
        let skip = 8 - (plain as u8).leading_ones();
        // Not all eight bytes before `word` are plain, or it would not be the first of its run.
        let last = bytes[word + skip as usize - 9];
        (plain >> skip).trailing_ones() >= MIN_RUN as u32 && V::DELIMITER[usize::from(last)]
    }

    /// The start of the run around the eight bytes at `word`, unless it cannot be a random token:
    /// it is too short, has no delimiter at each end, or too few neighbouring letters and digits
    /// differ in kind.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn random_run(bytes: &[u8], word: usize, delimiter: &[bool; 256]) -> Option<usize> {
        // The run starts here or up to seven bytes later, or it would have two words before.
        let from = word.saturating_sub(8);
        let mut padded = [0; 64];
        let rest = &bytes[from..];
        let text = if rest.len() < 64 {
            padded[..rest.len()].copy_from_slice(rest);
            &padded[..]
        } else {
            rest
        };
        let class = Tables::new(&CLASS);
        let plain = |v: __m256i| {
            let breaks = _mm256_and_si256(class.get(v), _mm256_set1_epi8(BREAK as i8));
            bits(_mm256_cmpeq_epi8(breaks, _mm256_setzero_si256()))
        };
        // SAFETY: `text` is at least 64 bytes long.
        let first = unsafe { load(text, 0) };
        let first_plain = plain(first);
        let skip = if word == 0 {
            0
        } else {
            8 - (first_plain as u8).leading_ones()
        };
        let start = from + skip as usize;
        // Most runs end here. They are too short, or the rest of a URL after its `https:`.
        if (first_plain >> skip).trailing_ones() < MIN_RUN as u32
            || start > 0 && !delimiter[usize::from(bytes[start - 1])]
        {
            return None;
        }
        // SAFETY: `text` is at least 64 bytes long.
        let second = unsafe { load(text, 32) };
        let plain = u64::from(first_plain) | u64::from(plain(second)) << 32;
        let len = (plain >> skip).trailing_ones();
        if skip + len >= 64 {
            return Some(start);
        }
        match bytes.get(start + len as usize) {
            // The rule drops these from the end of a token.
            Some(b'!' | b'?') => return Some(start),
            Some(&b) if !delimiter[usize::from(b)] => return None,
            _ => {}
        }
        let token = ((1u64 << len) - 1) << skip;
        let between = |lo: u8, hi: u8| {
            let one = |v: __m256i| {
                let above = _mm256_cmpgt_epi8(v, _mm256_set1_epi8(lo as i8 - 1));
                let below = _mm256_cmpgt_epi8(_mm256_set1_epi8(hi as i8 + 1), v);
                _mm256_and_si256(above, below)
            };
            (u64::from(bits(one(first))) | u64::from(bits(one(second))) << 32) & token
        };
        let (lower, upper, digit) = (
            between(b'a', b'z'),
            between(b'A', b'Z'),
            between(b'0', b'9'),
        );
        let switches =
            lower & (digit << 1) | upper & ((lower | digit) << 1) | digit & ((lower | upper) << 1);
        let letters = (lower | upper | digit).count_ones();
        if letters == 0 || switches.count_ones() * 5 < letters {
            return None;
        }
        // A UUID, which the rule lets through.
        const DASHES: u64 = 1 << 8 | 1 << 13 | 1 << 18 | 1 << 23;
        if len == 36 && between(b'-', b'-') == DASHES << skip {
            let hex = digit | between(b'a', b'f') | between(b'A', b'F');
            if hex == token & !(DASHES << skip) {
                return None;
            }
        }
        // It takes 16 different characters to have 4 bits of entropy each.
        let mut seen = [0u64; 2];
        for &b in &text[skip as usize..(skip + len) as usize] {
            seen[usize::from(b >> 6 & 1)] |= 1 << (b & 63);
        }
        (seen[0].count_ones() + seen[1].count_ones() >= 16).then_some(start)
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) fn scan<V: Visitor>(bytes: &[u8], visitor: &mut V) -> bool {
        let len = bytes.len();
        let scanner = Scanner::new();
        let mut before = 0;
        if len < 64 {
            return scan_short(&scanner, bytes, visitor);
        }

        let join = |m: [u32; 2]| u64::from(m[0]) | u64::from(m[1]) << 32;
        // SAFETY: `len >= 64`.
        let (class, marks) = unsafe {
            let v = [load(bytes, 0), load(bytes, 32)];
            scanner.look(&Block {
                v,
                before_1: [moved_up::<15>(v[0]), load(bytes, 31)],
                before_3: [moved_up::<13>(v[0]), load(bytes, 29)],
            })
        };
        if report(
            plain_words(class),
            join(marks),
            0,
            &mut before,
            bytes,
            visitor,
        ) {
            return true;
        }
        let mut i = 64;
        while i + 64 <= len {
            // SAFETY: `64 <= i` and `i + 64 <= len`.
            let (class, marks) = unsafe { scanner.look(&block(bytes, i)) };
            if report(
                plain_words(class),
                join(marks),
                i,
                &mut before,
                bytes,
                visitor,
            ) {
                return true;
            }
            i += 64;
        }
        if i == len {
            return false;
        }
        // The last 64 bytes again, with the bits of those already seen shifted out.
        let start = len - 64;
        let seen = i - start;
        let (class, marks) = if start >= 3 {
            // SAFETY: `3 <= start` and `start + 64 == len`.
            unsafe { scanner.look(&block(bytes, start)) }
        } else {
            // One or two new bytes, all in the second half.
            // SAFETY: `start + 64 == len`, and `start + 29` is not negative.
            unsafe {
                let v = [load(bytes, start), load(bytes, start + 32)];
                scanner.look(&Block {
                    v,
                    before_1: [moved_up::<15>(v[0]), load(bytes, start + 31)],
                    before_3: [moved_up::<13>(v[0]), load(bytes, start + 29)],
                })
            }
        };
        let words = plain_words_from(class, 32, seen);
        report(words, join(marks) >> seen, i, &mut before, bytes, visitor)
    }

    /// [`scan`] for less than 64 bytes.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn scan_short<V: Visitor>(scanner: &Scanner, bytes: &[u8], visitor: &mut V) -> bool {
        let len = bytes.len();
        let mut padded = [0; 32];
        let (text, second) = if len < 32 {
            padded[..len].copy_from_slice(bytes);
            (&padded[..], 0)
        } else {
            (bytes, len - 32)
        };
        // SAFETY: `text` is at least 32 bytes long and `second` 32 less than its length.
        let v = unsafe { [load(text, 0), load(text, second)] };
        // The halves may overlap. Where the second one lacks the bytes before it, zeros can only
        // add marks, and the first half has the right ones.
        let (one, three) = if second >= 3 {
            // SAFETY: ends one or three bytes before the load above.
            unsafe { (load(text, second - 1), load(text, second - 3)) }
        } else {
            (moved_up::<15>(v[1]), moved_up::<13>(v[1]))
        };
        let (class, marks) = scanner.look(&Block {
            v,
            before_1: [moved_up::<15>(v[0]), one],
            before_3: [moved_up::<13>(v[0]), three],
        });
        let words = plain_words_from(class, second, 0);
        // A control character can mark a byte of the padding.
        let marks = (u64::from(marks[0]) | u64::from(marks[1]) << second) & ((1 << len) - 1);
        report(words, marks, 0, &mut 0, bytes, visitor)
    }

    /// # Safety
    /// `3 <= at` and `at + 64 <= bytes.len()`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn block(bytes: &[u8], at: usize) -> Block {
        // SAFETY: all of it lies within `at - 3..at + 64`.
        unsafe {
            Block {
                v: [load(bytes, at), load(bytes, at + 32)],
                before_1: [load(bytes, at - 1), load(bytes, at + 31)],
                before_3: [load(bytes, at - 3), load(bytes, at + 29)],
            }
        }
    }

    /// [`KnownFilter::scan`] with 64 bytes at a time.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) fn scan_known(
        filter: &KnownFilter,
        bytes: &[u8],
        mut found: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        let found = &mut found;
        let hash = _mm256_set1_epi32(HASH as i32);
        let word_bits = filter.samples.word_bits as i32;
        let shift = [32, 27, 22].map(|from| _mm_cvtsi32_si128(from - word_bits));
        let words = &filter.samples.words[..];
        // The top bit of each of the eight samples is `Grams::look_up` for it.
        let look_up = |samples: __m256i| {
            let hash = _mm256_mullo_epi32(samples, hash);
            let word = _mm256_srl_epi32(hash, shift[0]);
            // SAFETY: `word` is less than `1 << word_bits`, which is the length of `words`.
            let word = unsafe { _mm256_i32gather_epi32::<4>(words.as_ptr().cast(), word) };
            let bit = |shift| {
                let down = _mm256_and_si256(_mm256_srl_epi32(hash, shift), _mm256_set1_epi32(31));
                _mm256_sllv_epi32(word, down)
            };
            _mm256_and_si256(bit(shift[1]), bit(shift[2]))
        };
        let signs = |v: __m256i| _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u32;
        // `..` and `**` at even places, and also `.*` and `*.`, because the two only differ in one
        // bit. Every run of three bytes has two that start at an even place.
        let masks = |v: __m256i| {
            let dots = _mm256_or_si256(v, _mm256_set1_epi8((b'.' ^ b'*') as i8));
            _mm256_cmpeq_epi16(dots, _mm256_set1_epi8(b'.' as i8))
        };
        let check_masks = |a: __m256i, b: __m256i, at: [usize; 2], found: &mut _| {
            [(a, at[0]), (b, at[1])].iter().any(|&(pairs, at)| {
                let mut pairs = bits(pairs) & 0x5555_5555;
                if !filter.rows {
                    pairs &= !(pairs << 2 & pairs >> 2);
                }
                while pairs != 0 {
                    if filter.mask_at(at + pairs.trailing_zeros() as usize, bytes, found) {
                        return true;
                    }
                    pairs &= pairs - 1;
                }
                false
            })
        };

        let len = bytes.len();
        let mut i = 0;
        // A stride of 2 looks at two bytes more.
        let block = if filter.stride == 2 { 66 } else { 64 };
        while i + block <= len {
            // SAFETY: `i + 64 <= len`.
            let (a, b) = unsafe { (load(bytes, i), load(bytes, i + 32)) };
            let mut hits = 0;
            if filter.stride == 8 {
                // The even ones of the eight fours of bytes in each half: places 0, 8, 32, 40 and
                // 16, 24, 48, 56.
                let even = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
                    _mm256_castsi256_ps(a),
                    _mm256_castsi256_ps(b),
                ));
                let m = signs(look_up(even));
                if m != 0 {
                    const PLACES: [u32; 8] = [0, 8, 32, 40, 16, 24, 48, 56];
                    for (n, place) in PLACES.iter().enumerate() {
                        hits |= u64::from(m >> n & 1) << place;
                    }
                }
            } else {
                let spread = |m| {
                    if has_fast_bmi2() {
                        _pdep_u64(m, 0x1111_1111_1111_1111)
                    } else {
                        spread_fours(m)
                    }
                };
                let m = u64::from(signs(look_up(a))) | u64::from(signs(look_up(b))) << 8;
                if m != 0 {
                    hits = spread(m);
                }
                if filter.stride == 2 {
                    // SAFETY: `i + 66 <= len`.
                    let (a, b) = unsafe { (load(bytes, i + 2), load(bytes, i + 34)) };
                    let m = u64::from(signs(look_up(a))) | u64::from(signs(look_up(b))) << 8;
                    if m != 0 {
                        hits |= spread(m) << 2;
                    }
                }
            }
            while hits != 0 {
                let at = i + hits.trailing_zeros() as usize;
                if filter.sample_at(at, bytes, found) {
                    return true;
                }
                hits &= hits - 1;
            }
            let (a, b) = (masks(a), masks(b));
            let any = _mm256_or_si256(a, b);
            if _mm256_testz_si256(any, any) == 0 && check_masks(a, b, [i, i + 32], found) {
                return true;
            }
            i += 64;
        }
        if i == len {
            return false;
        }
        if filter.sample_from(i, bytes, found) {
            return true;
        }
        // With a stride of 2 there may be 65 bytes left.
        if len < 32 || len - i > 64 {
            return filter.masks_from(i, bytes, found);
        }
        // The last 64 bytes, or two halves that overlap.
        let at = [len.saturating_sub(64), len - 32];
        // SAFETY: neither is more than `len - 32`.
        let (a, b) = unsafe { (load(bytes, at[0]), load(bytes, at[1])) };
        check_masks(masks(a), masks(b), at, found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            // SplitMix64
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) % n as u64) as usize
        }

        /// Few different characters, so that needles share parts with each other and the text.
        fn text(&mut self, chars: usize) -> String {
            const PIECES: [&str; 10] = ["a", "b", "c", "a", "b", ".", "*", "•", "é", "_"];
            (0..chars)
                .map(|_| PIECES[self.below(PIECES.len())])
                .collect()
        }
    }

    /// Every place of every needle, found by comparing them everywhere.
    fn all_places(text: &str, needles: &[(String, Option<usize>)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (i, (needle, _)) in needles.iter().enumerate() {
            let at =
                (0..text.len()).filter(|&at| text.as_bytes()[at..].starts_with(needle.as_bytes()));
            out.extend(at.map(|at| (i, at)));
        }
        out
    }

    #[test]
    fn known_needles_are_found_wherever_they_are() {
        let mut random = Random(7);
        let mut strides = [0; 9];
        let mut places = 0;
        let (mut tiny, mut fused) = (false, 0);
        let geometry = HardwareProfile::get().geometry;
        for _ in 0..if cfg!(debug_assertions) {
            3_000
        } else {
            40_000
        } {
            let shortest = [MIN_FORM, 7, 11, 16][random.below(4)];
            let mut needles = Vec::new();
            for _ in 0..1 + random.below(12) {
                if random.below(3) == 0 {
                    let (before, after) = (1 + random.below(4), 1 + random.below(4));
                    let before = random.text(before);
                    let mask = ["...", "***", "****", "••••"][random.below(4)];
                    let needle = format!("{before}{mask}{}", random.text(after));
                    needles.push((needle, Some(before.len())));
                } else {
                    let chars = shortest + random.below(12);
                    needles.push((random.text(chars), None));
                }
            }
            let forms = needles.iter().map(|(needle, mask)| match mask {
                Some(mask) => Form::Masked(needle.as_bytes(), *mask),
                None => Form::Plain(needle.as_bytes()),
            });
            // Every other filter gets caches so small that its tables are capped.
            tiny = !tiny;
            let filter = if tiny {
                let geometry =
                    ComputeGeometry { l2_tile_bytes: 128, l2_hot_bytes: 1024, ..geometry };
                KnownFilter::for_caches(forms, &geometry)
            } else {
                KnownFilter::new(forms)
            };
            fused += usize::from(filter.samples.fuse.is_some());
            strides[filter.stride] += 1;

            let mut text = String::new();
            let len = [20, 80, 200][random.below(3)];
            while text.len() < len {
                if random.below(3) == 0 {
                    text += &needles[random.below(needles.len())].0;
                } else {
                    let chars = random.below(20);
                    text += &random.text(chars);
                }
            }
            let expected = all_places(&text, &needles);
            places += expected.len();
            let confirmed = |portable: bool| {
                let mut out = Vec::new();
                let mut found = |i: usize, at: usize| {
                    if text.as_bytes()[at..].starts_with(needles[i].0.as_bytes()) {
                        out.push((i, at));
                    }
                    false
                };
                if portable {
                    filter.scan_portable(text.as_bytes(), &mut found);
                } else {
                    filter.scan(text.as_bytes(), found);
                }
                out.sort_unstable();
                out.dedup();
                out
            };
            assert_eq!(confirmed(false), expected, "{text:?} {needles:?}");
            assert_eq!(confirmed(true), expected, "portable, {text:?} {needles:?}");
        }
        assert!([2, 4, 8].iter().all(|&stride| strides[stride] > 20));
        assert!(places > 3_000);
        assert!(fused > 100, "only {fused} filters had more grams than words");
    }

    #[test]
    fn tables_together_stay_within_their_share_of_the_l2() {
        let mut random = Random(11);
        for l2 in [32 << 10, 96 << 10, 256 << 10, 2 << 20] {
            let geometry = ComputeGeometry {
                l2_tile_bytes: 1 << (l2 / 2_usize).ilog2(),
                l2_hot_bytes: l2 / 4 * 3,
                ..HardwareProfile::get().geometry
            };
            for secrets in [0, 1, 80, 3_000] {
                let needles: Vec<_> = (0..secrets)
                    .map(|_| {
                        let mut random = || format!("{:08x}", random.below(1 << 32));
                        (random() + &random() + &random(), random())
                    })
                    .collect();
                let masked: Vec<_> =
                    needles.iter().map(|(_, r)| format!("{}...{}", &r[..4], &r[4..])).collect();
                let forms = needles.iter().map(|(n, _)| Form::Plain(n.as_bytes()));
                let forms = forms.chain(masked.iter().map(|m| Form::Masked(m.as_bytes(), 4)));
                let filter = KnownFilter::for_caches(forms, &geometry);
                assert!(filter.hot_bytes() <= geometry.l2_hot_bytes, "{l2} {secrets}");
                // With room for them there are at least as many words as grams, and no more
                // than twice as many. Otherwise as many as fit.
                let samples = &filter.samples;
                let words = samples.words.len();
                assert!(
                    words == 64
                        || words > samples.grams.len() / 2 && words <= 2 * samples.grams.len()
                        || words * 4 == geometry.l2_tile_bytes,
                    "{l2} {secrets} {words}"
                );
            }
        }
    }

    #[test]
    fn bits_spread_without_pdep_as_with_it() {
        for m in 0..1u64 << 16 {
            let expected = (0..16).fold(0, |all, i| all | (m >> i & 1) << (4 * i));
            assert_eq!(spread_fours(m), expected);
        }
    }
}
