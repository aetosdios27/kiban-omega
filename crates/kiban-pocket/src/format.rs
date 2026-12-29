//! Bytes on disk, shared by the epoch log and the checkpoints.
//!
//! The unit is a *run*: up to 256 final states of keys, `[n][bytes]`, then `n` kind
//! bytes, `n` word pairs and the out-of-line bytes. A run says what each key *is*
//! after the epoch (or that it is gone), never a difference to an earlier state.
//! That makes replay idempotent, which is what allows a checkpoint to be scanned
//! while writers keep running.
//!
//! An epoch record is `header, part table, part 0, part 1, ...`. Parts are encoded and
//! hashed by different threads; the header's digest covers their digests, the segment
//! number and the previous record's digest, so a torn, corrupt, reordered or recycled
//! record cannot verify.

use crate::arena::{Arena, len_of};
use crate::hash::unmix;
use crate::pocket::{BURIED, K_LONG, K_WORD, V_LOC, V_NONE, V_SHORT};
use crate::region::Big;

/// 4096 bytes is part of the on-disk format and must never change, whatever the page
/// or sector size of the machine.
pub const BLOCK: usize = 4096;
const _: () = assert!(BLOCK == 4096);
pub const HEADER: usize = 128;
pub const PART: usize = 48;
/// Entries per run.
pub const RUN: usize = 256;
const MAGIC: u64 = 0x3130_434f_5042_4b45; // "EKBPOC01"
pub type Digest = [u8; 32];

/// Bytes in pages of their own, as direct I/O needs them.
#[derive(Default)]
pub struct Buf(Big);
impl Buf {
    pub fn with_capacity(cap: usize) -> Self {
        let mut b = Big::default();
        b.reserve(cap);
        Self(b)
    }
    pub fn clear(&mut self) {
        self.0.clear();
    }
    pub fn capacity(&self) -> usize {
        self.0.capacity()
    }
    /// Append `n` bytes of unspecified content and return them.
    pub fn grow(&mut self, n: usize) -> &mut [u8] {
        let at = self.0.len();
        self.0.set_len(at + n);
        &mut self.0[at..]
    }
    /// Zero-fill up to a block boundary.
    pub fn pad(&mut self) {
        let n = self.0.len().next_multiple_of(BLOCK) - self.0.len();
        self.grow(n).fill(0);
    }
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

#[inline(always)]
pub fn word(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
#[inline(always)]
pub fn set_word(b: &mut [u8], i: usize, x: u64) {
    b[i..i + 8].copy_from_slice(&x.to_le_bytes());
}

/// Up to 7 bytes in a word, their number in the top byte.
#[inline(always)]
pub fn pack_short(b: &[u8]) -> u64 {
    let mut w = [0; 8];
    w[..b.len()].copy_from_slice(b);
    w[7] = b.len() as u8;
    u64::from_le_bytes(w)
}
/// The bytes of an inline word; `full` = it is 8 plain bytes, not a short string.
#[inline(always)]
pub fn unpack(w: &[u8; 8], full: bool) -> &[u8] {
    if full { w } else { &w[..(w[7] as usize).min(7)] }
}

/// One slot's content as read, with the hash its position implies.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub h: u64,
    pub word: u64,
    pub kk: u8,
    pub vk: u8,
}

/// Append one run. Every locator in `items` must be protected from reuse.
///
/// # Safety
/// See [`Arena::bytes`].
#[inline]
pub unsafe fn emit_run(buf: &mut Buf, arena: &Arena, seed: u64, items: &[Item]) {
    const ARENA_AHEAD: usize = 16;
    let n = items.len();
    debug_assert!(n <= RUN);
    if n == 0 {
        return;
    }
    let (kinds, words) = (n, n * 16);
    let mut payload = 0usize;
    for i in items {
        payload += match (i.kk as u64, i.vk as u64) {
            (K_LONG, V_LOC) => len_of(i.word) - 4,
            (K_LONG, _) => arena.record(i.word).0.len(),
            (_, V_LOC) => len_of(i.word),
            _ => 0,
        };
    }
    let b = buf.grow(16 + kinds + words + payload);
    set_word(b, 0, n as u64);
    set_word(b, 8, (kinds + words + payload) as u64);
    let (ks, rest) = b[16..].split_at_mut(kinds);
    let (ws, pay) = rest.split_at_mut(words);
    if payload == 0 {
        for ((i, k), w) in items.iter().zip(ks).zip(ws.as_chunks_mut::<16>().0) {
            *k = i.kk << 2 | i.vk;
            set_word(w, 0, unmix(i.h) ^ seed);
            set_word(w, 8, i.word);
        }
        return;
    }
    let mut pay_ptr = pay.as_mut_ptr();
    for i in items.iter().take(ARENA_AHEAD) {
        i.prefetch(arena);
    }
    for (idx, ((i, k), w)) in items.iter().zip(ks).zip(ws.as_chunks_mut::<16>().0).enumerate() {
        if let Some(ahead) = items.get(idx + ARENA_AHEAD) {
            ahead.prefetch(arena);
        }
        *k = i.kk << 2 | i.vk;
        let (a, v) = if i.kk as u64 == K_LONG {
            let (key, val) = arena.record(i.word);
            let val = if i.vk as u64 == V_LOC { val } else { &[] };
            std::ptr::copy_nonoverlapping(key.as_ptr(), pay_ptr, key.len());
            pay_ptr = pay_ptr.add(key.len());
            std::ptr::copy_nonoverlapping(val.as_ptr(), pay_ptr, val.len());
            pay_ptr = pay_ptr.add(val.len());
            (key.len() as u64, if i.vk as u64 == V_SHORT { BURIED } else { val.len() as u64 })
        } else if i.vk as u64 == V_LOC {
            let len = len_of(i.word);
            let src = arena.at(i.word);
            if len == 64 {
                std::ptr::copy_nonoverlapping(src, pay_ptr, 64);
            } else {
                std::ptr::copy_nonoverlapping(src, pay_ptr, len);
            }
            pay_ptr = pay_ptr.add(len);
            (unmix(i.h) ^ seed, len as u64)
        } else {
            (unmix(i.h) ^ seed, i.word)
        };
        set_word(w, 0, a);
        set_word(w, 8, v);
    }
    debug_assert_eq!(pay_ptr.offset_from(pay.as_ptr()) as usize, payload);
}

#[derive(Clone, Copy, Debug)]
pub enum KeyRef<'a> {
    /// `(kind, word)` of a key of up to 8 bytes.
    Word(u64, u64),
    Long(&'a [u8]),
}
#[derive(Clone, Copy, Debug)]
pub enum ValRef<'a> {
    Gone,
    /// Known to be deleted, see [`Session::bury`](crate::Session::bury).
    Buried,
    /// `(kind, word)` of a value of up to 8 bytes.
    Word(u64, u64),
    Bytes(&'a [u8]),
}
impl KeyRef<'_> {
    pub fn to_vec(&self) -> Vec<u8> {
        match self {
            KeyRef::Word(kk, w) => unpack(&w.to_le_bytes(), *kk == K_WORD).to_vec(),
            KeyRef::Long(b) => b.to_vec(),
        }
    }
}
impl ValRef<'_> {
    pub fn to_vec(&self) -> Option<Vec<u8>> {
        match self {
            ValRef::Gone | ValRef::Buried => None,
            ValRef::Word(vk, w) => Some(unpack(&w.to_le_bytes(), *vk == crate::pocket::V_WORD).to_vec()),
            ValRef::Bytes(b) => Some(b.to_vec()),
        }
    }
}

/// Visit every entry of a sequence of runs; `None` if the bytes make no sense.
pub fn read_runs<'a>(mut b: &'a [u8], mut f: impl FnMut(KeyRef<'a>, ValRef<'a>)) -> Option<u64> {
    let mut total = 0;
    while !b.is_empty() {
        if b.len() < 16 {
            return None;
        }
        let (n, len) = (usize::try_from(word(b, 0)).ok()?, usize::try_from(word(b, 8)).ok()?);
        let body = b[16..].get(..len)?;
        b = &b[16 + len..];
        if n > RUN || len < n * 17 {
            return None;
        }
        let (ks, rest) = body.split_at(n);
        let (ws, mut pay) = rest.split_at(n * 16);
        let mut take = |n: u64| {
            let (a, b) = pay.split_at_checked(usize::try_from(n).ok()?)?;
            pay = b;
            Some(a)
        };
        for (&k, w) in ks.iter().zip(ws.as_chunks::<16>().0) {
            let (kk, vk, a, v) = (k as u64 >> 2, k as u64 & 3, word(w, 0), word(w, 8));
            let key = match kk {
                0 | 4.. => return None,
                K_LONG => KeyRef::Long(take(a)?),
                _ => KeyRef::Word(kk, a),
            };
            let val = match vk {
                V_NONE => ValRef::Gone,
                V_LOC => ValRef::Bytes(take(v)?),
                V_SHORT if v == BURIED => ValRef::Buried,
                _ => ValRef::Word(vk, v),
            };
            f(key, val);
        }
        if !pay.is_empty() {
            return None;
        }
        total += n as u64;
    }
    Some(total)
}

/// One epoch, encoded but not yet given a place in the log.
pub struct Record {
    pub epoch: u64,
    /// `bufs[0]` starts with the header; each buffer is one part, padded to a block.
    pub bufs: Vec<Buf>,
}
impl Record {
    /// Reserve room for the header and a table of `parts` in the first buffer.
    pub fn begin(buf: &mut Buf, parts: usize) {
        buf.clear();
        buf.grow(HEADER + parts * PART).fill(0);
    }
    /// Hash part `i` (now complete) and pad it. Parts other than 0 fill their buffer.
    pub fn seal_part(buf: &mut Buf, start: usize) -> [u8; PART] {
        let mut e = [0; PART];
        set_word(&mut e, 0, (buf.bytes().len() - start) as u64);
        e[8..40].copy_from_slice(blake3::hash(&buf.bytes()[start..]).as_bytes());
        buf.pad();
        e
    }
    pub fn finish(epoch: u64, ops: u64, entries: u64, mut bufs: Vec<Buf>, table: &[[u8; PART]]) -> Self {
        let size: usize = bufs.iter().map(|b| b.bytes().len()).sum();
        let b = bufs[0].bytes_mut();
        for (i, x) in [MAGIC, 0, epoch, ops, entries, table.len() as u64, size as u64].into_iter().enumerate() {
            set_word(b, i * 8, x);
        }
        for (i, e) in table.iter().enumerate() {
            b[HEADER + i * PART..][..PART].copy_from_slice(e);
        }
        Self { epoch, bufs }
    }
    pub fn size(&self) -> usize {
        self.bufs.iter().map(|b| b.bytes().len()).sum()
    }
    /// Give the record its place: segment, newest record known to be durable, and
    /// predecessor. Returns its digest.
    pub fn stamp(&mut self, seq: u64, durable: u64, prev: &Digest) -> Digest {
        let b = self.bufs[0].bytes_mut();
        set_word(b, 8, seq);
        set_word(b, 56, durable);
        b[64..96].copy_from_slice(prev);
        let d = head_digest(b, word(b, 40) as usize);
        b[96..128].copy_from_slice(&d);
        d
    }
}

/// Digest of a header and its part table, with the digest field taken as zero.
fn head_digest(b: &[u8], parts: usize) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(&b[..96]).update(&[0; 32]).update(&b[HEADER..HEADER + parts * PART]);
    *h.finalize().as_bytes()
}

/// A record's verified header.
#[derive(Clone, Debug)]
pub struct Head {
    pub seq: u64,
    pub epoch: u64,
    pub ops: u64,
    pub entries: u64,
    pub durable: u64,
    pub size: usize,
    pub prev: Digest,
    pub digest: Digest,
    /// Where each part starts and ends, relative to the record.
    pub parts: Vec<(usize, usize, Digest)>,
}

/// Check the header at the start of `b`, but not yet the parts.
pub fn read_head(b: &[u8]) -> Option<Head> {
    if b.len() < HEADER || word(b, 0) != MAGIC {
        return None;
    }
    let (n, size) = (word(b, 40) as usize, word(b, 48) as usize);
    if n == 0 || n > 4096 || b.len() < HEADER + n * PART || size > b.len() || size % BLOCK != 0 {
        return None;
    }
    let digest: Digest = b[96..128].try_into().unwrap();
    if head_digest(b, n) != digest {
        return None;
    }
    let mut at = HEADER + n * PART;
    let mut parts = Vec::with_capacity(n);
    for e in b[HEADER..at].as_chunks::<PART>().0 {
        let end = at.checked_add(word(e, 0) as usize)?;
        parts.push((at, end, e[8..40].try_into().unwrap()));
        at = end.next_multiple_of(BLOCK);
    }
    (at == size).then(|| Head {
        seq: word(b, 8),
        epoch: word(b, 16),
        ops: word(b, 24),
        entries: word(b, 32),
        durable: word(b, 56),
        size,
        prev: b[64..96].try_into().unwrap(),
        digest,
        parts,
    })
}

/// Fast vectorized check that every byte in `b` is zero.
#[inline]
pub(crate) fn is_all_zero(b: &[u8]) -> bool {
    // SAFETY: `u128` has no invalid bit patterns; `align_to` handles alignment.
    let (pre, mid, suf) = unsafe { b.align_to::<u128>() };
    pre.iter().all(|&x| x == 0) && mid.iter().all(|&x| x == 0) && suf.iter().all(|&x| x == 0)
}

impl Head {
    /// Check part `i` of the record at the start of `b`, padding included.
    pub fn part_ok(&self, b: &[u8], i: usize) -> bool {
        let (from, to, d) = &self.parts[i];
        let pad = &b[*to..to.next_multiple_of(BLOCK)];
        blake3::hash(&b[*from..*to]).as_bytes() == d && is_all_zero(pad)
    }
}

impl Item {
    /// Start loading the out-of-line bytes, if any.
    #[inline(always)]
    pub fn prefetch(&self, a: &Arena) {
        if self.kk as u64 == K_LONG || self.vk as u64 == V_LOC {
            let p = a.at(self.word) as *const i8;
            // SAFETY: prefetch never faults.
            unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p) }
        }
    }
}
