//! The cold tier on disk, for more data than fits in memory.
//!
//! It is a list of *runs*: files of sorted entries that never change once written. Each
//! drain of the hot tier adds one, and a thread merges neighbours in age so that there
//! are never many. A key's newest entry counts; an entry without a value says that the
//! key was deleted, and goes once nothing older is left for it to hide.
//!
//! In memory stay, per run, compact block separators and a filter of 12 bits per key that
//! spares nearly every read of a run without the key. Verified hot blocks live in a
//! sharded, memory-bounded SIEVE cache so hot point lookups skip both `pread` and
//! checksum verification; cold reads check a 64-bit AVX2 XXH3-style block checksum and
//! binary-search restart points inside the 4 KiB block.
//!
//! # Crashes
//! `MANIFEST` names the runs, and is replaced by renaming a new one over it. A run is on
//! disk before the manifest names it, and is deleted only after a manifest without it is.
//! Files it does not name are left-overs, and are removed when opening.
//!
//! # File formats
//! Blocks, index, filter, footer.
//! - `KIBANRUN` (v1): unpadded blocks, 24-byte `Place` index entries with 64-bit BLAKE3
//!   block hashes, full first keys.
//! - `KIBANRN2` (v2): 4 KiB-padded blocks (`0xff` padding), 24-byte `Place` index entries
//!   with 64-bit BLAKE3 block hashes, full first keys.
//! - `KIBANRN3` (v3, current): 4 KiB-padded blocks with restart points every 4 entries and
//!   an offset-bound 64-bit XXH3-style checksum trailer inside each block (`[entries][0xff pad]
//!   [restarts: u16 * N][entries_end: u32][num_restarts: u16][checksum64: u64]`). Index stores
//!   shortest separator keys and 4-byte `key_end`s when all blocks are 4 KiB (or 8-byte
//!   `[at_page, key_end]` pairs when any block exceeds 4 KiB). Footer and manifest remain
//!   protected by full 256-bit BLAKE3 digests.

use super::hot::{Big, Entries, Plain};
use super::*;
use crate::simd::SimdTier;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fs::{self, File};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering::*, compiler_fence};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Condvar, OnceLock, Weak};
use std::thread::JoinHandle;

/// 4096 bytes is part of the on-disk format and must never change, whatever the page
/// or sector size of the machine.
const BLOCK: usize = 4096;
const _: () = assert!(BLOCK == 4096);
const GONE: u32 = u32::MAX;
/// Current format: 4 KiB-padded blocks with restart points, in-block 64-bit checksum, and compact index.
const MAGIC_3: &[u8; 8] = b"KIBANRN3";
/// Padded blocks with 24-byte index places and per-block BLAKE3 hashes.
const MAGIC_2: &[u8; 8] = b"KIBANRN2";
/// Before blocks were padded.
const MAGIC_1: &[u8; 8] = b"KIBANRUN";
const FOOTER: usize = 8 * 6 + 32;
/// High bit of `blocks` in a v3 footer: every block in the run is exactly `BLOCK` bytes.
const FLAG_UNIFORM_4K: u64 = 1 << 63;
/// Entries between restart points inside a v3 block.
const RESTART_INTERVAL: usize = 4;
/// Fixed bytes at the very end of a v3 block: `[entries_end: u32][num_restarts: u16][checksum64: u64]`.
const V3_FIXED_TRAILER: usize = 14;
/// Merge as soon as this many neighbours are of similar size.
const FEW: usize = 4;
/// Merge anyway from this many runs on. From twice as many on writers are slowed down, more
/// and more, and at `MOST` drains have to wait.
const MANY: usize = 12;
const MOST: usize = 4 * MANY;
/// One of them leaves merges of more than `LARGE` bytes to the others, so that small ones
/// never have to wait until a large one is done.
const MERGERS: usize = 3;
const LARGE: u64 = 256 << 20;
/// Bytes after which to have the disk start on them, where direct writes are not possible: one
/// large sync at the end would hold up the log's small ones.
const SYNC_EVERY: usize = 4 << 20;
/// Default user-space SIEVE block cache budget when opened without a memory budget hint.
#[cfg(test)]
const DEFAULT_CACHE_BYTES: usize = 8 << 20;
/// Number of cache-line-isolated shards in the SIEVE block cache.
const CACHE_SHARDS: usize = 128;
/// Per-entry accounting overhead (HashMap + SlabSlot) in the block cache.
const CACHE_ENTRY_OVERHEAD: usize = 64;
/// Reader slots for lock-free epoch-protected `Runs` snapshots.
const MAX_READER_SLOTS: usize = 128;

type Pair = (Vec<u8>, Vec<u8>);
type Digest = [u8; 32];

#[derive(Clone, Copy)]
#[repr(transparent)]
struct Word32(u32);
// SAFETY: plain 32-bit integer without padding.
unsafe impl Plain for Word32 {}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("the disk tier is damaged: {what}"))
}
/// Lookups have no way to say that they failed. To say that the key does not exist
/// would be a lie, and whoever relies on it might destroy more.
fn must<T>(r: io::Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("kiban: cannot read the disk tier: {e}"))
}
fn short_hash(b: &[u8]) -> u64 {
    u64::from_le_bytes(blake3::hash(b).as_bytes()[..8].try_into().unwrap())
}
#[inline(always)]
fn get_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
}
#[inline(always)]
fn get_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
#[inline(always)]
fn get_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

// -------------------------------------------------------------- checksum

const XXH_INIT: [u64; 8] = [
    0x243f_6a88_85a3_08d3,
    0x1319_8a2e_0370_7344,
    0xa409_3822_299f_31d0,
    0x082e_fa98_ec4e_6c89,
    0x4528_21e6_38d0_1377,
    0xbe54_66cf_34e9_0c6c,
    0xc0ac_29b7_c97c_50dd,
    0x3f84_d5b5_b547_0917,
];
const XXH_SECRET: [u64; 8] = [
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
    0x94d0_49bb_1331_11eb,
    0xd6e8_feb8_6659_fd93,
    0xa5a3_564e_27f8_862d,
    0x3c6e_f372_fe94_f82b,
    0xbb67_ae85_84ca_a73b,
    0x6a09_e667_f3bc_c908,
];
const XXH_SCRAMBLE_SECRET: [u64; 8] = [
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
    0xcbbb_9d5d_c105_9ed8,
    0x629a_292a_367c_d507,
    0x9159_015a_3070_dd17,
    0x152f_ecd8_f70e_5939,
];
const XXH_PRIME32_1: u64 = 0x9e37_79b1;

#[inline(always)]
const fn mix_offset_64(at: u64) -> u64 {
    let mut z = at.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

// Stripe contributions are added until the next scramble. Distinct masks
// within each group make the sum sensitive to reordered 64-byte regions.
const STRIPE_MASKS: [[u64; 8]; 16] = {
    let mut masks = [[0; 8]; 16];
    let mut i = 0;
    while i < 128 {
        masks[i / 8][i % 8] = mix_offset_64(i as u64);
        i += 1;
    }
    masks
};

#[inline(always)]
fn mul128_fold(a: u64, b: u64) -> u64 {
    let p = (a as u128).wrapping_mul(b as u128);
    (p as u64) ^ ((p >> 64) as u64)
}

#[inline(always)]
fn finalize_xxh64(mut acc: [u64; 8], tail: &[u8], total_len: usize) -> u64 {
    let (tail_words, rem) = tail.as_chunks::<8>();
    for (k, chunk) in tail_words.iter().enumerate() {
        let w = u64::from_le_bytes(*chunk);
        let mixed = w ^ XXH_SECRET[k];
        let prod = (mixed & 0xffff_ffff).wrapping_mul(mixed >> 32);
        acc[k] = acc[k].wrapping_add(w.rotate_left(32)).wrapping_add(prod);
    }
    if !rem.is_empty() {
        let mut last = [0u8; 8];
        last[..rem.len()].copy_from_slice(rem);
        let w = u64::from_le_bytes(last) ^ ((rem.len() as u64) << 56);
        let mixed = w ^ XXH_SECRET[7];
        let prod = (mixed & 0xffff_ffff).wrapping_mul(mixed >> 32);
        acc[7] = acc[7].wrapping_add(w.rotate_left(32)).wrapping_add(prod);
    }
    let mut h = (total_len as u64).wrapping_mul(0x9e37_79b1_85eb_ca87);
    for i in 0..4 {
        h = h.wrapping_add(mul128_fold(
            acc[2 * i] ^ XXH_SECRET[2 * i],
            acc[2 * i + 1] ^ XXH_SECRET[2 * i + 1],
        ));
    }
    h ^= h >> 37;
    h = h.wrapping_mul(0x1656_6791_9e37_79f9);
    h ^ (h >> 32)
}

/// Portable scalar 64-bit XXH3-style block checksum (bit-for-bit identical to AVX2).
fn raw_block_checksum64_scalar(payload: &[u8]) -> u64 {
    let mut acc = XXH_INIT;
    let (stripes, tail) = payload.as_chunks::<64>();
    for (idx, stripe) in stripes.iter().enumerate() {
        let (words, _) = stripe.as_chunks::<8>();
        let w = std::array::from_fn::<u64, 8, _>(|j| u64::from_le_bytes(words[j]));
        for j in 0..8 {
            let mixed = w[j] ^ STRIPE_MASKS[idx & 15][j];
            let prod = (mixed & 0xffff_ffff).wrapping_mul(mixed >> 32);
            acc[j] = acc[j].wrapping_add(w[j ^ 1]).wrapping_add(prod);
        }
        if (idx & 15) == 15 {
            for j in 0..8 {
                acc[j] = (acc[j] ^ (acc[j] >> 47) ^ XXH_SCRAMBLE_SECRET[j]).wrapping_mul(XXH_PRIME32_1);
            }
        }
    }
    finalize_xxh64(acc, tail, payload.len())
}

/// AVX2-accelerated 64-bit XXH3-style checksum.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn raw_block_checksum64_avx2(payload: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    // SAFETY: constants are 8-element u64 arrays (64 bytes); unaligned 32-byte loads stay in-bounds.
    let (s0, s1, mut acc0, mut acc1) = unsafe {
        (
            _mm256_loadu_si256(XXH_SCRAMBLE_SECRET.as_ptr().cast()),
            _mm256_loadu_si256(XXH_SCRAMBLE_SECRET.as_ptr().add(4).cast()),
            _mm256_loadu_si256(XXH_INIT.as_ptr().cast()),
            _mm256_loadu_si256(XXH_INIT.as_ptr().add(4).cast()),
        )
    };
    let prime32 = _mm256_set1_epi64x(XXH_PRIME32_1 as i64);
    let (stripes, tail) = payload.as_chunks::<64>();
    for (idx, stripe) in stripes.iter().enumerate() {
        let ptr = stripe.as_ptr();
        // SAFETY: `stripe` is `[u8; 64]`, so offsets 0 and 32 each cover 32 valid bytes.
        let (v0, v1) = unsafe {
            (
                _mm256_loadu_si256(ptr.cast()),
                _mm256_loadu_si256(ptr.add(32).cast()),
            )
        };
        let mask = STRIPE_MASKS[idx & 15].as_ptr();
        // SAFETY: each mask has two complete 32-byte halves.
        let (k0, k1) = unsafe {
            (_mm256_loadu_si256(mask.cast()), _mm256_loadu_si256(mask.add(4).cast()))
        };
        let m0 = _mm256_xor_si256(v0, k0);
        let p0 = _mm256_mul_epu32(m0, _mm256_srli_epi64::<32>(m0));
        acc0 = _mm256_add_epi64(acc0, _mm256_add_epi64(_mm256_shuffle_epi32::<0x4E>(v0), p0));

        let m1 = _mm256_xor_si256(v1, k1);
        let p1 = _mm256_mul_epu32(m1, _mm256_srli_epi64::<32>(m1));
        acc1 = _mm256_add_epi64(acc1, _mm256_add_epi64(_mm256_shuffle_epi32::<0x4E>(v1), p1));

        if (idx & 15) == 15 {
            let x0 = _mm256_xor_si256(_mm256_xor_si256(acc0, _mm256_srli_epi64::<47>(acc0)), s0);
            let lo0 = _mm256_mul_epu32(x0, prime32);
            let hi0 = _mm256_slli_epi64::<32>(_mm256_mul_epu32(_mm256_srli_epi64::<32>(x0), prime32));
            acc0 = _mm256_add_epi64(lo0, hi0);

            let x1 = _mm256_xor_si256(_mm256_xor_si256(acc1, _mm256_srli_epi64::<47>(acc1)), s1);
            let lo1 = _mm256_mul_epu32(x1, prime32);
            let hi1 = _mm256_slli_epi64::<32>(_mm256_mul_epu32(_mm256_srli_epi64::<32>(x1), prime32));
            acc1 = _mm256_add_epi64(lo1, hi1);
        }
    }
    let mut acc = [0u64; 8];
    // SAFETY: `acc` is `[u64; 8]` (64 bytes).
    unsafe {
        _mm256_storeu_si256(acc.as_mut_ptr().cast(), acc0);
        _mm256_storeu_si256(acc.as_mut_ptr().add(4).cast(), acc1);
    }
    finalize_xxh64(acc, tail, payload.len())
}

/// What the checksum of a block of [`BLOCK`] bytes runs on this CPU.
#[inline]
pub(crate) fn block_checksum_backend() -> SimdTier {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return SimdTier::Avx2;
    }
    SimdTier::Scalar
}

/// For the report of [`crate::simd::manifest`].
pub(crate) fn block_checksum_matches_scalar(payload: &[u8]) -> bool {
    raw_block_checksum64(payload) == raw_block_checksum64_scalar(payload)
}

/// Hardware-accelerated 64-bit checksum over a v3 block payload (all bytes except the trailing 8-byte checksum).
#[inline]
fn raw_block_checksum64(payload: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if payload.len() >= 64 && block_checksum_backend() == SimdTier::Avx2 {
        // SAFETY: `avx2` verified at runtime.
        return unsafe { raw_block_checksum64_avx2(payload) };
    }
    raw_block_checksum64_scalar(payload)
}

/// Offset-bound 64-bit checksum for a v3 block: detects bit flips, zeroed blocks, and misplaced/swapped blocks,
/// while allowing parallel chunk builders to adjust `at` with a single 64-bit XOR.
#[inline]
fn block_checksum64(payload: &[u8], at: u64) -> u64 {
    raw_block_checksum64(payload) ^ mix_offset_64(at)
}

/// Shortest byte slice `sep` satisfying `prev_last < sep <= first` (requires `prev_last < first`).
#[inline]
fn shortest_sep<'a>(prev_last: &[u8], first: &'a [u8]) -> &'a [u8] {
    let diff = prev_last.iter().zip(first).take_while(|(x, y)| x == y).count();
    &first[..(diff + 1).min(first.len())]
}

/// Have the disk write a part of `f`, and `wait` for it. Does not make it durable.
fn start_writing(f: &File, at: i64, n: i64, wait: bool) -> io::Result<()> {
    let all = libc::SYNC_FILE_RANGE_WAIT_BEFORE | libc::SYNC_FILE_RANGE_WRITE | libc::SYNC_FILE_RANGE_WAIT_AFTER;
    // SAFETY: no pointers involved.
    let r = unsafe { libc::sync_file_range(f.as_raw_fd(), at, n, if wait { all } else { libc::SYNC_FILE_RANGE_WRITE }) };
    match io::Error::last_os_error() {
        // To be told of a failure here can mean not to be told again by the sync at the end.
        e if r != 0 && matches!(e.raw_os_error(), Some(libc::EIO | libc::ENOSPC | libc::EDQUOT)) => Err(e),
        // Not every file system can do this, and none has to.
        _ => Ok(()),
    }
}
fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

// ----------------------------------------------------------- block cache

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BlockKey {
    run_id: u64,
    block: u32,
}

#[derive(Default)]
struct BlockKeyHasher(u64);
impl Hasher for BlockKeyHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b as u64;
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0 ^ i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z ^ (z >> 31)
    }
}

const SIEVE_NONE: u32 = u32::MAX;
/// Bits in each shard's 2-hash Bloom doorkeeper (128 * 64 = 8192 bits = 1 KiB/shard).
const DK_WORDS: usize = 128;
/// Reset doorkeeper after this many insertions per shard (~18% bit density with 3 probes -> <0.7% FP).
const DK_RESET: u32 = 512;

struct SlabSlot {
    key: BlockKey,
    visited: AtomicBool,
    prev: u32,
    next: u32,
}

/// Fixed 4 KiB slab-backed SIEVE cache shard: reuses evicted block buffers in place
/// with zero `malloc`/`free` churn after warmup.
struct SlabSieve {
    pages: Vec<[u8; BLOCK]>,
    meta: Vec<SlabSlot>,
    index: HashMap<BlockKey, u32, BuildHasherDefault<BlockKeyHasher>>,
    head: u32,
    tail: u32,
    hand: u32,
    max_slots: usize,
}
impl SlabSieve {
    fn new(max_slots: usize) -> Self {
        Self {
            pages: Vec::with_capacity(max_slots),
            meta: Vec::new(),
            index: HashMap::with_hasher(BuildHasherDefault::<BlockKeyHasher>::default()),
            head: SIEVE_NONE,
            tail: SIEVE_NONE,
            hand: SIEVE_NONE,
            max_slots,
        }
    }
    #[inline]
    fn get_with<R>(&self, key: &BlockKey, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let &idx = self.index.get(key)?;
        let slot = &self.meta[idx as usize];
        if !slot.visited.load(Relaxed) {
            slot.visited.store(true, Relaxed);
        }
        Some(f(&self.pages[idx as usize]))
    }
    fn insert(&mut self, key: BlockKey, block: &[u8; BLOCK]) -> bool {
        if self.max_slots == 0 || self.index.contains_key(&key) {
            return false;
        }
        if self.pages.len() < self.max_slots {
            let idx = self.pages.len() as u32;
            self.pages.push(*block);
            self.meta.push(SlabSlot {
                key,
                visited: AtomicBool::new(false),
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
            });
            self.link_head(idx);
            self.index.insert(key, idx);
            return true;
        }
        // Evict one unvisited slot via SIEVE hand and reuse its 4 KiB page in place.
        let mut cursor = if self.hand != SIEVE_NONE { self.hand } else { self.tail };
        loop {
            let slot = &self.meta[cursor as usize];
            if slot.visited.load(Relaxed) {
                slot.visited.store(false, Relaxed);
                cursor = slot.prev;
                if cursor == SIEVE_NONE {
                    cursor = self.tail;
                }
            } else {
                self.hand = slot.prev;
                break;
            }
        }
        let victim = cursor;
        let old_key = self.meta[victim as usize].key;
        self.unlink(victim);
        self.index.remove(&old_key);
        self.pages[victim as usize].copy_from_slice(block);
        let slot = &mut self.meta[victim as usize];
        slot.key = key;
        slot.visited.store(false, Relaxed);
        self.link_head(victim);
        self.index.insert(key, victim);
        false
    }
    #[inline]
    fn link_head(&mut self, idx: u32) {
        let old_head = self.head;
        self.meta[idx as usize].prev = SIEVE_NONE;
        self.meta[idx as usize].next = old_head;
        if old_head != SIEVE_NONE {
            self.meta[old_head as usize].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }
    #[inline]
    fn unlink(&mut self, idx: u32) {
        let prev = self.meta[idx as usize].prev;
        let next = self.meta[idx as usize].next;
        if prev != SIEVE_NONE {
            self.meta[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != SIEVE_NONE {
            self.meta[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.meta[idx as usize].prev = SIEVE_NONE;
        self.meta[idx as usize].next = SIEVE_NONE;
    }
}

#[repr(align(128))]
struct CacheShard {
    sieve: RwLock<SlabSieve>,
    /// Number of resident entries; lets empty shards skip the RwLock on cold workloads.
    resident: AtomicU32,
    /// Two-hit Bloom doorkeeper: admits only blocks seen more than once recently, avoiding
    /// write-lock contention and RAM waste on uniform cold scans.
    dk: [AtomicU64; DK_WORDS],
    dk_count: AtomicU32,
}
impl CacheShard {
    fn new(max_slots: usize) -> Self {
        Self {
            sieve: RwLock::new(SlabSieve::new(max_slots)),
            resident: AtomicU32::new(0),
            dk: [const { AtomicU64::new(0) }; DK_WORDS],
            dk_count: AtomicU32::new(0),
        }
    }
    #[inline]
    fn doorkeeper_admit(&self, h: u64) -> bool {
        let w1 = (h as usize) & (DK_WORDS - 1);
        let b1 = 1u64 << ((h >> 7) & 63);
        let w2 = ((h >> 13) as usize) & (DK_WORDS - 1);
        let b2 = 1u64 << ((h >> 20) & 63);
        let w3 = ((h >> 26) as usize) & (DK_WORDS - 1);
        let b3 = 1u64 << ((h >> 33) & 63);
        if (self.dk[w1].load(Relaxed) & b1) != 0
            && (self.dk[w2].load(Relaxed) & b2) != 0
            && (self.dk[w3].load(Relaxed) & b3) != 0
        {
            return true;
        }
        self.dk[w1].fetch_or(b1, Relaxed);
        self.dk[w2].fetch_or(b2, Relaxed);
        self.dk[w3].fetch_or(b3, Relaxed);
        if self.dk_count.fetch_add(1, Relaxed) >= DK_RESET
            && self.dk_count.swap(0, Relaxed) >= DK_RESET
        {
            for w in &self.dk {
                w.store(0, Relaxed);
            }
        }
        false
    }
}

/// Sharded, memory-bounded SIEVE cache for verified 4 KiB data blocks.
struct BlockCache {
    shards: Box<[CacheShard]>,
}
impl BlockCache {
    fn new(max_bytes: usize) -> Self {
        if max_bytes < BLOCK + CACHE_ENTRY_OVERHEAD {
            return Self { shards: Box::new([]) };
        }
        let per_shard = (max_bytes / CACHE_SHARDS).max(BLOCK + CACHE_ENTRY_OVERHEAD);
        let max_slots = per_shard / (BLOCK + CACHE_ENTRY_OVERHEAD);
        let shards: Vec<_> = (0..CACHE_SHARDS).map(|_| CacheShard::new(max_slots)).collect();
        Self { shards: shards.into_boxed_slice() }
    }
    #[inline]
    fn hash_key(key: BlockKey) -> u64 {
        let mut h = key.run_id.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (key.block as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 30;
        h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ (h >> 31)
    }
    #[inline]
    fn get_with<R>(&self, key: BlockKey, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        if self.shards.is_empty() {
            return None;
        }
        let h = Self::hash_key(key);
        let shard = &self.shards[(h as usize) & (CACHE_SHARDS - 1)];
        if shard.resident.load(Relaxed) == 0 {
            return None;
        }
        let g = shard.sieve.read().unwrap();
        g.get_with(&key, f)
    }
    #[inline]
    fn insert(&self, key: BlockKey, block: &[u8]) {
        if self.shards.is_empty() {
            return;
        }
        let Ok(exact) = <&[u8; BLOCK]>::try_from(block) else {
            return;
        };
        let h = Self::hash_key(key);
        let shard = &self.shards[(h as usize) & (CACHE_SHARDS - 1)];
        if !shard.doorkeeper_admit(h >> 7) {
            return;
        }
        if let Ok(mut g) = shard.sieve.try_write()
            && g.insert(key, exact)
        {
            shard.resident.fetch_add(1, Relaxed);
        }
    }
}

// -------------------------------------------------- lock-free runs cell

#[repr(align(128))]
struct PaddedPtr(AtomicPtr<Runs>);

#[repr(align(128))]
struct PaddedU64(AtomicU64);

#[repr(align(128))]
struct ReaderSlot {
    active: AtomicU64,
    taken: AtomicBool,
}
impl ReaderSlot {
    fn new() -> Self {
        Self { active: AtomicU64::new(0), taken: AtomicBool::new(false) }
    }
}

struct ReaderTable {
    slots: Box<[ReaderSlot]>,
}

struct ReaderLease {
    disk_id: u64,
    idx: usize,
    table: Weak<ReaderTable>,
}
struct ReaderLeases(Vec<ReaderLease>);
impl Drop for ReaderLeases {
    fn drop(&mut self) {
        LAST_READER.set((0, std::ptr::null()));
        for l in self.0.drain(..) {
            if let Some(t) = l.table.upgrade() {
                t.slots[l.idx].taken.store(false, Release);
            }
        }
    }
}
thread_local! {
    static LAST_READER: Cell<(u64, *const ReaderSlot)> = const { Cell::new((0, std::ptr::null())) };
    static READER_LEASES: RefCell<ReaderLeases> = const { RefCell::new(ReaderLeases(Vec::new())) };
}

fn membarrier_available() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        // SAFETY: syscall with no pointers.
        unsafe { libc::syscall(libc::SYS_membarrier, libc::MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0) == 0 }
    })
}

/// Lock-free epoch-protected snapshot of `Runs`.
///
/// Readers pin a thread-private cache-line-isolated slot and read `current` with zero
/// shared cache-line writes and zero `Arc` refcount touches. Writers (`install`) swap
/// `current`, synchronize via expedited `membarrier`, and reclaim retired snapshots.
struct RunsCell {
    id: u64,
    membarrier: bool,
    current: PaddedPtr,
    epoch: PaddedU64,
    table: Arc<ReaderTable>,
    retired: Mutex<Vec<(u64, *mut Runs)>>,
    /// Owned snapshot for infrequent operations (scans, merges, stats, or >128 threads).
    fallback: RwLock<Arc<Runs>>,
}
// SAFETY: `current` and `retired` own heap-allocated `Runs` guarded by epoch reclamation.
unsafe impl Send for RunsCell {}
unsafe impl Sync for RunsCell {}

impl RunsCell {
    fn new(initial: Runs) -> Self {
        static IDS: AtomicU64 = AtomicU64::new(1);
        let ptr = Box::into_raw(Box::new(initial.clone()));
        let slots: Vec<_> = (0..MAX_READER_SLOTS).map(|_| ReaderSlot::new()).collect();
        Self {
            id: IDS.fetch_add(1, Relaxed),
            membarrier: membarrier_available(),
            current: PaddedPtr(AtomicPtr::new(ptr)),
            epoch: PaddedU64(AtomicU64::new(1)),
            table: Arc::new(ReaderTable { slots: slots.into_boxed_slice() }),
            retired: Mutex::new(Vec::new()),
            fallback: RwLock::new(Arc::new(initial)),
        }
    }

    /// Run `f` with a zero-contention borrow of the current `Runs`.
    #[inline(always)]
    fn with<R>(&self, f: impl FnOnce(&Runs) -> R) -> R {
        let (id, ptr) = LAST_READER.get();
        if id == self.id {
            // SAFETY: this thread holds the lease on `ptr`, which lives in `self.table`.
            return self.with_slot(unsafe { &*ptr }, f);
        }
        self.with_slow(f)
    }

    #[inline(always)]
    fn with_slot<R>(&self, slot: &ReaderSlot, f: impl FnOnce(&Runs) -> R) -> R {
        struct Unpin<'a>(&'a ReaderSlot);
        impl Drop for Unpin<'_> {
            #[inline(always)]
            fn drop(&mut self) {
                self.0.active.store(0, Release);
            }
        }
        let e = self.epoch.0.load(Relaxed);
        if self.membarrier {
            slot.active.store(e, Relaxed);
            compiler_fence(SeqCst);
        } else {
            slot.active.store(e, SeqCst);
        }
        let _guard = Unpin(slot);
        // SAFETY: `slot.active` keeps `current` alive until `_guard` drops.
        let runs = unsafe { &*self.current.0.load(Acquire) };
        f(runs)
    }

    #[cold]
    #[inline(never)]
    fn with_slow<R>(&self, f: impl FnOnce(&Runs) -> R) -> R {
        let slot = READER_LEASES
            .try_with(|leases| self.lease(&mut leases.borrow_mut().0))
            .ok()
            .flatten();
        if let Some(ptr) = slot {
            LAST_READER.set((self.id, ptr));
            // SAFETY: leased above.
            return self.with_slot(unsafe { &*ptr }, f);
        }
        // More than 128 concurrent reader threads or TLS tearing down: fall back safely.
        let runs = self.snapshot();
        f(&runs)
    }

    fn lease(&self, held: &mut Vec<ReaderLease>) -> Option<*const ReaderSlot> {
        if let Some(l) = held.iter().find(|l| l.disk_id == self.id) {
            return Some(&self.table.slots[l.idx] as *const ReaderSlot);
        }
        held.retain(|l| l.table.strong_count() > 0);
        for (idx, slot) in self.table.slots.iter().enumerate() {
            if !slot.taken.load(Relaxed)
                && slot.taken.compare_exchange(false, true, Acquire, Relaxed).is_ok()
            {
                held.push(ReaderLease { disk_id: self.id, idx, table: Arc::downgrade(&self.table) });
                return Some(slot as *const ReaderSlot);
            }
        }
        None
    }

    /// Owned snapshot for infrequent callers (`range`, `each`, `get_batch`, `merge`, `stats`).
    fn snapshot(&self) -> Arc<Runs> {
        self.fallback.read().unwrap().clone()
    }

    /// Replace the snapshot, returning the previous owned `Arc<Runs>`.
    /// Caller holds `Shared::next`.
    fn swap(&self, new: Runs) -> Arc<Runs> {
        let new_ptr = Box::into_raw(Box::new(new.clone()));
        let old_arc = std::mem::replace(&mut *self.fallback.write().unwrap(), Arc::new(new));
        let old_ptr = self.current.0.swap(new_ptr, AcqRel);
        if self.membarrier {
            // SAFETY: registered via `membarrier_available`.
            let r = unsafe { libc::syscall(libc::SYS_membarrier, libc::MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0) };
            if r != 0 {
                std::sync::atomic::fence(SeqCst);
            }
        } else {
            std::sync::atomic::fence(SeqCst);
        }
        let ret_epoch = self.epoch.0.fetch_add(1, AcqRel);
        {
            let mut retired = self.retired.lock().unwrap();
            retired.push((ret_epoch, old_ptr));
        }
        self.reclaim();
        old_arc
    }

    /// Reclaim retired `Runs` snapshots that no active reader can still reference.
    fn reclaim(&self) {
        let mut retired = self.retired.lock().unwrap();
        if retired.is_empty() {
            return;
        }
        let mut min_active = u64::MAX;
        for slot in self.table.slots.iter() {
            let a = slot.active.load(Acquire);
            if a != 0 && a < min_active {
                min_active = a;
            }
        }
        let mut i = 0;
        while i < retired.len() {
            if retired[i].0 < min_active {
                let (_, ptr) = retired.swap_remove(i);
                // SAFETY: no reader can hold a reference to `ptr` once `min_active > ret_epoch`.
                drop(unsafe { Box::from_raw(ptr) });
            } else {
                i += 1;
            }
        }
    }
}

impl Drop for RunsCell {
    fn drop(&mut self) {
        let cur = *self.current.0.get_mut();
        if !cur.is_null() {
            // SAFETY: no calls are running when `Disk`/`Shared` drops.
            drop(unsafe { Box::from_raw(cur) });
        }
        for (_, ptr) in self.retired.get_mut().unwrap().drain(..) {
            // SAFETY: as above.
            drop(unsafe { Box::from_raw(ptr) });
        }
    }
}

// ---------------------------------------------------------------- filter

/// A Bloom filter in blocks of 256 bits: one bit in each of eight words of one block.
struct Filter;
impl Filter {
    fn size(keys: usize) -> usize {
        (keys * 12).div_ceil(256).max(1) * 32
    }
    #[inline]
    fn place(size: usize, hash: u64) -> (usize, [u32; 8]) {
        const SALT: [u32; 8] =
            [0x47b6137b, 0x44974d91, 0x8824ad5b, 0xa2b7289d, 0x705495c7, 0x2df1424b, 0x9efc4947, 0x5c6bfb31];
        // The shard number of the tier in memory is made of the same bits.
        let h = hash.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ hash >> 32;
        let at = (((h >> 32) * (size as u64 / 32)) >> 32) as usize;
        (at * 32, SALT.map(|s| 1 << ((h as u32).wrapping_mul(s) >> 27)))
    }
    fn add(filter: &mut [u8], hash: u64) {
        let (at, bits) = Self::place(filter.len(), hash);
        for (w, b) in filter[at..at + 32].as_chunks_mut::<4>().0.iter_mut().zip(bits) {
            *w = (u32::from_le_bytes(*w) | b).to_le_bytes();
        }
    }
    #[inline]
    fn may_have(filter: &[u8], hash: u64) -> bool {
        let (at, bits) = Self::place(filter.len(), hash);
        filter[at..at + 32].as_chunks::<4>().0.iter().zip(bits).all(|(w, b)| u32::from_le_bytes(*w) & b != 0)
    }
}

// ----------------------------------------------------------------- index

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    V1,
    V2,
    V3Uniform,
    V3Var,
}
impl Format {
    #[inline(always)]
    fn is_v3(self) -> bool {
        matches!(self, Self::V3Uniform | Self::V3Var)
    }
    #[inline(always)]
    fn is_padded(self) -> bool {
        self != Self::V1
    }
}

#[derive(Clone, Copy)]
struct Place {
    at: u64,
    len: u32,
    /// BLAKE3 short hash for v1/v2; unused (0) for v3 (which stores CRC32C in-block).
    hash: u64,
}
impl Place {
    const SIZE_V12: usize = 24;
    #[cfg(test)]
    fn bytes_v12(&self, key_end: u32) -> [u8; Self::SIZE_V12] {
        let mut b = [0; Self::SIZE_V12];
        b[..8].copy_from_slice(&self.at.to_le_bytes());
        b[8..12].copy_from_slice(&self.len.to_le_bytes());
        b[12..16].copy_from_slice(&key_end.to_le_bytes());
        b[16..].copy_from_slice(&self.hash.to_le_bytes());
        b
    }
}

/// What a run keeps in memory: compact block places + separator keys (`index`),
/// the Bloom filter (`filter`, moved directly from `Builder` without copying), and `last`.
struct Meta {
    index: Big,
    filter: Big,
    last: Box<[u8]>,
    blocks: usize,
    /// Byte offset where `meta` begins in the file (exact end of data blocks).
    data_end: u64,
    /// Start of the separator keys region inside `index`.
    keys_start: usize,
    format: Format,
}
impl Meta {
    #[inline]
    fn key_end_at(&self, i: usize) -> usize {
        match self.format {
            Format::V1 | Format::V2 => get_u32(&self.index, i * Place::SIZE_V12 + 12) as usize,
            Format::V3Uniform => get_u32(&self.index, i * 4) as usize,
            Format::V3Var => get_u32(&self.index, i * 8 + 4) as usize,
        }
    }
    #[inline]
    fn place(&self, i: usize) -> Place {
        match self.format {
            Format::V1 | Format::V2 => {
                let b = &self.index[i * Place::SIZE_V12..][..Place::SIZE_V12];
                Place { at: get_u64(b, 0), len: get_u32(b, 8), hash: get_u64(b, 16) }
            }
            Format::V3Uniform => Place {
                at: (i as u64) * BLOCK as u64,
                len: BLOCK as u32,
                hash: 0,
            },
            Format::V3Var => {
                let at = (get_u32(&self.index, i * 8) as u64) * BLOCK as u64;
                let next_at = if i + 1 < self.blocks {
                    (get_u32(&self.index, (i + 1) * 8) as u64) * BLOCK as u64
                } else {
                    self.data_end
                };
                Place {
                    at,
                    len: (next_at - at) as u32,
                    hash: 0,
                }
            }
        }
    }
    #[inline]
    fn key(&self, i: usize) -> &[u8] {
        let from = if i == 0 { 0 } else { self.key_end_at(i - 1) };
        &self.index[self.keys_start..][from..self.key_end_at(i)]
    }
    #[inline]
    fn filter(&self) -> &[u8] {
        &self.filter
    }
    #[inline]
    fn last(&self) -> &[u8] {
        &self.last
    }
    fn memory(&self) -> usize {
        self.index.len() + self.filter.len() + self.last.len()
    }
    /// The only block that can hold `key`.
    #[inline]
    fn find(&self, key: &[u8]) -> Option<usize> {
        let (mut a, mut b) = (0, self.blocks);
        while a < b {
            let m = (a + b) / 2;
            if self.key(m) <= key { a = m + 1 } else { b = m }
        }
        a.checked_sub(1)
    }
}

// ------------------------------------------------------------------ runs

struct Run {
    id: u64,
    file: File,
    path: PathBuf,
    /// Hash of the footer.
    digest: Digest,
    meta: Meta,
    entries: u64,
    bytes: u64,
    format: Format,
    /// No manifest names it any more: remove the file with the last reader.
    dead: AtomicBool,
}
impl Drop for Run {
    fn drop(&mut self) {
        if *self.dead.get_mut() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// The entry at `*at`, which is moved past it.
#[inline]
fn entry<'a>(b: &'a [u8], at: &mut usize) -> io::Result<(&'a [u8], Option<&'a [u8]>)> {
    let head = b.get(*at..*at + 8).ok_or_else(|| bad("a block ends early"))?;
    let (k, v) = (get_u32(head, 0) as usize, get_u32(head, 4));
    let vl = if v == GONE { 0 } else { v as usize };
    let body = b.get(*at + 8..*at + 8 + k + vl).ok_or_else(|| bad("an entry is too long"))?;
    *at += 8 + k + vl;
    Ok((&body[..k], (v != GONE).then_some(&body[k..])))
}

/// Where to go on after the entry that ends at `at` (v2 blocks).
#[inline]
fn after_padding(b: &[u8], at: usize) -> usize {
    let next = at.next_multiple_of(BLOCK);
    if next - at < 8 || get_u32(b, at) == GONE { next } else { at }
}

/// Parse and validate a v3 block's trailer, returning `(entries_end, restarts_start, num_restarts)`.
#[inline]
fn v3_trailer(b: &[u8]) -> io::Result<(usize, usize, usize)> {
    let n = b.len();
    if n < V3_FIXED_TRAILER + 2 {
        return Err(bad("a v3 block is too short"));
    }
    let entries_end = get_u32(b, n - V3_FIXED_TRAILER) as usize;
    let num_restarts = get_u16(b, n - 10) as usize;
    let restarts_start = n
        .checked_sub(V3_FIXED_TRAILER + num_restarts * 2)
        .ok_or_else(|| bad("a v3 block has invalid restart count"))?;
    if num_restarts == 0 || entries_end > restarts_start {
        return Err(bad("a v3 block trailer is out of bounds"));
    }
    Ok((entries_end, restarts_start, num_restarts))
}

/// Binary-search restart points inside a verified v3 block, then scan at most `RESTART_INTERVAL - 1` entries.
#[inline]
fn find_in_v3_block(b: &[u8], key: &[u8], out: &mut Vec<u8>) -> io::Result<Found> {
    let (entries_end, restarts_start, num_restarts) = v3_trailer(b)?;
    let restart_at = |i: usize| -> usize { get_u16(b, restarts_start + i * 2) as usize };

    let (mut lo, mut hi) = (0usize, num_restarts);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let off = restart_at(mid);
        if off + 8 > entries_end {
            return Err(bad("a v3 restart offset is out of bounds"));
        }
        let klen = get_u32(b, off) as usize;
        let k = b.get(off + 8..off + 8 + klen).ok_or_else(|| bad("a v3 restart key is truncated"))?;
        match k.cmp(key) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                let v = get_u32(b, off + 4);
                out.clear();
                if v == GONE {
                    return Ok(Found::Buried);
                }
                let vl = v as usize;
                let val = b.get(off + 8 + klen..off + 8 + klen + vl).ok_or_else(|| bad("a v3 value is truncated"))?;
                out.extend_from_slice(val);
                return Ok(Found::Live);
            }
        }
    }
    let Some(r) = lo.checked_sub(1) else {
        return Ok(Found::Absent);
    };
    let mut at = restart_at(r);
    let limit = if r + 1 < num_restarts {
        restart_at(r + 1).min(entries_end)
    } else {
        entries_end
    };
    // Skip the restart entry itself: binary search already proved its key < `key`.
    let rk = get_u32(b, at) as usize;
    let rv = get_u32(b, at + 4);
    at += 8 + rk + if rv == GONE { 0 } else { rv as usize };
    let entries = &b[..entries_end];
    while at < limit {
        let (k, v) = entry(entries, &mut at)?;
        match k.cmp(key) {
            std::cmp::Ordering::Less => continue,
            std::cmp::Ordering::Greater => return Ok(Found::Absent),
            std::cmp::Ordering::Equal => {
                out.clear();
                return Ok(match v {
                    Some(v) => {
                        out.extend_from_slice(v);
                        Found::Live
                    }
                    None => Found::Buried,
                });
            }
        }
    }
    Ok(Found::Absent)
}

/// Linear scan inside a verified v1 or v2 block.
fn find_in_v12_block(b: &[u8], padded: bool, key: &[u8], out: &mut Vec<u8>) -> io::Result<Found> {
    let mut at = 0;
    while at < b.len() {
        let (k, v) = entry(b, &mut at)?;
        if k < key {
            if padded {
                at = after_padding(b, at);
            }
            continue;
        }
        if k > key {
            break;
        }
        out.clear();
        return Ok(match v {
            Some(v) => {
                out.extend_from_slice(v);
                Found::Live
            }
            None => Found::Buried,
        });
    }
    Ok(Found::Absent)
}

impl Run {
    fn path(dir: &Path, id: u64) -> PathBuf {
        dir.join(format!("{id:016x}.run"))
    }
    fn open(dir: &Path, id: u64, digest: Digest) -> io::Result<Self> {
        let path = Self::path(dir, id);
        let file = File::open(&path)?;
        let bytes = file.metadata()?.len();
        let mut foot = [0; FOOTER];
        file.read_exact_at(&mut foot, bytes.checked_sub(FOOTER as u64).ok_or_else(|| bad("a run is too short"))?)?;
        if *blake3::hash(&foot).as_bytes() != digest {
            return Err(bad("a run has the wrong footer"));
        }
        let magic = &foot[..8];
        let [at, raw_blocks, keys, words, entries] = [1, 2, 3, 4, 5].map(|i| get_u64(&foot, i * 8));
        let (format, blocks, keys_start) = if magic == MAGIC_3 {
            let uniform = raw_blocks & FLAG_UNIFORM_4K != 0;
            let blocks = (raw_blocks & !FLAG_UNIFORM_4K) as usize;
            let format = if uniform { Format::V3Uniform } else { Format::V3Var };
            let stride = if uniform { 4 } else { 8 };
            if uniform && at != (blocks as u64).saturating_mul(BLOCK as u64)
                || !uniform && !at.is_multiple_of(BLOCK as u64)
            {
                return Err(bad("a v3 run has inconsistent block geometry"));
            }
            (format, blocks, blocks.checked_mul(stride).ok_or_else(|| bad("block count overflow"))?)
        } else if magic == MAGIC_2 {
            let blocks = raw_blocks as usize;
            (Format::V2, blocks, blocks.checked_mul(Place::SIZE_V12).ok_or_else(|| bad("block count overflow"))?)
        } else if magic == MAGIC_1 {
            let blocks = raw_blocks as usize;
            (Format::V1, blocks, blocks.checked_mul(Place::SIZE_V12).ok_or_else(|| bad("block count overflow"))?)
        } else {
            return Err(bad("a run has the wrong footer"));
        };
        let meta_len = bytes
            .checked_sub(FOOTER as u64)
            .and_then(|end| end.checked_sub(at))
            .ok_or_else(|| bad("a run footer offset is out of bounds"))? as usize;
        let index_len = keys_start.checked_add(keys as usize).ok_or_else(|| bad("index overflow"))?;
        let filter_len = (words as usize).checked_mul(32).ok_or_else(|| bad("filter overflow"))?;
        let last_len = meta_len
            .checked_sub(index_len)
            .and_then(|r| r.checked_sub(filter_len))
            .ok_or_else(|| bad("the index of a run is wrong"))?;
        let mut index = Big::zeroed(index_len);
        let mut filter = Big::zeroed(filter_len);
        let mut last = vec![0u8; last_len].into_boxed_slice();
        file.read_exact_at(&mut index, at)?;
        file.read_exact_at(&mut filter, at + index_len as u64)?;
        file.read_exact_at(&mut last, at + (index_len + filter_len) as u64)?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(&index);
        hasher.update(&filter);
        hasher.update(&last);
        if hasher.finalize().as_bytes()[..] != foot[48..] {
            return Err(bad("the index of a run is wrong"));
        }
        // SAFETY: only a hint. Whoever reads on asks for more himself.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        let meta = Meta { index, filter, last, blocks, data_end: at, keys_start, format };
        Ok(Self { id, file, path, digest, meta, entries, bytes, format, dead: AtomicBool::new(false) })
    }
    #[inline]
    fn verify_block(&self, p: Place, b: &[u8]) -> io::Result<()> {
        if self.format.is_v3() {
            if b.len() < V3_FIXED_TRAILER + 2 {
                return Err(bad(&format!("a block of {} is truncated", self.path.display())));
            }
            let stored = get_u64(b, b.len() - 8);
            if block_checksum64(&b[..b.len() - 8], p.at) != stored {
                return Err(bad(&format!("a block of {} is wrong", self.path.display())));
            }
        } else if short_hash(b) != p.hash {
            return Err(bad(&format!("a block of {} is wrong", self.path.display())));
        }
        Ok(())
    }
    /// Read blocks `from..to`, which are neighbours, and check them.
    fn read(&self, from: usize, to: usize, buf: &mut Big) -> io::Result<()> {
        let (at, last) = (self.meta.place(from).at, self.meta.place(to - 1));
        buf.clear();
        buf.set_len((last.at + last.len as u64 - at) as usize);
        self.file.read_exact_at(buf, at)?;
        for i in from..to {
            let p = self.meta.place(i);
            let slice = &buf[(p.at - at) as usize..][..p.len as usize];
            self.verify_block(p, slice)?;
        }
        Ok(())
    }
    #[inline]
    fn find_in_block(&self, b: &[u8], key: &[u8], out: &mut Vec<u8>) -> io::Result<Found> {
        if self.format.is_v3() {
            find_in_v3_block(b, key, out)
        } else {
            find_in_v12_block(b, self.format.is_padded(), key, out)
        }
    }
    #[inline]
    fn block_of(&self, key: &[u8], hash: u64) -> Option<usize> {
        if !Filter::may_have(self.meta.filter(), hash) || key > self.meta.last() {
            return None;
        }
        self.meta.find(key)
    }
    fn memory(&self) -> usize {
        self.meta.memory()
    }
    /// Start reading blocks `from..to`, which will be needed.
    fn hint(&self, from: usize, to: usize) {
        let (a, b) = (self.meta.place(from), self.meta.place(to - 1));
        let len = b.at + b.len as u64 - a.at;
        // SAFETY: no pointers involved.
        unsafe { libc::posix_fadvise(self.file.as_raw_fd(), a.at as i64, len as i64, libc::POSIX_FADV_WILLNEED) };
    }
    /// Advise the kernel to drop already-consumed compaction pages from page cache.
    fn advise_dontneed(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let (a, b) = (self.meta.place(from), self.meta.place(to - 1));
        let len = b.at + b.len as u64 - a.at;
        // SAFETY: no pointers involved.
        unsafe { libc::posix_fadvise(self.file.as_raw_fd(), a.at as i64, len as i64, libc::POSIX_FADV_DONTNEED) };
    }
}

/// Entries in the order of the keys, cut into v3 blocks with restart points and CRC32C trailers.
struct Blocks {
    at_pages: Big<Word32>,
    key_ends: Big<Word32>,
    keys: Big,
    uniform_4k: bool,
    count: usize,
    hashes: Big<u64>,
    /// The last block in it, still open, begins at `block`.
    buf: Big,
    block: usize,
    /// Bytes before `buf`.
    at: u64,
    restarts: Vec<u16>,
    block_entries: usize,
    prev_last: Vec<u8>,
    first: Vec<u8>,
    last: Vec<u8>,
    entries: u64,
}
impl Default for Blocks {
    fn default() -> Self {
        Self {
            at_pages: Big::default(),
            key_ends: Big::default(),
            keys: Big::default(),
            uniform_4k: true,
            count: 0,
            hashes: Big::default(),
            buf: Big::default(),
            block: 0,
            at: 0,
            restarts: Vec::with_capacity(16),
            block_entries: 0,
            prev_last: Vec::new(),
            first: Vec::new(),
            last: Vec::new(),
            entries: 0,
        }
    }
}
impl Blocks {
    fn add(&mut self, key: &[u8], value: Option<&[u8]>) -> io::Result<()> {
        debug_assert!(self.entries == 0 || key > self.last.as_slice(), "entries out of order");
        let size = 8 + key.len() + value.map_or(0, <[u8]>::len);
        let cur_entries_bytes = self.buf.len() - self.block;
        let next_restarts = self.restarts.len() + usize::from(self.block_entries.is_multiple_of(RESTART_INTERVAL));
        let trailer = next_restarts * 2 + V3_FIXED_TRAILER;
        if cur_entries_bytes > 0 && cur_entries_bytes + size + trailer > BLOCK {
            self.end()?;
        }
        if self.buf.len() == self.block {
            self.first.clear();
            self.first.extend_from_slice(key);
            self.restarts.clear();
            self.block_entries = 0;
        }
        if self.block_entries.is_multiple_of(RESTART_INTERVAL) {
            let off = self.buf.len() - self.block;
            debug_assert!(off <= u16::MAX as usize);
            self.restarts.push(off as u16);
        }
        self.buf.extend_from_slice(&(key.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(&value.map_or(GONE, |v| v.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(key);
        self.buf.extend_from_slice(value.unwrap_or(&[]));
        self.block_entries += 1;
        self.hashes.push(hash_key_64(key));
        self.entries += 1;
        self.last.clear();
        self.last.extend_from_slice(key);
        Ok(())
    }
    /// End the open block, writing its restart array and offset-bound CRC32C trailer.
    fn end(&mut self) -> io::Result<()> {
        let entries_end = self.buf.len() - self.block;
        if entries_end == 0 {
            return Ok(());
        }
        let sep = if self.count == 0 {
            &self.first[..]
        } else {
            shortest_sep(&self.prev_last, &self.first)
        };
        self.keys.extend_from_slice(sep);
        let ke = key_end(self.keys.len())?;
        let at = self.at + self.block as u64;
        let at_page = u32::try_from(at / BLOCK as u64)
            .map_err(|_| io::Error::other("a run exceeds 16 TiB"))?;
        let num_restarts = self.restarts.len();
        let trailer = num_restarts * 2 + V3_FIXED_TRAILER;
        let total = (entries_end + trailer).next_multiple_of(BLOCK);
        if total != BLOCK {
            self.uniform_4k = false;
        }
        let pad = total - entries_end - trailer;
        static FF: [u8; BLOCK] = [0xff; BLOCK];
        self.buf.extend_from_slice(&FF[..pad]);
        for &r in &self.restarts {
            self.buf.extend_from_slice(&r.to_le_bytes());
        }
        self.buf.extend_from_slice(&(entries_end as u32).to_le_bytes());
        self.buf.extend_from_slice(&(num_restarts as u16).to_le_bytes());
        let cksum = block_checksum64(&self.buf[self.block..], at);
        self.buf.extend_from_slice(&cksum.to_le_bytes());
        debug_assert_eq!(self.buf.len() - self.block, total);

        self.at_pages.push(Word32(at_page));
        self.key_ends.push(Word32(ke));
        self.prev_last.clear();
        self.prev_last.extend_from_slice(&self.last);
        self.restarts.clear();
        self.block_entries = 0;
        self.count += 1;
        self.block = self.buf.len();
        Ok(())
    }
}
fn key_end(n: usize) -> io::Result<u32> {
    u32::try_from(n).map_err(|_| io::Error::other("the index of a run is too large"))
}

/// Writes blocks to a file, on a thread of its own and past the page cache. Through it, the
/// mergers would fill it with what is not on disk yet, and then the kernel makes everybody
/// who writes sleep, for up to 0.2 seconds: also the drain that all writers wait for.
struct Writer {
    queue: Option<SyncSender<Big>>,
    thread: Option<JoinHandle<io::Result<()>>>,
}
impl Writer {
    fn new(file: File) -> io::Result<Self> {
        let (queue, blocks) = sync_channel::<Big>(4);
        let run = move || {
            // SAFETY: no pointers involved.
            let direct = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) } & libc::O_DIRECT != 0;
            let (mut at, mut begun, mut prev_begun) = (0usize, 0usize, 0usize);
            for b in blocks {
                file.write_all_at(&b, at as u64)?;
                at += b.len();
                if !direct && at - begun >= SYNC_EVERY {
                    // Start writing the new window, and wait only for the immediately preceding window.
                    start_writing(&file, begun as i64, (at - begun) as i64, false)?;
                    if begun > prev_begun {
                        start_writing(&file, prev_begun as i64, (begun - prev_begun) as i64, true)?;
                    }
                    prev_begun = begun;
                    begun = at;
                }
            }
            Ok(())
        };
        let thread = std::thread::Builder::new().name("kiban-write".into()).spawn(run)?;
        Ok(Self { queue: Some(queue), thread: Some(thread) })
    }
    /// Write whole blocks, after those before.
    fn write(&mut self, b: Big) -> io::Result<()> {
        debug_assert!(b.len().is_multiple_of(BLOCK));
        match self.queue.as_ref().expect("not finished").send(b) {
            Ok(()) => Ok(()),
            // It has ended early, and knows why.
            Err(_) => self.finish(),
        }
    }
    /// Wait until all is written, which is not yet durable.
    fn finish(&mut self) -> io::Result<()> {
        self.queue = None;
        let end = self.thread.take().map(|t| t.join().expect("no panic in here"));
        end.unwrap_or_else(|| Err(io::Error::other("a run could not be written")))
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        self.queue = None;
        // The file may be deleted next, and its number used again.
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Writes a run.
struct Builder<'a> {
    dir: &'a Path,
    id: u64,
    out: Writer,
    filter: Big,
    blocks: Blocks,
}
impl<'a> Builder<'a> {
    /// `most` is a limit for the number of entries.
    fn new(dir: &'a Path, id: u64, most: usize) -> io::Result<Self> {
        // On btrfs without copy-on-write, and so without its checksums: blocks have their own.
        let file = kiban_pocket::log::create(&Run::path(dir, id), true, true)?;
        Ok(Self { dir, id, out: Writer::new(file)?, filter: Big::zeroed(Filter::size(most)), blocks: Blocks::default() })
    }
    fn add(&mut self, key: &[u8], value: Option<&[u8]>) -> io::Result<()> {
        self.blocks.add(key, value)?;
        if self.blocks.block >= 1 << 20 { self.flush() } else { Ok(()) }
    }
    /// Add blocks that begin at 0, and with a later key than there is.
    fn append(&mut self, mut new: Blocks) -> io::Result<()> {
        self.flush()?;
        if new.count == 0 {
            return Ok(());
        }
        let b = &mut self.blocks;
        debug_assert!(b.buf.is_empty() && new.at == 0 && new.block == new.buf.len());
        let base_at = b.at;
        let base_page = u32::try_from(base_at / BLOCK as u64)
            .map_err(|_| io::Error::other("a run exceeds 16 TiB"))?;
        let base_keys = b.keys.len();

        // Adjust offset-bound 64-bit checksum trailers in place when appending at non-zero offset.
        if base_at != 0 {
            for i in 0..new.count {
                let start = (new.at_pages[i].0 as usize) * BLOCK;
                let end = if i + 1 < new.count {
                    (new.at_pages[i + 1].0 as usize) * BLOCK
                } else {
                    new.block
                };
                let old_at = start as u64;
                let new_at = base_at + old_at;
                let cksum_at = end - 8;
                let fixed = get_u64(&new.buf, cksum_at) ^ mix_offset_64(old_at) ^ mix_offset_64(new_at);
                new.buf[cksum_at..end].copy_from_slice(&fixed.to_le_bytes());
            }
        }

        b.at_pages.reserve(new.count);
        for p in new.at_pages.iter() {
            b.at_pages.push(Word32(
                p.0.checked_add(base_page).ok_or_else(|| io::Error::other("a run exceeds 16 TiB"))?,
            ));
        }
        b.key_ends.reserve(new.count);
        for ke in new.key_ends.iter() {
            b.key_ends.push(Word32(key_end(base_keys + ke.0 as usize)?));
        }
        b.uniform_4k &= new.uniform_4k;
        b.count += new.count;
        b.keys.extend_from_slice(&new.keys);
        b.prev_last = new.prev_last;
        (b.block, b.buf, b.hashes, b.last) = (new.block, new.buf, new.hashes, new.last);
        b.entries += new.entries;
        self.flush()
    }
    /// Write all blocks that have ended.
    fn flush(&mut self) -> io::Result<()> {
        let b = &mut self.blocks;
        b.hashes.iter().for_each(|h| Filter::add(&mut self.filter, *h));
        b.hashes.clear();
        if b.block > 0 {
            let mut rest = Big::default();
            rest.extend_from_slice(&b.buf[b.block..]);
            let mut full = std::mem::replace(&mut b.buf, rest);
            full.set_len(b.block);
            b.at += b.block as u64;
            b.block = 0;
            self.out.write(full)?;
        }
        Ok(())
    }
    /// The run, durable but for its name in the directory. `None` if it has no entries.
    fn finish(mut self) -> io::Result<Option<Run>> {
        self.blocks.end()?;
        self.flush()?;
        self.out.finish()?;
        let path = Run::path(self.dir, self.id);
        if self.blocks.entries == 0 {
            fs::remove_file(&path)?;
            return Ok(None);
        }
        let uniform = self.blocks.uniform_4k;
        let blocks = self.blocks.count;
        let data_end = self.blocks.at;
        let entries = self.blocks.entries;
        let format = if uniform { Format::V3Uniform } else { Format::V3Var };
        let places_len = blocks * if uniform { 4 } else { 8 };
        let keys_len = self.blocks.keys.len();
        let filter_len = self.filter.len();
        let index_len = places_len + keys_len;

        // Pack only places + separator keys into `index` and move `self.filter` directly
        // into `Meta` without copying — avoids doubling the large filter buffer in RAM.
        let mut index = Big::zeroed(index_len);
        if uniform {
            for (i, ke) in self.blocks.key_ends.iter().enumerate() {
                index[i * 4..i * 4 + 4].copy_from_slice(&ke.0.to_le_bytes());
            }
        } else {
            for (i, (ap, ke)) in self.blocks.at_pages.iter().zip(self.blocks.key_ends.iter()).enumerate() {
                let base = i * 8;
                index[base..base + 4].copy_from_slice(&ap.0.to_le_bytes());
                index[base + 4..base + 8].copy_from_slice(&ke.0.to_le_bytes());
            }
        }
        drop(std::mem::take(&mut self.blocks.at_pages));
        drop(std::mem::take(&mut self.blocks.key_ends));

        let keys_start = places_len;
        index[keys_start..].copy_from_slice(&self.blocks.keys);
        drop(std::mem::take(&mut self.blocks.keys));
        let filter = std::mem::take(&mut self.filter);
        let last = std::mem::take(&mut self.blocks.last).into_boxed_slice();
        let meta_len = index_len + filter_len + last.len();

        let mut hasher = blake3::Hasher::new();
        hasher.update(&index);
        hasher.update(&filter);
        hasher.update(&last);

        let mut foot = [0u8; FOOTER];
        foot[..8].copy_from_slice(MAGIC_3);
        let raw_blocks = (blocks as u64) | if uniform { FLAG_UNIFORM_4K } else { 0 };
        let words = (filter_len / 32) as u64;
        for (idx, val) in [data_end, raw_blocks, keys_len as u64, words, entries].into_iter().enumerate() {
            let off = (idx + 1) * 8;
            foot[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }
        foot[48..].copy_from_slice(hasher.finalize().as_bytes());
        let digest = *blake3::hash(&foot).as_bytes();

        // Write metadata and footer, sync durably (including directory entry outside `next` lock),
        // then reuse `index` and `filter` directly without re-reading.
        let bytes = data_end + meta_len as u64 + FOOTER as u64;
        {
            let file = File::options().write(true).open(&path)?;
            file.write_all_at(&index, data_end)?;
            file.write_all_at(&filter, data_end + index_len as u64)?;
            file.write_all_at(&last, data_end + (index_len + filter_len) as u64)?;
            file.write_all_at(&foot, data_end + meta_len as u64)?;
            file.sync_all()?;
        }
        sync_dir(self.dir)?;
        let file = File::open(&path)?;
        // SAFETY: only a hint.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        let meta = Meta { index, filter, last, blocks, data_end, keys_start, format };
        Ok(Some(Run { id: self.id, file, path, digest, meta, entries, bytes, format, dead: AtomicBool::new(false) }))
    }
}

/// Reads a run from some key on, in ever larger pieces.
struct Reader {
    run: Arc<Run>,
    buf: Big,
    at: usize,
    /// End of valid entries for the current block inside `buf`.
    block_end: usize,
    /// Current block index inside `buf`, and the range `buf_from..buf_to` currently loaded.
    buf_from: usize,
    buf_block: usize,
    buf_to: usize,
    buf_base_at: u64,
    /// The next block to read, and how many at once.
    block: usize,
    ahead: usize,
    /// Drop consumed blocks from Linux page cache (used by background compactions).
    advise_dontneed: bool,
    /// The current entry: its place in `buf`, and where the value begins; `None` at the end.
    key: Option<std::ops::Range<usize>>,
    value: Option<std::ops::Range<usize>>,
}
impl Reader {
    fn new(run: Arc<Run>, start: &[u8], ahead: usize, advise_dontneed: bool) -> io::Result<Self> {
        let block = run.meta.find(start).unwrap_or(0);
        let mut r = Self {
            run,
            buf: Big::default(),
            at: 0,
            block_end: 0,
            buf_from: block,
            buf_block: block,
            buf_to: block,
            buf_base_at: 0,
            block,
            ahead,
            advise_dontneed,
            key: None,
            value: None,
        };
        if !start.is_empty() && r.run.format.is_v3() {
            r.seek_v3(start)?;
        } else {
            r.next()?;
            while r.key().is_some_and(|k| k < start) {
                r.next()?;
            }
        }
        Ok(r)
    }
    /// Position a v3 reader near `start` using restart-point binary search in its first block.
    fn seek_v3(&mut self, start: &[u8]) -> io::Result<()> {
        if !self.load_next_block()? {
            self.key = None;
            return Ok(());
        }
        let p = self.run.meta.place(self.buf_block);
        let block_start = (p.at - self.buf_base_at) as usize;
        let block_slice = &self.buf[block_start..block_start + p.len as usize];
        let (entries_end, restarts_start, num_restarts) = v3_trailer(block_slice)?;
        let restart_at = |i: usize| -> usize { get_u16(block_slice, restarts_start + i * 2) as usize };
        let (mut lo, mut hi) = (0usize, num_restarts);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let off = restart_at(mid);
            if off + 8 > entries_end {
                return Err(bad("a v3 restart offset is out of bounds"));
            }
            let klen = get_u32(block_slice, off) as usize;
            let k = block_slice
                .get(off + 8..off + 8 + klen)
                .ok_or_else(|| bad("a v3 restart key is truncated"))?;
            if k < start { lo = mid + 1 } else { hi = mid }
        }
        self.at = block_start + restart_at(lo.saturating_sub(1));
        self.next()?;
        while self.key().is_some_and(|k| k < start) {
            self.next()?;
        }
        Ok(())
    }
    fn load_next_block(&mut self) -> io::Result<bool> {
        if self.buf_block >= self.buf_to {
            if self.advise_dontneed && self.buf_from < self.buf_to {
                self.run.advise_dontneed(self.buf_from, self.buf_to);
            }
            let to = (self.block + self.ahead).min(self.run.meta.blocks);
            if self.block == to {
                return Ok(false);
            }
            self.run.read(self.block, to, &mut self.buf)?;
            self.buf_from = self.block;
            self.buf_block = self.block;
            self.buf_to = to;
            self.buf_base_at = self.run.meta.place(self.block).at;
            self.block = to;
            self.ahead = (self.ahead * 2).min(64);
        }
        let p = self.run.meta.place(self.buf_block);
        let start = (p.at - self.buf_base_at) as usize;
        self.at = start;
        self.block_end = if self.run.format.is_v3() {
            let (entries_end, _, _) = v3_trailer(&self.buf[start..start + p.len as usize])?;
            start + entries_end
        } else {
            start + p.len as usize
        };
        Ok(true)
    }
    fn key(&self) -> Option<&[u8]> {
        self.key.clone().map(|k| &self.buf[k])
    }
    fn value(&self) -> Option<&[u8]> {
        self.value.clone().map(|v| &self.buf[v])
    }
    fn next(&mut self) -> io::Result<()> {
        if self.run.format == Format::V2 && self.at < self.block_end {
            self.at = after_padding(&self.buf, self.at);
        }
        while self.at >= self.block_end {
            if self.buf_block < self.buf_to && self.block_end > 0 {
                self.buf_block += 1;
            }
            if !self.load_next_block()? {
                self.key = None;
                return Ok(());
            }
        }
        let from = self.at + 8;
        let (k, v) = entry(&self.buf[..self.block_end], &mut self.at)?;
        self.key = Some(from..from + k.len());
        self.value = v.map(|v| from + k.len()..from + k.len() + v.len());
        Ok(())
    }
}
impl Drop for Reader {
    fn drop(&mut self) {
        if self.advise_dontneed && self.buf_from < self.buf_to {
            self.run.advise_dontneed(self.buf_from, self.buf_to);
        }
    }
}

/// Several runs as one. The newest come first.
struct Merged(Vec<Reader>);
impl Merged {
    fn new(runs: &[Arc<Run>], start: &[u8], advise_dontneed: bool, ahead: impl Fn(&Run) -> usize) -> io::Result<Self> {
        let inside = runs.iter().filter(|r| r.meta.last() >= start);
        Ok(Self(
            inside
                .map(|r| Reader::new(r.clone(), start, ahead(r), advise_dontneed))
                .collect::<io::Result<_>>()?,
        ))
    }
    /// Hand the next key and its newest value to `f`; `None` at the end.
    fn next<R>(&mut self, f: impl FnOnce(&[u8], Option<&[u8]>) -> R) -> io::Result<Option<R>> {
        let mut first: Option<usize> = None;
        for (i, r) in self.0.iter().enumerate() {
            if let Some(k) = r.key()
                && first.is_none_or(|j| k < self.0[j].key().unwrap())
            {
                first = Some(i);
            }
        }
        let Some(i) = first else { return Ok(None) };
        let (older, rest) = (i + 1, &self.0[i]);
        let out = f(rest.key().unwrap(), rest.value());
        let (a, b) = self.0.split_at_mut(older);
        for r in b.iter_mut().filter(|r| r.key() == a[i].key()) {
            r.next()?;
        }
        a[i].next()?;
        Ok(Some(out))
    }
}

// ------------------------------------------------------------------ tier

/// Entry number `at`, by the first bytes of its key.
#[derive(Clone, Copy)]
#[repr(C)]
struct Rank {
    first: u64,
    at: u64,
}
// SAFETY: integers without padding.
unsafe impl Plain for Rank {}

/// Newest first.
type Runs = Vec<Arc<Run>>;

fn encode_manifest(next: u64, runs: &[Arc<Run>]) -> Vec<u8> {
    let mut m = Vec::new();
    m.extend_from_slice(&next.to_le_bytes());
    for r in runs {
        m.extend_from_slice(&r.id.to_le_bytes());
        m.extend_from_slice(&r.digest);
    }
    let h = blake3::hash(&m);
    m.extend_from_slice(h.as_bytes());
    m
}

/// State of the cold tier on disk.
#[derive(Clone, Copy, Debug, Default)]
pub struct DiskStats {
    pub runs: usize,
    /// Entries in all runs: a key can be in several, and deleted ones count.
    pub entries: u64,
    pub bytes: u64,
    /// Memory for indexes and filters.
    pub memory_bytes: u64,
}

struct Shared {
    dir: PathBuf,
    runs: RunsCell,
    cache: BlockCache,
    /// Number of the next run. Locked while the list changes.
    next: Mutex<u64>,
    /// Runs being merged. Lock `next` first.
    busy: Mutex<Vec<u64>>,
    /// Large merges under way.
    large: AtomicUsize,
    /// Wakes the mergers, and those who wait for it.
    changed: Condvar,
    stop: AtomicBool,
    error: Mutex<Option<String>>,
}
pub(super) struct Disk {
    s: Arc<Shared>,
    mergers: Vec<JoinHandle<()>>,
}
impl Drop for Disk {
    fn drop(&mut self) {
        {
            let _g = self.s.next.lock();
            self.s.stop.store(true, Release);
            self.s.changed.notify_all();
        }
        for t in self.mergers.drain(..) {
            let _ = t.join();
        }
    }
}

const MANIFEST: &str = "MANIFEST";

impl Shared {
    fn runs(&self) -> Arc<Runs> {
        self.runs.snapshot()
    }
    fn number(&self) -> u64 {
        let mut n = self.next.lock().unwrap();
        *n += 1;
        *n - 1
    }
    /// Make `new` the list, durably. The caller holds `next`.
    fn install(&self, next: u64, new: Runs) -> io::Result<()> {
        let m = encode_manifest(next, &new);
        let tmp = self.dir.join("MANIFEST.new");
        let mut f = File::create(&tmp)?;
        f.write_all(&m)?;
        f.sync_all()?;
        // Each new run's directory entry was already synced in `Builder::finish`.
        fs::rename(&tmp, self.dir.join(MANIFEST))?;
        sync_dir(&self.dir)?;
        let old = self.runs.swap(new);
        let now = self.runs();
        for r in old.iter().filter(|r| !now.iter().any(|n| n.id == r.id)) {
            r.dead.store(true, Release);
        }
        drop(old);
        self.runs.reclaim();
        self.changed.notify_all();
        Ok(())
    }

    /// Which neighbours to merge next, of runs that are not `busy`.
    fn pick(runs: &Runs, busy: &[u64]) -> Option<std::ops::Range<usize>> {
        let free = |i: usize| !busy.contains(&runs[i].id);
        for from in (0..runs.len()).filter(|&i| free(i)) {
            // As long as the next older one is no larger than all of these together, it
            // costs little to have it join them.
            let (mut to, mut sum) = (from + 1, runs[from].bytes);
            while to < runs.len() && free(to) && runs[to].bytes <= sum {
                sum += runs[to].bytes;
                to += 1;
            }
            // The oldest run is most of the data; with half as much again on top, half of
            // that may be out of date.
            if to - from >= FEW || to == runs.len() && to - from > 1 {
                return Some(from..to);
            }
        }
        (runs.len() > MANY).then(|| (0..=runs.len() - FEW).find(|&i| (i..i + FEW).all(free)).map(|i| i..i + FEW))?
    }
    fn merge(&self, picked: &[Arc<Run>], oldest: bool) -> io::Result<()> {
        let most = picked.iter().map(|r| r.entries as usize).sum();
        let mut out = Builder::new(&self.dir, self.number(), most)?;
        let mut all = Merged::new(picked, &[], true, |_| 64)?;
        // What a deleted key hides is among these runs, or there is something older.
        while let Some(r) = all.next(|k, v| if oldest && v.is_none() { Ok(()) } else { out.add(k, v) })? {
            r?;
            if self.stop.load(Relaxed) {
                // The next open removes the file.
                return Ok(());
            }
        }
        drop(all);
        let new = out.finish()?;
        let next = self.next.lock().unwrap();
        // The list may have changed in the meantime, but not between these.
        let mut list = Runs::clone(&self.runs());
        let at = list.iter().position(|r| r.id == picked[0].id).expect("only who merges a run removes it");
        list.splice(at..at + picked.len(), new.map(Arc::new));
        self.install(*next, list)
    }
    fn keep_merged(&self) {
        struct Gone<'a>(&'a Shared);
        impl Drop for Gone<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    // Or drains would wait for ever.
                    *self.0.error.lock().unwrap_or_else(|e| e.into_inner()) = Some("the merger panicked".into());
                    self.0.changed.notify_all();
                }
            }
        }
        let _gone = Gone(self);
        while !self.stop.load(Acquire) {
            self.runs.reclaim();
            let g = self.next.lock().unwrap();
            let (runs, mut busy) = (self.runs(), self.busy.lock().unwrap());
            let size = |p: &std::ops::Range<usize>| runs[p.clone()].iter().map(|r| r.bytes).sum::<u64>();
            // Allow at most one large (>256 MiB) merge at a time so two giant merges
            // never double peak metadata RSS or saturate NVMe against drains/WAL.
            let spare = self.large.load(Relaxed) == 0;
            let Some(p) = Self::pick(&runs, &busy).filter(|p| spare || size(p) <= LARGE) else {
                drop(busy);
                if !self.stop.load(Acquire) {
                    drop(self.changed.wait(g).unwrap());
                }
                continue;
            };
            let picked = &runs[p.clone()];
            busy.extend(picked.iter().map(|r| r.id));
            let large = (size(&p) > LARGE) as usize;
            self.large.fetch_add(large, Relaxed);
            drop((g, busy));
            let r = self.merge(picked, p.end == runs.len());
            let failed = r.is_err();
            {
                let _g = self.next.lock().unwrap();
                self.busy.lock().unwrap().retain(|id| !picked.iter().any(|r| r.id == *id));
                self.large.fetch_sub(large, Relaxed);
                *self.error.lock().unwrap() = r.err().map(|e| e.to_string());
                self.changed.notify_all();
            }
            if failed {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

impl Disk {
    #[cfg(test)]
    pub fn open(dir: &Path) -> io::Result<Self> {
        Self::open_with_cache(dir, DEFAULT_CACHE_BYTES)
    }

    pub fn open_with_cache(dir: &Path, cache_bytes: usize) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        if let Some(parent) = dir.parent() {
            sync_dir(parent)?;
        }
        let (mut next, mut runs) = (1, Runs::new());
        let manifest_path = dir.join(MANIFEST);
        match fs::read(&manifest_path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                // Runs without a manifest are either damage or an old crash before the first
                // install. New stores write an empty manifest on open, so refuse here to avoid
                // treating committed runs as leftovers and deleting them.
                let has_runs = fs::read_dir(dir)?
                    .filter_map(Result::ok)
                    .any(|e| e.file_name().to_string_lossy().ends_with(".run"));
                if has_runs { return Err(bad("the manifest is missing")); }
                let m = encode_manifest(1, &[]);
                let tmp = dir.join("MANIFEST.new");
                let mut f = File::create(&tmp)?;
                f.write_all(&m)?;
                f.sync_all()?;
                drop(f);
                fs::rename(&tmp, &manifest_path)?;
                sync_dir(dir)?;
            }
            Err(e) => return Err(e),
            Ok(m) => {
                let n = m.len().checked_sub(40).filter(|n| n.is_multiple_of(40)).ok_or_else(|| bad("the manifest is too short"))?;
                if blake3::hash(&m[..8 + n]).as_bytes()[..] != m[8 + n..] {
                    return Err(bad("the manifest is wrong"));
                }
                next = get_u64(&m, 0);
                for r in m[8..8 + n].as_chunks::<40>().0 {
                    runs.push(Arc::new(Run::open(dir, get_u64(r, 0), r[8..].try_into().unwrap())?));
                }
            }
        }
        for f in fs::read_dir(dir)? {
            let f = f?;
            let name = f.file_name();
            if name != MANIFEST && !runs.iter().any(|r| r.path.file_name() == Some(&name)) {
                fs::remove_file(f.path())?;
            }
        }
        let s = Arc::new(Shared {
            dir: dir.into(),
            runs: RunsCell::new(runs),
            cache: BlockCache::new(cache_bytes),
            next: Mutex::new(next),
            busy: Mutex::default(),
            large: AtomicUsize::new(0),
            changed: Condvar::new(),
            stop: AtomicBool::new(false),
            error: Mutex::new(None),
        });
        let mut disk = Self { s, mergers: Vec::new() };
        for _ in 0..MERGERS {
            let s = disk.s.clone();
            let t = std::thread::Builder::new().name("kiban-merge".into());
            disk.mergers.push(t.spawn(move || s.keep_merged())?);
        }
        Ok(disk)
    }

    /// Add `entries` (no duplicates, any order), newer than all there is, or older.
    /// Durable on return. Call one at a time.
    pub fn add(&self, entries: &Entries, oldest: bool, written: impl FnOnce()) -> io::Result<()> {
        let mut order = Big::<Rank>::default();
        order.reserve(entries.len());
        for (i, (k, _)) in entries.iter().enumerate() {
            let (mut b, n) = ([0; 8], k.len().min(8));
            b[..n].copy_from_slice(&k[..n]);
            order.push(Rank { first: u64::from_be_bytes(b), at: i as u64 });
        }
        let key = |a: &Rank| entries.get(a.at as usize).0;
        let cmp = |a: &Rank, b: &Rank| a.first.cmp(&b.first).then_with(|| key(a).cmp(key(b)));
        // The entries are all over the memory, which makes this slow for one thread.
        let threads = if entries.len() < 8192 { 1 } else { 4 };
        if threads > 1 {
            let part = entries.len().div_ceil(threads);
            std::thread::scope(|s| order.chunks_mut(part).for_each(|c| drop(s.spawn(|| c.sort_unstable_by(cmp)))));
        }
        // Finds the sorted parts and merges them.
        order.sort_by(cmp);
        let build = |order: &[Rank]| {
            let mut b = Blocks::default();
            for r in order {
                let (k, v) = entries.get(r.at as usize);
                b.add(k, v)?;
            }
            b.end()?;
            Ok::<_, io::Error>(b)
        };
        let mut out = Builder::new(&self.s.dir, self.s.number(), entries.len())?;
        // A few at a time: all of them would be a second copy of everything.
        for some in order.chunks(8192 * threads) {
            let parts: Vec<_> = std::thread::scope(|s| {
                let mut all = some.chunks(8192);
                let mine = all.next().expect("chunks are not empty");
                let others: Vec<_> = all.map(|c| s.spawn(|| build(c))).collect();
                let mine = build(mine);
                let others = others.into_iter().map(|t| t.join().expect("no panic in here"));
                std::iter::once(mine).chain(others).collect()
            });
            for p in parts {
                out.append(p?)?;
            }
        }
        let Some(run) = out.finish()? else { return Ok(()) };
        written();
        let mut next = self.s.next.lock().unwrap();
        while self.s.runs().len() >= MOST {
            if let Some(e) = &*self.s.error.lock().unwrap() {
                return Err(io::Error::other(format!("cannot merge the disk tier: {e}")));
            }
            next = self.s.changed.wait(next).unwrap();
        }
        let mut list = Runs::clone(&self.s.runs());
        list.insert(if oldest { list.len() } else { 0 }, Arc::new(run));
        self.s.install(*next, list)
    }

    /// How far merging is behind: 0 is not at all, and at 1 drains have to wait.
    pub fn behind(&self) -> f64 {
        let n = self.s.runs.with(|r| r.len());
        (n as f64 - 2.0 * MANY as f64).max(0.0) / (MOST - 2 * MANY) as f64
    }

    #[inline]
    fn find_in(
        runs: &Runs,
        cache: &BlockCache,
        key: &[u8],
        hash: u64,
        buf: &mut Big,
        out: &mut Vec<u8>,
    ) -> io::Result<Found> {
        for r in runs.iter() {
            let Some(b) = r.block_of(key, hash) else { continue };
            let ck = BlockKey { run_id: r.id, block: b as u32 };
            if let Some(res) = cache.get_with(ck, |block| r.find_in_block(block, key, out)) {
                let found = res?;
                if found != Found::Absent {
                    return Ok(found);
                }
                continue;
            }
            r.read(b, b + 1, buf)?;
            cache.insert(ck, buf);
            let found = r.find_in_block(buf, key, out)?;
            if found != Found::Absent {
                return Ok(found);
            }
        }
        Ok(Found::Absent)
    }
    /// Value of `key` into `out`.
    pub fn find(&self, key: &[u8], out: &mut Vec<u8>) -> Found {
        thread_local!(static BUF: std::cell::RefCell<Big> = std::cell::RefCell::default());
        let hash = hash_key_64(key);
        BUF.with_borrow_mut(|b| {
            self.s.runs.with(|runs| must(Self::find_in(runs, &self.s.cache, key, hash, b, out)))
        })
    }
    #[cfg(test)]
    fn get(&self, key: &[u8]) -> Option<Vec<u8>> {
        let mut v = Vec::new();
        (self.find(key, &mut v) == Found::Live).then_some(v)
    }
    /// Values of `keys`. The disk is asked for all blocks at once, before the first is used.
    pub fn get_batch(&self, keys: &[&[u8]]) -> Vec<Option<Vec<u8>>> {
        let runs = self.s.runs();
        let hashes: Vec<u64> = keys.iter().map(|k| hash_key_64(k)).collect();
        if keys.len() > 1 {
            for (k, h) in keys.iter().zip(&hashes) {
                if let Some((r, b)) = runs.iter().find_map(|r| Some((r, r.block_of(k, *h)?))) {
                    let ck = BlockKey { run_id: r.id, block: b as u32 };
                    if self.s.cache.get_with(ck, |_| ()).is_none() {
                        r.hint(b, b + 1);
                    }
                }
            }
        }
        let mut buf = Big::default();
        let get = |(k, h): (&&[u8], &u64)| {
            let mut v = Vec::new();
            (must(Self::find_in(&runs, &self.s.cache, k, *h, &mut buf, &mut v)) == Found::Live).then_some(v)
        };
        keys.iter().zip(&hashes).map(get).collect()
    }
    /// The first `most` live pairs, in order, from `start` on and before `end`.
    pub fn range(&self, start: &[u8], end: Option<&[u8]>, most: usize) -> Vec<Pair> {
        let mut out = Vec::new();
        let runs = self.s.runs();
        // Every run will be read. Rather than wait for one after the other, ask for all at
        // once, and for as much of each as its part in the result should be.
        let total: u64 = runs.iter().map(|r| r.entries).sum();
        let part = |r: &Run| (most as u128 * r.meta.blocks as u128 / total.max(1) as u128) as usize;
        let ahead = |r: &Run| (part(r) + 2).min(64);
        if runs.len() > 1 || runs.iter().any(|r| ahead(r) > 2) {
            for r in runs.iter().filter(|r| r.meta.last() >= start) {
                let from = r.meta.find(start).unwrap_or(0);
                r.hint(from, (from + ahead(r)).min(r.meta.blocks));
            }
        }
        let mut all = must(Merged::new(&runs, start, false, ahead));
        while out.len() < most {
            let next = all.next(|k, v| {
                let inside = end.is_none_or(|e| k < e);
                if let (true, Some(v)) = (inside, v) {
                    out.push((k.to_vec(), v.to_vec()));
                }
                inside
            });
            if must(next) != Some(true) {
                break;
            }
        }
        out
    }
    /// Every live pair.
    pub fn each(&self, mut f: impl FnMut(&[u8], &[u8])) {
        let mut all = must(Merged::new(&self.s.runs(), &[], false, |_| 64));
        while must(all.next(|k, v| if let Some(v) = v { f(k, v) })).is_some() {}
    }
    pub fn stats(&self) -> DiskStats {
        self.s.runs.reclaim();
        let runs = self.s.runs();
        DiskStats {
            runs: runs.len(),
            entries: runs.iter().map(|r| r.entries).sum(),
            bytes: runs.iter().map(|r| r.bytes).sum(),
            memory_bytes: runs.iter().map(|r| r.memory() as u64).sum(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct Dir(PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn dir(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("kiban-disk-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        Dir(d)
    }
    fn rng(seed: u64) -> impl FnMut(u64) -> u64 {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move |n| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 8) % n
        }
    }
    fn key(r: &mut impl FnMut(u64) -> u64) -> Vec<u8> {
        if r(2) == 0 {
            (0..r(12)).map(|_| [0, 1, b'a', 255][r(4) as usize]).collect()
        } else {
            r(5000).to_be_bytes().to_vec()
        }
    }

    #[test]
    fn agrees_with_a_model() {
        for seed in 1..6 {
            let d = dir(&format!("model{seed}"));
            let mut r = rng(seed);
            let mut disk = Disk::open(&d.0).unwrap();
            let mut want = BTreeMap::<Vec<u8>, Vec<u8>>::new();
            for round in 0..60 {
                let mut add = BTreeMap::new();
                for _ in 0..r(3000) {
                    let long = if r(200) == 0 { 20_000 } else { 100 };
                    let v = (r(4) > 0).then(|| vec![r(256) as u8; r(long) as usize]);
                    add.insert(key(&mut r), v);
                }
                for (k, v) in &add {
                    match v {
                        Some(v) => drop(want.insert(k.clone(), v.clone())),
                        None => drop(want.remove(k)),
                    }
                }
                disk.add(&add.iter().rev().map(|(k, v)| (&k[..], v.as_deref())).collect::<Entries>(), false, || ()).unwrap();
                if round % 10 == 9 {
                    drop(disk);
                    disk = Disk::open(&d.0).unwrap();
                }
                for _ in 0..20 {
                    let (a, b, most) = (key(&mut r), (r(3) > 0).then(|| key(&mut r)), r(200) as usize);
                    let got = disk.range(&a, b.as_deref(), most);
                    let inside = |k: &Vec<u8>| *k >= a && b.as_ref().is_none_or(|b| k < b);
                    let all = want.iter().filter(|e| inside(e.0)).take(most);
                    assert!(got.iter().map(|e| (&e.0, &e.1)).eq(all), "seed {seed} round {round}");
                }
                let ask: Vec<Vec<u8>> = (0..200).map(|_| key(&mut r)).collect();
                let ask: Vec<&[u8]> = ask.iter().map(|k| &k[..]).collect();
                for (k, v) in ask.iter().zip(disk.get_batch(&ask)) {
                    assert_eq!(v.as_ref(), want.get(*k));
                    assert_eq!(disk.get(k).as_ref(), want.get(*k));
                }
            }
            let mut n = 0;
            disk.each(|k, v| {
                assert_eq!(want.get(k).map(|v| &v[..]), Some(v));
                n += 1;
            });
            assert_eq!(n, want.len());
            assert!(disk.stats().runs <= MANY + 1, "{:?}", disk.stats());
        }
    }

    #[test]
    fn damage_is_noticed() {
        let d = dir("damage");
        let mut pairs = Entries::default();
        (0..20_000u64).for_each(|i| pairs.push(&i.to_be_bytes(), Some(&[1; 40])));
        drop(Disk::open(&d.0).unwrap().add(&pairs, false, || ()));
        let run = fs::read_dir(&d.0).unwrap().map(|f| f.unwrap().path()).find(|p| p.extension().is_some()).unwrap();
        let good = fs::read(&run).unwrap();
        let mut r = rng(3);
        for _ in 0..200 {
            let mut b = good.clone();
            let at = r(b.len() as u64) as usize;
            b[at] ^= 1 << r(8);
            fs::write(&run, &b).unwrap();
            let read = || {
                let disk = Disk::open(&d.0)?;
                let runs = disk.s.runs();
                (0..runs[0].meta.blocks).try_for_each(|i| runs[0].read(i, i + 1, &mut Big::default()))
            };
            assert!(read().is_err(), "byte {at} of {} is changed", good.len());
        }
        fs::write(&run, &good).unwrap();
        assert_eq!(Disk::open(&d.0).unwrap().get(&7u64.to_be_bytes()), Some(vec![1; 40]));
    }

    #[test]
    fn missing_manifest_with_runs_is_damage() {
        let d = dir("missing-manifest");
        let disk = Disk::open(&d.0).unwrap();
        assert!(d.0.join(MANIFEST).exists(), "an opened cold tier has a manifest");
        let mut pairs = Entries::default();
        pairs.push(b"key", Some(b"value"));
        disk.add(&pairs, false, || ()).unwrap();
        drop(disk);
        fs::remove_file(d.0.join(MANIFEST)).unwrap();
        let err = match Disk::open(&d.0) { Ok(_) => panic!("opened runs without a manifest"), Err(e) => e };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
        assert!(err.to_string().contains("manifest is missing"), "{err}");
    }

    /// Write a legacy v1 (unpadded) or v2 (4K-padded) run file using the exact v0.1.0 block layout.
    fn write_legacy_version(d: &Path, magic: &[u8; 8], padded: bool, pairs: &[(Vec<u8>, Option<Vec<u8>>)]) {
        let (mut file, mut places, mut keys) = (Vec::new(), Vec::new(), Vec::new());
        let mut filter = vec![0; Filter::size(pairs.len())];
        let mut b = Vec::new();
        let mut first: Option<&[u8]> = None;
        let flush_block = |b: &mut Vec<u8>, first: &mut Option<&[u8]>, file: &mut Vec<u8>, places: &mut Vec<u8>, keys: &mut Vec<u8>| {
            if b.is_empty() {
                return;
            }
            if padded {
                let pad = b.len().next_multiple_of(BLOCK) - b.len();
                b.extend(std::iter::repeat_n(0xffu8, pad));
            }
            keys.extend_from_slice(first.take().unwrap());
            let (at, len, hash) = (file.len() as u64, b.len() as u32, short_hash(b));
            places.extend(Place { at, len, hash }.bytes_v12(keys.len() as u32));
            file.extend_from_slice(b);
            b.clear();
        };
        for (k, v) in pairs {
            let size = 8 + k.len() + v.as_ref().map_or(0, Vec::len);
            if !b.is_empty() && b.len() + size > BLOCK {
                flush_block(&mut b, &mut first, &mut file, &mut places, &mut keys);
            }
            if first.is_none() {
                first = Some(k.as_slice());
            }
            b.extend((k.len() as u32).to_le_bytes());
            b.extend(v.as_ref().map_or(GONE, |v| v.len() as u32).to_le_bytes());
            b.extend(k);
            b.extend(v.iter().flatten());
            Filter::add(&mut filter, hash_key_64(k));
        }
        flush_block(&mut b, &mut first, &mut file, &mut places, &mut keys);
        let n = [file.len(), places.len() / 24, keys.len(), filter.len() / 32, pairs.len()];
        let meta = [&places[..], &keys, &filter, &pairs.last().unwrap().0].concat();
        let mut foot = magic.to_vec();
        foot.extend(n.iter().flat_map(|n| (*n as u64).to_le_bytes()));
        foot.extend(blake3::hash(&meta).as_bytes());
        let mut m = 2u64.to_le_bytes().to_vec();
        m.extend(1u64.to_le_bytes());
        m.extend(blake3::hash(&foot).as_bytes());
        m.extend(*blake3::hash(&m).as_bytes());
        fs::create_dir_all(d).unwrap();
        fs::write(Run::path(d, 1), [file, meta, foot].concat()).unwrap();
        fs::write(d.join(MANIFEST), m).unwrap();
    }

    #[test]
    fn reads_files_of_the_first_version() {
        let d = dir("version1");
        let old = |i: u64| (!i.is_multiple_of(7)).then(|| vec![i as u8; (i % 150) as usize]);
        let pairs: Vec<_> = (0..20_000u64).map(|i| (i.to_be_bytes().to_vec(), old(i))).collect();
        write_legacy_version(&d.0, MAGIC_1, false, &pairs);
        let disk = Disk::open(&d.0).unwrap();
        let check = |new: u64| {
            let want = |i: u64| if i < new { Some(vec![9; 300]) } else { old(i) };
            for i in 0..20_000u64 {
                assert_eq!(disk.get(&i.to_be_bytes()), want(i), "{i} of {new}");
            }
            let live = (0..20_000u64).filter_map(|i| Some((i.to_be_bytes().to_vec(), want(i)?)));
            assert!(disk.range(&[], None, usize::MAX).into_iter().eq(live));
        };
        check(0);
        // Together with new ones, and merged with them.
        for new in [100u64, 15_000] {
            let keys: Vec<_> = (0..new).map(u64::to_be_bytes).collect();
            disk.add(&keys.iter().map(|k| (&k[..], Some(&[9; 300][..]))).collect(), false, || ()).unwrap();
            check(new);
        }
        while disk.stats().runs > 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        check(15_000);
        assert!(disk.s.runs()[0].format.is_v3());
    }

    #[test]
    fn reads_files_of_the_second_version() {
        let d = dir("version2");
        let old = |i: u64| (!i.is_multiple_of(5)).then(|| vec![(i * 3) as u8; (i % 120) as usize]);
        let pairs: Vec<_> = (0..10_000u64).map(|i| (i.to_be_bytes().to_vec(), old(i))).collect();
        write_legacy_version(&d.0, MAGIC_2, true, &pairs);
        let disk = Disk::open(&d.0).unwrap();
        assert_eq!(disk.s.runs()[0].format, Format::V2);
        for i in 0..10_000u64 {
            assert_eq!(disk.get(&i.to_be_bytes()), old(i));
        }
        let live: Vec<_> = (0..10_000u64).filter_map(|i| Some((i.to_be_bytes().to_vec(), old(i)?))).collect();
        assert_eq!(disk.range(&[], None, usize::MAX), live);
    }

    #[test]
    fn upgrade_v2_to_v3_compacts_survives_reopen_and_damage() {
        let d = dir("upgrade-v2-v3");
        // 1. Create a genuine v0.1.0 KIBANRN2 store with live keys, tombstones, and oversized (>4K) values.
        let v2_val = |i: u64| -> Option<Vec<u8>> {
            if i.is_multiple_of(11) {
                None
            } else if i.is_multiple_of(500) {
                Some(vec![(i % 251) as u8; 9_000])
            } else {
                Some(vec![(i * 7) as u8; (i % 130) as usize])
            }
        };
        let pairs: Vec<_> = (0..12_000u64).map(|i| (i.to_be_bytes().to_vec(), v2_val(i))).collect();
        write_legacy_version(&d.0, MAGIC_2, true, &pairs);

        // Simulate crash left-overs alongside the valid v2 store before opening.
        fs::write(d.0.join("MANIFEST.new"), b"partial crash write").unwrap();
        fs::write(d.0.join(format!("{:016x}.run", 999u64)), b"orphan uncommitted run").unwrap();

        let disk = Disk::open(&d.0).unwrap();
        assert_eq!(disk.s.runs()[0].format, Format::V2);
        assert!(!d.0.join("MANIFEST.new").exists(), "crash leftover MANIFEST.new must be cleaned");
        assert!(!d.0.join(format!("{:016x}.run", 999u64)).exists(), "orphan run must be cleaned");

        let mut want: BTreeMap<Vec<u8>, Vec<u8>> = pairs
            .iter()
            .filter_map(|(k, v)| v.as_ref().map(|val| (k.clone(), val.clone())))
            .collect();
        for i in 0..12_000u64 {
            let k = i.to_be_bytes();
            assert_eq!(disk.get(&k), want.get(&k[..]).cloned(), "initial v2 read {i}");
        }

        // 2. Write multiple KIBANRN3 runs (overwrites, deletes, new keys, oversized values) to trigger v2+v3 merge.
        for batch in 0..4u64 {
            let mut entries = Entries::default();
            for j in 0..4_000u64 {
                let id = batch * 3_000 + j;
                let k = id.to_be_bytes();
                let v = if id.is_multiple_of(9) {
                    want.remove(&k[..]);
                    None
                } else if id.is_multiple_of(777) {
                    let big = vec![(batch + 42) as u8; 10_500];
                    want.insert(k.to_vec(), big.clone());
                    Some(big)
                } else {
                    let small = vec![(id ^ batch) as u8; 64];
                    want.insert(k.to_vec(), small.clone());
                    Some(small)
                };
                entries.push(&k, v.as_deref());
            }
            disk.add(&entries, false, || ()).unwrap();
        }

        // Wait for background mergers to compact v2 + v3 runs into pure v3.
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while disk.stats().runs > 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(disk.stats().runs, 1, "expected v2+v3 runs to compact into a single v3 run");
        assert!(disk.s.runs()[0].format.is_v3(), "compacted run must be KIBANRN3");
        drop(disk);

        // 3. Reopen after simulated crash leftovers and verify exact model match.
        fs::write(d.0.join("MANIFEST.new"), b"truncated").unwrap();
        let disk = Disk::open(&d.0).unwrap();
        assert!(disk.s.runs()[0].format.is_v3());
        for i in 0..16_000u64 {
            let k = i.to_be_bytes();
            assert_eq!(disk.get(&k), want.get(&k[..]).cloned(), "reopened v3 read {i}");
        }
        let got_all = disk.range(&[], None, usize::MAX);
        assert!(got_all.iter().map(|(k, v)| (k, v)).eq(want.iter()));
        let run_path = disk.s.runs()[0].path.clone();
        drop(disk);

        // 4. Verify damage detection on the upgraded KIBANRN3 run (data block, trailer, footer, manifest).
        let good_run = fs::read(&run_path).unwrap();
        for off in [0usize, 17, BLOCK - 8, BLOCK - 1, good_run.len() - 1] {
            let mut bad_run = good_run.clone();
            bad_run[off] ^= 0x01;
            fs::write(&run_path, &bad_run).unwrap();
            let check = || -> io::Result<()> {
                let disk = Disk::open(&d.0)?;
                let runs = disk.s.runs();
                for bi in 0..runs[0].meta.blocks {
                    runs[0].read(bi, bi + 1, &mut Big::default())?;
                }
                Ok(())
            };
            assert!(check().is_err(), "flipped byte at offset {off} must be detected");
        }
        fs::write(&run_path, &good_run).unwrap();
        let manifest_path = d.0.join(MANIFEST);
        let good_manifest = fs::read(&manifest_path).unwrap();
        let mut bad_manifest = good_manifest.clone();
        bad_manifest[10] ^= 0x80;
        fs::write(&manifest_path, &bad_manifest).unwrap();
        assert!(Disk::open(&d.0).is_err(), "corrupted MANIFEST must fail to open");
        fs::write(&manifest_path, &good_manifest).unwrap();
        assert_eq!(Disk::open(&d.0).unwrap().get(&1u64.to_be_bytes()), want.get(&1u64.to_be_bytes()[..]).cloned());
    }

    #[test]
    fn block_checksum64_matches_scalar_and_detects_flips() {
        let mut r = rng(42);
        let mut buf = [0u8; BLOCK - 8];
        for b in &mut buf {
            *b = r(256) as u8;
        }
        let base = raw_block_checksum64(&buf);
        assert_eq!(base, raw_block_checksum64_scalar(&buf));
        for other in 1..16 {
            let mut swapped = buf;
            let (first, rest) = swapped.split_at_mut(other * 64);
            first[..64].swap_with_slice(&mut rest[..64]);
            assert_ne!(raw_block_checksum64(&swapped), base);
        }
        // Offset binding detects misplaced/swapped blocks.
        assert_ne!(block_checksum64(&buf, 0), block_checksum64(&buf, BLOCK as u64));
        // Arbitrary lengths (small, odd, oversized V3Var) match scalar identically.
        for len in [0usize, 1, 7, 8, 63, 64, 65, 127, 1024, 1234, BLOCK - 8] {
            assert_eq!(
                raw_block_checksum64(&buf[..len]),
                raw_block_checksum64_scalar(&buf[..len]),
                "mismatch at len {len}"
            );
        }
        let oversized = vec![0x5Au8; 3 * BLOCK - 8];
        assert_eq!(raw_block_checksum64(&oversized), raw_block_checksum64_scalar(&oversized));
        // Every single byte flip in a 4 KiB payload changes the 64-bit checksum.
        for pos in (0..buf.len()).step_by(17) {
            let mut flipped = buf;
            flipped[pos] ^= 1 << (pos & 7);
            assert_ne!(raw_block_checksum64(&flipped), base, "bit flip at {pos} missed");
        }
        // Zeroed block differs from populated block.
        assert_ne!(raw_block_checksum64(&[0u8; BLOCK - 8]), base);
    }

    #[test]
    fn lock_free_runs_snapshot_concurrent() {
        let d = dir("concurrent-runs");
        let disk = Arc::new(Disk::open_with_cache(&d.0, 2 << 20).unwrap());
        let mut init = Entries::default();
        for i in 0..4000u64 {
            init.push(&i.to_be_bytes(), Some(&i.to_le_bytes()));
        }
        disk.add(&init, false, || ()).unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        std::thread::scope(|s| {
            for t in 0..8u64 {
                let disk = disk.clone();
                let stop = stop.clone();
                s.spawn(move || {
                    let mut out = Vec::new();
                    let mut i = t;
                    while !stop.load(Relaxed) {
                        let k = (i % 4000).to_be_bytes();
                        assert_eq!(disk.find(&k, &mut out), Found::Live);
                        i += 8;
                    }
                });
            }
            for round in 0..10u64 {
                let mut e = Entries::default();
                for i in 0..200u64 {
                    e.push(&((round * 200 + i) % 4000).to_be_bytes(), Some(&round.to_le_bytes()));
                }
                disk.add(&e, false, || ()).unwrap();
            }
            stop.store(true, Release);
        });
    }

    #[test]
    fn filters_spare_reads() {
        let mut f = Big::zeroed(Filter::size(100_000));
        let h = |i: u64| hash_key_64(&i.to_le_bytes());
        (0..100_000).for_each(|i| Filter::add(&mut f, h(i)));
        assert!((0..100_000).all(|i| Filter::may_have(&f, h(i))));
        let wrong = (100_000..1_100_000).filter(|&i| Filter::may_have(&f, h(i))).count();
        assert!(wrong < 10_000, "{wrong} of a million");
    }
}
