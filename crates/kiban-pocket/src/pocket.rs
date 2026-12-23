//! Quotiented one-cacheline pockets: four 16-byte slots per 64-byte line.
//!
//! A slot is `[word: u64][meta: u64]` and only ever changes by one 128-bit CAS.
//! With `2^b` pockets, `meta` from the low end holds
//! `[remainder: 64-b][displacement: 7][key kind: 2][value kind: 2][epoch tag]`.
//! The home pocket is the top `b` bits of the key's hash, so remainder +
//! displacement + address give the *whole* hash back. For keys of up to 8 bytes the
//! hash is a bijection, so a probe is one exact SIMD compare with nothing left to
//! confirm. For longer keys it is a 64-bit filter in front of a byte compare.
//!
//! Within one table a slot belongs to its key for good (deletes only clear the value
//! kind). Every key takes the first empty slot in one global probe order, which is
//! why two racing inserts of a key cannot land in two slots. Dead slots are
//! reclaimed by moving to a fresh table, see `maint`.

use std::arch::x86_64::*;

/// Key kinds. 0 marks an empty slot.
pub const K_WORD: u64 = 1; // exactly 8 bytes
pub const K_SHORT: u64 = 2; // 0..=7 bytes, length in the top byte
pub const K_LONG: u64 = 3; // hash; the key itself sits in the slot's arena record
/// Value kinds.
pub const V_NONE: u64 = 0;
pub const V_WORD: u64 = 1;
pub const V_SHORT: u64 = 2;
pub const V_LOC: u64 = 3;
/// A *buried* key: known to be deleted, which is not the same as unknown. A short key's
/// slot is `(V_SHORT, BURIED)`, a word no string of up to 7 bytes packs to. A long key's
/// slot is `V_SHORT` with the locator of a record that has no value; long keys use that
/// kind for nothing else.
pub const BURIED: u64 = 0xff << 56;
#[inline(always)]
pub fn is_buried(long: bool, word: u64, vk: u64) -> bool {
    vk == V_SHORT && (long || word == BURIED)
}

const DISP_BITS: u32 = 7;
/// Pockets a probe may visit. A run of full pockets this long is out of the question
/// (e^-48) up to 5/8 load, the most a table gets while another is moved into it, and
/// very rare at 3/4, where growth starts. Hitting one just starts growth early.
pub const REACH: usize = 1 << DISP_BITS;
pub const MIN_POCKET_BITS: u32 = 15;
pub const MAX_POCKET_BITS: u32 = 34;
/// SIMD mask bit -> slot number, for `unpackhi`'s lane order.
const LANE: [usize; 4] = [0, 2, 1, 3];

/// Bit positions, fixed when a table is created.
#[derive(Clone, Copy)]
pub struct Layout {
    pub b: u32,
    pub rem_bits: u32,
    val_shift: u32,
    tag_shift: u32,
    key_mask: u64,
    /// Epoch tags run `1..=period`; 0 means "not written recently".
    pub period: u64,
    /// In a table being replaced: this entry already lives in the new one.
    pub moved: u64,
}

impl Layout {
    fn new(b: u32) -> Self {
        let rem_bits = 64 - b;
        let val_shift = rem_bits + DISP_BITS + 2;
        let tag_shift = val_shift + 2;
        let moved = (1 << (64 - tag_shift).min(16)) - 1;
        Self { b, rem_bits, val_shift, tag_shift, key_mask: (1 << val_shift) - 1, period: moved - 1, moved }
    }
    #[inline(always)]
    pub fn home(&self, h: u64) -> usize {
        (h >> self.rem_bits) as usize
    }
    #[inline(always)]
    fn ident(&self, h: u64, disp: usize, kk: u64) -> u64 {
        (h & ((1 << self.rem_bits) - 1)) | (disp as u64 | kk << DISP_BITS) << self.rem_bits
    }
    #[inline(always)]
    pub fn tag_of_epoch(&self, e: u64) -> u64 {
        1 + e % self.period
    }
    #[inline(always)]
    pub fn tag(&self, meta: u64) -> u64 {
        meta >> self.tag_shift
    }
    /// Epochs from the one tagged `t` (not 0) to `e`.
    pub fn age(&self, t: u64, e: u64) -> u64 {
        (self.tag_of_epoch(e) + self.period - t) % self.period
    }
    /// Tags at least this old get cleared, well before they could come round again.
    pub fn horizon(&self) -> u64 {
        (self.period / 4).max(2)
    }
    #[inline(always)]
    pub fn vk(&self, meta: u64) -> u64 {
        (meta >> self.val_shift) & 3
    }
    #[inline(always)]
    pub fn kk(&self, meta: u64) -> u64 {
        (meta >> (self.val_shift - 2)) & 3
    }
    #[inline(always)]
    pub fn meta(&self, ident: u64, vk: u64, tag: u64) -> u64 {
        (ident & self.key_mask) | vk << self.val_shift | tag << self.tag_shift
    }
    pub fn disp(&self, meta: u64) -> usize {
        (meta >> self.rem_bits) as usize & (REACH - 1)
    }
    /// Hash of the key whose slot is in `pocket`.
    #[inline(always)]
    pub fn hash_at(&self, pocket: usize, meta: u64) -> u64 {
        let home = pocket.wrapping_sub(self.disp(meta)) & ((1 << self.b) - 1);
        (home as u64) << self.rem_bits | meta & ((1 << self.rem_bits) - 1)
    }
}

pub enum Probe {
    Found(usize),
    /// Not in the table; this is the slot (and its identity bits) to claim.
    Empty(usize, u64),
    Full,
}

/// A table's address and shape. The memory belongs to the engine's region pool.
#[derive(Clone, Copy)]
pub struct Table {
    ptr: *mut u8,
    pub lay: Layout,
}
// SAFETY: every access is an atomic load, a CAS or a prefetch.
unsafe impl Send for Table {}
unsafe impl Sync for Table {}

impl Table {
    /// `ptr`: `64 << pocket_bits` zeroed bytes, 64-byte aligned.
    pub fn new(ptr: *mut u8, pocket_bits: u32) -> Self {
        assert!((MIN_POCKET_BITS..=MAX_POCKET_BITS).contains(&pocket_bits), "pocket_bits out of range");
        Self { ptr, lay: Layout::new(pocket_bits) }
    }
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    #[inline(always)]
    pub fn pockets(&self) -> usize {
        1 << self.lay.b
    }
    pub fn slots(&self) -> usize {
        4 << self.lay.b
    }
    #[inline(always)]
    fn pocket(&self, i: usize) -> *mut u8 {
        debug_assert!(i < self.pockets());
        // SAFETY: indices are masked to the table size by every caller.
        unsafe { self.ptr.add(i * 64) }
    }
    #[inline(always)]
    fn slot(&self, i: usize) -> *mut u8 {
        debug_assert!(i < self.slots());
        // SAFETY: as above.
        unsafe { self.ptr.add(i * 16) }
    }
    #[inline(always)]
    pub fn prefetch<const WRITE: bool>(&self, h: u64) {
        let p = self.pocket(self.lay.home(h)) as *const i8;
        // SAFETY: prefetch never faults.
        unsafe { if WRITE { _mm_prefetch::<_MM_HINT_ET0>(p) } else { _mm_prefetch::<_MM_HINT_T0>(p) } }
    }
    #[inline(always)]
    pub fn prefetch_slot(&self, slot: usize) {
        // SAFETY: prefetch never faults.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(self.slot(slot) as *const i8) }
    }

    /// Atomic 16-byte read as `(word, meta)`.
    ///
    /// # Safety
    /// Needs AVX (aligned 16-byte vector loads are architecturally atomic there).
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn load(&self, slot: usize) -> (u64, u64) {
        let v = load16(self.slot(slot).cast());
        (_mm_cvtsi128_si64(v) as u64, _mm_extract_epi64::<1>(v) as u64)
    }

    /// 128-bit CAS; `Err` carries what was there.
    ///
    /// # Safety
    /// Needs CMPXCHG16B.
    #[inline]
    #[target_feature(enable = "cmpxchg16b")]
    pub unsafe fn cas(&self, slot: usize, old: (u64, u64), new: (u64, u64)) -> Result<(), (u64, u64)> {
        cas16(self.slot(slot), old, new)
    }

    /// Find the slot of the key with hash `h` and kind `kk`. `same(slot)` confirms a
    /// hash match; for short keys the match is already exact.
    ///
    /// # Safety
    /// Needs AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn probe(&self, h: u64, kk: u64, mut same: impl FnMut(usize) -> bool) -> Probe {
        let home = self.lay.home(h);
        for d in 0..REACH {
            let p = (home + d) & (self.pockets() - 1);
            let ident = self.lay.ident(h, d, kk);
            let base = self.pocket(p) as *const __m256i;
            // Slots 0,1 then 2,3. Each 16-byte lane is read atomically; lanes may be
            // from different instants, which the claim CAS tolerates.
            let (a, b) = (load32(base), load32(base.add(1)));
            let metas = _mm256_unpackhi_epi64(a, b);
            let keys = _mm256_and_si256(metas, _mm256_set1_epi64x(self.lay.key_mask as i64));
            let hit = _mm256_cmpeq_epi64(keys, _mm256_set1_epi64x(ident as i64));
            let mut hit = _mm256_movemask_pd(_mm256_castsi256_pd(hit)) as u32;
            while hit != 0 {
                let s = p * 4 + LANE[hit.trailing_zeros() as usize];
                if same(s) {
                    return Probe::Found(s);
                }
                hit &= hit - 1;
            }
            let empty = _mm256_cmpeq_epi64(metas, _mm256_setzero_si256());
            let empty = _mm256_movemask_pd(_mm256_castsi256_pd(empty)) as u32;
            if empty != 0 {
                return Probe::Empty(p * 4 + LANE[empty.trailing_zeros() as usize], ident);
            }
        }
        Probe::Full
    }

    /// The word of an 8-byte key with an 8-byte value, if it is in its home pocket,
    /// where 99% of keys are. `None` says nothing.
    ///
    /// # Safety
    /// Needs AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn home_word(&self, h: u64) -> Option<u64> {
        let rem_bits = self.lay.rem_bits;
        let base = self.ptr.add((h >> rem_bits) as usize * 64);
        let want = h & !(!0 << rem_bits) | (K_WORD << DISP_BITS | V_WORD << (DISP_BITS + 2)) << rem_bits;
        let base = base.cast::<__m256i>();
        let (a, b) = (load32(base), load32(base.add(1)));
        // Shifting the tag out leaves exactly the bits of `want`.
        let shift = _mm_cvtsi32_si128((64 - self.lay.tag_shift) as i32);
        let metas = _mm256_sll_epi64(_mm256_unpackhi_epi64(a, b), shift);
        let hit = _mm256_cmpeq_epi64(metas, _mm256_set1_epi64x((want << (64 - self.lay.tag_shift)) as i64));
        let bits = _mm256_movemask_pd(_mm256_castsi256_pd(hit)) as u32;
        if bits == 0 {
            return None;
        }
        // The word of the matching lane, from the same atomic read as its meta.
        let w = _mm256_and_si256(_mm256_unpacklo_epi64(a, b), hit);
        let w = _mm_or_si128(_mm256_castsi256_si128(w), _mm256_extracti128_si256::<1>(w));
        Some(_mm_cvtsi128_si64(_mm_or_si128(w, _mm_unpackhi_epi64(w, w))) as u64)
    }

    /// Clear tags older than the horizon, so a tag can never come round again on a
    /// slot that was not really touched. Returns tags cleared.
    ///
    /// # Safety
    /// Needs AVX2 + CMPXCHG16B. No thread may be in an epoch before `e - 1`.
    #[target_feature(enable = "avx2,cmpxchg16b")]
    pub unsafe fn scrub(&self, pockets: std::ops::Range<usize>, e: u64) -> usize {
        let (lay, mut n) = (self.lay, 0);
        for s in pockets.start * 4..pockets.end * 4 {
            let (v, m) = self.load(s);
            let t = lay.tag(m);
            if t != 0 && lay.age(t, e) >= lay.horizon() {
                // Losing the race means a writer just re-tagged it: equally good.
                n += self.cas(s, (v, m), (v, lay.meta(m, lay.vk(m), 0))).is_ok() as usize;
            }
        }
        n
    }
}

// Each slot has to be read by one instruction, or a write can come between its halves. With
// optimizations, a volatile read is one. Without them, it can be a `mov` for each half.
#[cfg(not(debug_assertions))]
#[inline(always)]
unsafe fn load16(at: *const __m128i) -> __m128i {
    at.read_volatile()
}
#[cfg(not(debug_assertions))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load32(at: *const __m256i) -> __m256i {
    at.read_volatile()
}
#[cfg(debug_assertions)]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load16(at: *const __m128i) -> __m128i {
    let v;
    std::arch::asm!("vmovdqa {}, [{}]", out(xmm_reg) v, in(reg) at, options(nostack, readonly, preserves_flags));
    v
}
#[cfg(debug_assertions)]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load32(at: *const __m256i) -> __m256i {
    let v;
    std::arch::asm!("vmovdqa {}, [{}]", out(ymm_reg) v, in(reg) at, options(nostack, readonly, preserves_flags));
    v
}

#[cfg(not(debug_assertions))]
#[inline(always)]
unsafe fn cas16(at: *mut u8, old: (u64, u64), new: (u64, u64)) -> Result<(), (u64, u64)> {
    use std::sync::atomic::Ordering::SeqCst;
    let pack = |(v, m): (u64, u64)| v as u128 | (m as u128) << 64;
    let seen = cmpxchg16b(at.cast(), pack(old), pack(new), SeqCst, SeqCst);
    if seen == pack(old) { Ok(()) } else { Err((seen as u64, (seen >> 64) as u64)) }
}
/// Without optimizations the intrinsic above calls a function that no library has.
/// With them it is a little faster than this.
#[cfg(debug_assertions)]
#[inline]
unsafe fn cas16(at: *mut u8, old: (u64, u64), new: (u64, u64)) -> Result<(), (u64, u64)> {
    let (mut v, mut m) = old;
    // The compiler reserves rbx, hence the swaps.
    std::arch::asm!(
        "xchg {w}, rbx",
        "lock cmpxchg16b [rdi]",
        "mov rbx, {w}",
        w = inout(reg) new.0 => _,
        in("rcx") new.1,
        in("rdi") at,
        inout("rax") v,
        inout("rdx") m,
        options(nostack),
    );
    if (v, m) == old { Ok(()) } else { Err((v, m)) }
}
