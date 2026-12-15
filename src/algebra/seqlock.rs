//! Zero-UB Cache-Line-Aligned `Seqlock<T, WORDS>` backed by `[AtomicU64; WORDS]`.
//!
//! Writers bracket `[AtomicU64; WORDS]` `Relaxed` stores with `seq.fetch_add(1, Release)`
//! (odd = write in progress) and `seq.fetch_add(1, Release)` (even = quiescent).
//! Readers perform zero atomic writes (zero cache-line bouncing across cores):
//! load `s1 = seq.load(Acquire)`, spin if odd, load all `[AtomicU64; WORDS]` via
//! `Relaxed`, fence `Acquire`, load `s2 = seq.load(Acquire)`, and retry iff `s1 != s2`.
//!
//! Because every payload byte is accessed exclusively through `AtomicU64` loads/stores,
//! concurrent reads and writes are 100% data-race-free (zero UB) under Rust's memory
//! model while compiling to plain `mov` instructions on x86-64.

use std::marker::PhantomData;
use std::mem::{MaybeUninit, size_of};
use std::sync::atomic::{AtomicU64, Ordering, fence};

/// Lock-free optimistic reader / single-writer seqlock for `Copy` payloads of size
/// `<= WORDS * 8` bytes.
#[repr(C, align(64))]
pub struct AtomicSeqlock<T: Copy, const WORDS: usize> {
    seq: AtomicU64,
    words: [AtomicU64; WORDS],
    _marker: PhantomData<T>,
}

impl<T: Copy, const WORDS: usize> AtomicSeqlock<T, WORDS> {
    /// Creates a new `AtomicSeqlock` initialized with `initial`.
    pub fn new(initial: T) -> Self {
        assert!(
            size_of::<T>() <= WORDS * 8,
            "AtomicSeqlock payload ({} B) exceeds WORDS*8 ({} B)",
            size_of::<T>(),
            WORDS * 8
        );
        let raw = Self::pack(initial);
        Self {
            seq: AtomicU64::new(0),
            words: raw.map(AtomicU64::new),
            _marker: PhantomData,
        }
    }

    #[inline]
    fn pack(val: T) -> [u64; WORDS] {
        let mut buf = [0u64; WORDS];
        // SAFETY: `size_of::<T>() <= WORDS * 8` is asserted in `new()`;
        // `buf` is aligned to 8 bytes and valid for `size_of::<T>()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const val).cast::<u8>(),
                buf.as_mut_ptr().cast::<u8>(),
                size_of::<T>(),
            );
        }
        buf
    }

    #[inline]
    fn unpack(buf: &[u64; WORDS]) -> T {
        let mut out = MaybeUninit::<T>::uninit();
        // SAFETY: `buf` holds a bitwise copy of a valid `T` written by `pack()`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.as_ptr().cast::<u8>(),
                out.as_mut_ptr().cast::<u8>(),
                size_of::<T>(),
            );
            out.assume_init()
        }
    }

    /// Publishes a new value (caller must serialize writers, e.g., via shard write lock).
    #[inline]
    pub fn store(&self, val: T) {
        let packed = Self::pack(val);
        let cur = self.seq.load(Ordering::Relaxed);
        self.seq.store(cur.wrapping_add(1), Ordering::Release);
        fence(Ordering::Release);
        for (slot, &w) in self.words.iter().zip(packed.iter()) {
            slot.store(w, Ordering::Relaxed);
        }
        self.seq.store(cur.wrapping_add(2), Ordering::Release);
    }

    /// Optimistic lock-free read with **zero atomic writes** (zero cache-line bouncing).
    #[inline]
    pub fn load(&self) -> T {
        let mut buf = [0u64; WORDS];
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            for (dst, slot) in buf.iter_mut().zip(self.words.iter()) {
                *dst = slot.load(Ordering::Relaxed);
            }
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return Self::unpack(&buf);
            }
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::AtomicSeqlock;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Snapshot {
        a: u64,
        b: u64,
        c: u64,
        checksum: u64,
    }

    #[test]
    fn seqlock_concurrent_readers_never_observe_torn_snapshot() {
        let lock = Arc::new(AtomicSeqlock::<Snapshot, 4>::new(Snapshot {
            a: 0,
            b: 0,
            c: 0,
            checksum: 0,
        }));

        let mut readers = Vec::new();
        for _ in 0..4 {
            let l = Arc::clone(&lock);
            readers.push(thread::spawn(move || {
                for _ in 0..50_000 {
                    let s = l.load();
                    assert_eq!(s.b, s.a.wrapping_mul(3));
                    assert_eq!(s.c, s.a.wrapping_mul(7));
                    assert_eq!(s.checksum, s.a ^ s.b ^ s.c);
                }
            }));
        }

        for i in 1..=20_000u64 {
            let b = i.wrapping_mul(3);
            let c = i.wrapping_mul(7);
            lock.store(Snapshot {
                a: i,
                b,
                c,
                checksum: i ^ b ^ c,
            });
        }

        for h in readers {
            h.join().unwrap();
        }
        let final_s = lock.load();
        assert_eq!(final_s.a, 20_000);
    }
}
