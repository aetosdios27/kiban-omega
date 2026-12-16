//! Zero-UB Cache-Line-Aligned `AtomicSeqlock<T, WORDS>` backed by `[AtomicU64; WORDS]`.
//!
//! Writers serialize via an internal lightweight `AtomicBool` spinlock and bracket
//! `[AtomicU64; WORDS]` `Relaxed` stores with odd/even sequence transitions (`Release`).
//! Readers perform **zero atomic writes** (zero cache-line bouncing across cores):
//! load `s1 = seq.load(Acquire)`, spin if odd, load all `[AtomicU64; WORDS]` via
//! `Relaxed`, fence `Acquire`, load `s2 = seq.load(Acquire)`, and retry iff `s1 != s2`.
//!
//! Because every payload byte is accessed exclusively through `AtomicU64` loads/stores,
//! concurrent reads and writes are 100% data-race-free (zero UB) under Rust's memory
//! model while compiling to plain `mov` instructions on x86-64.
//!
//! # Payload Representation Contract
//! `T` must be a plain-old-data (`Copy + Send + Sync + 'static`, `!needs_drop::<T>()`)
//! type with `size_of::<T>() <= WORDS * 8` (enforced at compile time) and **no
//! uninitialized padding bytes** (e.g., `#[repr(C)]` with uniformly aligned fields or
//! explicit zeroed padding fields), so bitwise transfer through `[AtomicU64; WORDS]`
//! never observes uninitialized padding bytes.

use std::marker::PhantomData;
use std::mem::{MaybeUninit, size_of};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

/// RAII guard that releases `AtomicSeqlock::write_lock` with `Release` ordering on drop.
struct WriterGuard<'a>(&'a AtomicBool);

impl Drop for WriterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Lock-free optimistic reader / multi-writer-safe seqlock for `Copy + Send + Sync + 'static`
/// plain-old-data payloads of size `<= WORDS * 8` bytes.
///
/// # Zero-Padding / Bitwise-Copy Contract
/// Values of `T` are serialized bitwise into `[AtomicU64; WORDS]` and reconstructed via
/// `MaybeUninit<T>::zeroed()` + bitwise copy. Callers must only instantiate `AtomicSeqlock`
/// with POD types that contain no uninitialized padding bytes (for example, `#[repr(C)]`
/// structs whose fields have no implicit alignment gaps, or primitive/array types).
#[repr(C, align(64))]
pub struct AtomicSeqlock<T: Copy + Send + Sync + 'static, const WORDS: usize> {
    seq: AtomicU64,
    write_lock: AtomicBool,
    words: [AtomicU64; WORDS],
    _marker: PhantomData<T>,
}

impl<T: Copy + Send + Sync + 'static, const WORDS: usize> AtomicSeqlock<T, WORDS> {
    /// Creates a new `AtomicSeqlock` initialized with `initial`.
    ///
    /// Fails to compile if `size_of::<T>() > WORDS * 8` or `std::mem::needs_drop::<T>()`.
    pub fn new(initial: T) -> Self {
        const {
            assert!(
                size_of::<T>() <= WORDS * 8,
                "AtomicSeqlock payload exceeds WORDS * 8 bytes"
            );
            assert!(
                !std::mem::needs_drop::<T>(),
                "AtomicSeqlock payload must not require Drop"
            );
        }
        let raw = Self::pack(initial);
        Self {
            seq: AtomicU64::new(0),
            write_lock: AtomicBool::new(false),
            words: raw.map(AtomicU64::new),
            _marker: PhantomData,
        }
    }

    #[inline]
    fn pack(val: T) -> [u64; WORDS] {
        const {
            assert!(
                size_of::<T>() <= WORDS * 8,
                "AtomicSeqlock payload exceeds WORDS * 8 bytes"
            );
            assert!(
                !std::mem::needs_drop::<T>(),
                "AtomicSeqlock payload must not require Drop"
            );
        }
        let mut buf = MaybeUninit::<[u64; WORDS]>::zeroed();
        // SAFETY:
        // - The compile-time `const` assertion above guarantees `size_of::<T>() <= WORDS * 8`.
        // - `buf` is zero-initialized so trailing bytes beyond `size_of::<T>()` are 0.
        // - `write_unaligned` is valid regardless of `align_of::<T>()`.
        // - Under the type's no-padding POD contract, all `size_of::<T>()` bytes written
        //   are initialized, so `buf.assume_init()` produces a fully initialized `[u64; WORDS]`.
        unsafe {
            buf.as_mut_ptr().cast::<T>().write_unaligned(val);
            buf.assume_init()
        }
    }

    #[inline]
    fn unpack(buf: &[u64; WORDS]) -> T {
        const {
            assert!(
                size_of::<T>() <= WORDS * 8,
                "AtomicSeqlock payload exceeds WORDS * 8 bytes"
            );
            assert!(
                !std::mem::needs_drop::<T>(),
                "AtomicSeqlock payload must not require Drop"
            );
        }
        let mut out = MaybeUninit::<T>::zeroed();
        // SAFETY:
        // - The compile-time `const` assertion above guarantees `size_of::<T>() <= WORDS * 8`.
        // - `buf` holds a complete, untorn bitwise copy of a valid `T` written by `pack()`.
        // - `out` is properly aligned for `T` and valid for `size_of::<T>()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.as_ptr().cast::<u8>(),
                out.as_mut_ptr().cast::<u8>(),
                size_of::<T>(),
            );
            out.assume_init()
        }
    }

    /// Publishes a new value.
    ///
    /// Safe to call concurrently from multiple threads via `&self`: writers are serialized
    /// internally by a lightweight `AtomicBool` spinlock while [`Self::load`] remains
    /// 100% lock-free with zero atomic writes.
    #[inline]
    pub fn store(&self, val: T) {
        let packed = Self::pack(val);
        while self
            .write_lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.write_lock.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            }
        }
        let _guard = WriterGuard(&self.write_lock);

        let cur = self.seq.load(Ordering::Relaxed);
        debug_assert_eq!(
            cur & 1,
            0,
            "AtomicSeqlock sequence number must be even on writer entry"
        );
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
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    use super::AtomicSeqlock;

    #[repr(C)]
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

    #[test]
    fn seqlock_multi_writer_multi_reader_stress_zero_torn_reads_and_exact_seq() {
        const WRITERS: usize = 4;
        const READERS: usize = 4;
        const WRITES_PER_THREAD: u64 = 25_000;

        let lock = Arc::new(AtomicSeqlock::<Snapshot, 4>::new(Snapshot {
            a: 0,
            b: 0,
            c: 0,
            checksum: 0,
        }));
        let writers_done = Arc::new(AtomicBool::new(false));

        let mut reader_handles = Vec::with_capacity(READERS);
        for _ in 0..READERS {
            let l = Arc::clone(&lock);
            let done = Arc::clone(&writers_done);
            reader_handles.push(thread::spawn(move || {
                let mut reads = 0u64;
                while !done.load(Ordering::Acquire) || reads < 50_000 {
                    let s = l.load();
                    assert_eq!(s.b, s.a.wrapping_mul(3), "torn read: b mismatch in {s:?}");
                    assert_eq!(s.c, s.a.wrapping_mul(7), "torn read: c mismatch in {s:?}");
                    assert_eq!(
                        s.checksum,
                        s.a ^ s.b ^ s.c,
                        "torn read: checksum mismatch in {s:?}"
                    );
                    reads += 1;
                }
            }));
        }

        let mut writer_handles = Vec::with_capacity(WRITERS);
        for wid in 0..WRITERS {
            let l = Arc::clone(&lock);
            writer_handles.push(thread::spawn(move || {
                let base = ((wid as u64) + 1) << 32;
                for i in 1..=WRITES_PER_THREAD {
                    let a = base | i;
                    let b = a.wrapping_mul(3);
                    let c = a.wrapping_mul(7);
                    l.store(Snapshot {
                        a,
                        b,
                        c,
                        checksum: a ^ b ^ c,
                    });
                }
            }));
        }

        for h in writer_handles {
            h.join().unwrap();
        }
        writers_done.store(true, Ordering::Release);
        for h in reader_handles {
            h.join().unwrap();
        }

        // Verify exact sequence number: 2 increments per store, zero lost updates or odd corruption.
        let final_seq = lock.seq.load(Ordering::Acquire);
        assert_eq!(final_seq & 1, 0, "sequence must be even after all writers exit");
        assert_eq!(
            final_seq,
            2 * (WRITERS as u64) * WRITES_PER_THREAD,
            "sequence number mismatch indicates lost writer serialization"
        );
        let final_s = lock.load();
        assert_eq!(final_s.b, final_s.a.wrapping_mul(3));
        assert_eq!(final_s.c, final_s.a.wrapping_mul(7));
        assert_eq!(final_s.checksum, final_s.a ^ final_s.b ^ final_s.c);
    }
}
