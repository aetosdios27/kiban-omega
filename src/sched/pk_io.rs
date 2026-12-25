//! B10 — Pollaczek-Khinchine-Sliced Background I/O Scheduler.
//!
//! In a non-preemptive M/G/1 priority queue, foreground wait scales with the
//! second moment of background service time `E[S^2]`. Slicing background
//! compaction/flush I/O into bounded quanta (`16 KiB .. 4 MiB`) and yielding
//! between slices whenever a foreground read or WAL flush is queued slashes
//! `E[S^2]` and bounds foreground p99/p999 tail latency.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// Telemetry returned by a sliced background copy/compaction operation.
#[derive(Clone, Copy, Debug, Default)]
pub struct SliceStats {
    pub bytes_copied: usize,
    pub slices_executed: usize,
    pub yields_to_foreground: usize,
}

/// Priority I/O scheduler bounding foreground wait via Pollaczek-Khinchine slicing.
pub struct PkIoScheduler {
    slice_bytes: usize,
    /// Number of foreground requests currently waiting or executing.
    fg_waiting: AtomicUsize,
    /// Serializes device I/O quanta so a foreground op waits at most 1 background slice.
    io_gate: Mutex<()>,
    /// Background workers park here while `fg_waiting > 0`.
    bg_cv: Condvar,
    /// Total yields performed by background workers.
    total_yields: AtomicU64,
}

impl PkIoScheduler {
    /// Creates a scheduler with the given background I/O quantum `slice_bytes`.
    /// Pass `usize::MAX` for the unsliced baseline.
    pub fn new(slice_bytes: usize) -> Self {
        assert!(slice_bytes > 0, "slice_bytes must be > 0");
        Self {
            slice_bytes,
            fg_waiting: AtomicUsize::new(0),
            io_gate: Mutex::new(()),
            bg_cv: Condvar::new(),
            total_yields: AtomicU64::new(0),
        }
    }

    #[inline]
    pub const fn slice_bytes(&self) -> usize {
        self.slice_bytes
    }

    #[inline]
    pub fn total_yields(&self) -> u64 {
        self.total_yields.load(Ordering::Relaxed)
    }

    /// Number of foreground requests waiting or executing, for tests.
    #[cfg(test)]
    pub(super) fn foreground_waiting(&self) -> usize {
        self.fg_waiting.load(Ordering::Acquire)
    }

    /// Executes a high-priority foreground I/O operation (point read or WAL flush).
    ///
    /// Signals background workers to yield at the next slice boundary, acquires
    /// the I/O gate, runs `f`, and wakes parked background workers when no
    /// foreground requests remain.
    #[inline]
    pub fn run_foreground<R>(&self, f: impl FnOnce() -> R) -> R {
        struct FgGuard<'a>(&'a PkIoScheduler);
        impl Drop for FgGuard<'_> {
            fn drop(&mut self) {
                if self.0.fg_waiting.fetch_sub(1, Ordering::AcqRel) == 1 {
                    // Wake any background workers parked waiting for foreground traffic to clear
                    // while `io_gate` is still held by the caller, so a background slice cannot
                    // slip in and delay `run_foreground`'s return.
                    self.0.bg_cv.notify_all();
                }
            }
        }
        self.fg_waiting.fetch_add(1, Ordering::AcqRel);
        let _gate = self.io_gate.lock().unwrap();
        let _guard = FgGuard(self);
        f()
    }

    /// Executes a single background slice, parking first if any foreground I/O is queued.
    #[inline]
    pub fn run_background_slice<R>(&self, f: impl FnOnce() -> R) -> (R, bool) {
        let mut gate = self.io_gate.lock().unwrap();
        let mut yielded = false;
        while self.fg_waiting.load(Ordering::Acquire) > 0 {
            yielded = true;
            self.total_yields.fetch_add(1, Ordering::Relaxed);
            gate = self.bg_cv.wait(gate).unwrap();
        }
        let res = f();
        drop(gate);
        (res, yielded)
    }

    /// Performs a sliced background file-to-file compaction copy (`pread` + `pwrite`),
    /// yielding between `slice_bytes` quanta whenever foreground I/O arrives.
    pub fn copy_sliced(
        &self,
        src: &File,
        src_off: u64,
        dst: &File,
        dst_off: u64,
        total_bytes: usize,
        sync_dst: bool,
    ) -> io::Result<SliceStats> {
        let quantum = self.slice_bytes.min(total_bytes.max(1));
        let mut buf = vec![0u8; quantum];
        let mut copied = 0usize;
        let mut slices = 0usize;
        let mut yields = 0usize;

        while copied < total_bytes {
            let chunk = (total_bytes - copied).min(quantum);
            let s_off = src_off + copied as u64;
            let d_off = dst_off + copied as u64;

            let (res, yielded) = self.run_background_slice(|| -> io::Result<()> {
                src.read_exact_at(&mut buf[..chunk], s_off)?;
                dst.write_all_at(&buf[..chunk], d_off)?;
                Ok(())
            });
            res?;
            if yielded {
                yields += 1;
            }
            copied += chunk;
            slices += 1;
        }

        if sync_dst {
            let (res, yielded) = self.run_background_slice(|| dst.sync_data());
            res?;
            if yielded {
                yields += 1;
            }
        }

        Ok(SliceStats {
            bytes_copied: copied,
            slices_executed: slices,
            yields_to_foreground: yields,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn foreground_return_is_not_blocked_by_background_slice() {
        // Each round runs a background slice that holds `io_gate` until `fg_waiting > 0`,
        // then releases it so `run_foreground` runs. Subsequent background slices wait until
        // `fg_returned` is set right after `run_foreground` returns.
        //
        // With the fix, `run_foreground` decrements `fg_waiting` and notifies `bg_cv` while
        // still holding `io_gate` and never re-acquires `io_gate`, so `run_foreground` always
        // returns and unblocks the background workers immediately without sleeping.
        //
        // Before the fix, dropping `io_gate` before re-acquiring it to notify `bg_cv` allowed a
        // background slice to grab `io_gate` first and deadlock against `fg_returned` until the
        // safety timeout fires.
        const ROUNDS: usize = 40;
        for round in 0..ROUNDS {
            let sched = Arc::new(PkIoScheduler::new(16 * 1024));
            let (first_running_tx, first_running_rx) = mpsc::channel();
            let fg_returned = Arc::new((Mutex::new(false), Condvar::new()));
            let bg_stalled = Arc::new(AtomicBool::new(false));
            let slice_num = Arc::new(AtomicUsize::new(0));

            let workers: Vec<_> = (0..2)
                .map(|_| {
                    let sched = Arc::clone(&sched);
                    let first_running_tx = first_running_tx.clone();
                    let fg_returned = Arc::clone(&fg_returned);
                    let bg_stalled = Arc::clone(&bg_stalled);
                    let slice_num = Arc::clone(&slice_num);
                    thread::spawn(move || {
                        for _ in 0..4 {
                            sched.run_background_slice(|| {
                                let n = slice_num.fetch_add(1, Ordering::SeqCst);
                                if n == 0 {
                                    let _ = first_running_tx.send(());
                                    let deadline = Instant::now() + Duration::from_secs(60);
                                    while sched.foreground_waiting() == 0 {
                                        assert!(
                                            Instant::now() < deadline,
                                            "no foreground op queued"
                                        );
                                        thread::yield_now();
                                    }
                                } else {
                                    let (lock, cv) = &*fg_returned;
                                    let guard = lock.lock().unwrap();
                                    let (guard, timeout) = cv
                                        .wait_timeout_while(
                                            guard,
                                            Duration::from_secs(1),
                                            |returned| !*returned,
                                        )
                                        .unwrap();
                                    if !*guard && timeout.timed_out() {
                                        bg_stalled.store(true, Ordering::SeqCst);
                                    }
                                }
                            });
                        }
                    })
                })
                .collect();

            first_running_rx.recv().unwrap();
            sched.run_foreground(|| {});
            {
                let (lock, cv) = &*fg_returned;
                *lock.lock().unwrap() = true;
                cv.notify_all();
            }

            for w in workers {
                w.join().unwrap();
            }
            assert!(
                !bg_stalled.load(Ordering::SeqCst),
                "round {round}: a background slice grabbed io_gate before run_foreground returned"
            );
        }
    }
}
