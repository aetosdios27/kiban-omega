use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use crate::sched::PkIoScheduler;

/// A foreground op waits for at most the one background slice that is already
/// running: no other slice may start before the op does. This counts slices
/// instead of measuring time, so the speed of the machine does not matter.
///
/// It covers the wait until the op runs, not the time `run_foreground` takes to
/// return afterwards.
#[test]
fn b10_foreground_preempts_sliced_background_work() {
    const ROUNDS: usize = 50;
    const WORKERS: usize = 2;
    const SLICES_PER_WORKER: usize = 10;

    for round in 0..ROUNDS {
        let sched = Arc::new(PkIoScheduler::new(16 * 1024));
        let started = Arc::new(AtomicUsize::new(0));
        let (first_running, wait_for_first) = mpsc::channel();

        let workers: Vec<_> = (0..WORKERS)
            .map(|_| {
                let sched = Arc::clone(&sched);
                let started = Arc::clone(&started);
                let first_running = first_running.clone();
                thread::spawn(move || {
                    for _ in 0..SLICES_PER_WORKER {
                        sched.run_background_slice(|| {
                            if started.fetch_add(1, Ordering::SeqCst) > 0 {
                                return;
                            }
                            // The first slice keeps the gate until the foreground
                            // op is queued behind it. The deadline only stops a
                            // broken scheduler from hanging the test.
                            first_running.send(()).unwrap();
                            let deadline = Instant::now() + Duration::from_secs(60);
                            while sched.foreground_waiting() == 0 {
                                assert!(Instant::now() < deadline, "no foreground op queued");
                                thread::yield_now();
                            }
                        });
                    }
                })
            })
            .collect();

        wait_for_first.recv().unwrap();
        let started_before_fg = sched.run_foreground(|| started.load(Ordering::SeqCst));

        // The background work picks up again and finishes.
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(started.load(Ordering::SeqCst), WORKERS * SLICES_PER_WORKER);
        assert_eq!(
            started_before_fg, 1,
            "round {round}: background slices started while a foreground op was waiting"
        );
    }
}
