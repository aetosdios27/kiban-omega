use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::sched::PkIoScheduler;

#[test]
fn b10_foreground_preempts_sliced_background_work() {
    let sched = Arc::new(PkIoScheduler::new(16 * 1024));
    let bg_sched = Arc::clone(&sched);

    // Background thread performs 20 small 500 us slices.
    let bg = thread::spawn(move || {
        let mut yields = 0usize;
        for _ in 0..20 {
            let (_, y) = bg_sched.run_background_slice(|| {
                thread::sleep(Duration::from_micros(500));
            });
            if y {
                yields += 1;
            }
        }
        yields
    });

    // Give bg a moment to start, then issue 5 foreground ops.
    thread::sleep(Duration::from_millis(1));
    let mut max_fg_ms = 0.0f64;
    for _ in 0..5 {
        let t = Instant::now();
        sched.run_foreground(|| {});
        max_fg_ms = max_fg_ms.max(t.elapsed().as_secs_f64() * 1e3);
        thread::sleep(Duration::from_micros(600));
    }

    let _ = bg.join().unwrap();
    // Foreground should never wait for the entire 10ms background batch (only <= ~1-2 slices).
    assert!(
        max_fg_ms < 6.0,
        "foreground waited {max_fg_ms:.2} ms behind sliced background work"
    );
}
