//! B10 — Real-NVMe Pollaczek-Khinchine Background I/O Slice Sweep
//! (`16K, 64K, 256K, 1M, 4M, Unsliced 16M`).
//!
//! Runs concurrent foreground 4 KiB random reads + WAL appends against heavy
//! background 16 MiB SST compaction copies on real WD PC SN740 NVMe + btrfs,
//! reporting foreground p50 / p99 / p999 and background compaction MB/s.

use std::fs::OpenOptions;
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use kiban_omega::sched::PkIoScheduler;

fn percentiles_us(samples: &mut [u64]) -> (f64, f64, f64) {
    samples.sort_unstable();
    let n = samples.len();
    (
        samples[n / 2] as f64 / 1e3,
        samples[(n * 99) / 100] as f64 / 1e3,
        samples[(n * 999) / 1000] as f64 / 1e3,
    )
}

fn main() {
    // Use workspace target/ on real NVMe + dm-crypt + btrfs (NOT tmpfs /tmp!).
    let dir = std::path::PathBuf::from(format!("target/b10_pk_nvme_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let sst_size: usize = 16 * 1024 * 1024; // 16 MiB SST
    let src_path = dir.join("compaction_src.sst");
    let dst_path = dir.join("compaction_dst.sst");
    let fg_path = dir.join("fg_data.sst");

    // Pre-populate 16 MiB source & foreground read files on real NVMe.
    {
        let mut init_buf = vec![0u8; 1024 * 1024];
        for (i, b) in init_buf.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        for path in [&src_path, &fg_path] {
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(path)
                .unwrap();
            for mb in 0..16u64 {
                f.write_all_at(&init_buf, mb * 1024 * 1024).unwrap();
            }
            f.sync_all().unwrap();
        }
    }

    println!("=== B10: Pollaczek-Khinchine I/O Slicing Sweep (Real NVMe + btrfs, 16 MiB BG SSTs) ===");
    println!(
        "{:>12} | {:>10} | {:>10} | {:>10} | {:>12} | {:>8}",
        "Slice Size", "FG p50 us", "FG p99 us", "FG p999 us", "BG MB/s", "Yields"
    );

    let slice_configs: &[(&str, usize)] = &[
        ("16 KiB", 16 * 1024),
        ("64 KiB", 64 * 1024),
        ("256 KiB", 256 * 1024),
        ("1 MiB", 1024 * 1024),
        ("4 MiB", 4 * 1024 * 1024),
        ("Unsliced 16M", 16 * 1024 * 1024),
    ];

    for &(label, slice_bytes) in slice_configs {
        let sched = Arc::new(PkIoScheduler::new(slice_bytes));
        let stop = Arc::new(AtomicBool::new(false));
        let bg_bytes = Arc::new(AtomicU64::new(0));

        let src_f = OpenOptions::new().read(true).open(&src_path).unwrap();
        let dst_f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&dst_path)
            .unwrap();
        let fg_f = OpenOptions::new().read(true).open(&fg_path).unwrap();

        let bg_sched = Arc::clone(&sched);
        let bg_stop = Arc::clone(&stop);
        let bg_cnt = Arc::clone(&bg_bytes);
        let bg_handle = thread::spawn(move || {
            while !bg_stop.load(Ordering::Acquire) {
                let st = bg_sched
                    .copy_sliced(&src_f, 0, &dst_f, 0, sst_size, false)
                    .unwrap();
                bg_cnt.fetch_add(st.bytes_copied as u64, Ordering::Relaxed);
            }
        });

        // Warm up bg thread for 20 ms, then issue 1,500 foreground 4 KiB random reads
        // paced at ~250 us intervals (~375 ms per slice size) so they collide with bg I/O!
        thread::sleep(Duration::from_millis(20));
        let t_start = Instant::now();
        let fg_ops = 1_500usize;
        let mut fg_samples = Vec::with_capacity(fg_ops);
        let mut rbuf = [0u8; 4096];
        let mut rng = 0xB10_5EEDu64;

        for _ in 0..fg_ops {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let blk = ((rng >> 32) as usize % (sst_size / 4096)) as u64;
            let off = blk * 4096;

            let t = Instant::now();
            sched.run_foreground(|| {
                fg_f.read_exact_at(&mut rbuf, off).unwrap();
            });
            fg_samples.push(t.elapsed().as_nanos() as u64);
            // Verify payload byte is non-corrupted
            assert_eq!(rbuf[0], 7);
            thread::sleep(Duration::from_micros(200));
        }

        let elapsed = t_start.elapsed().as_secs_f64();
        stop.store(true, Ordering::Release);
        bg_handle.join().unwrap();

        let (p50, p99, p999) = percentiles_us(&mut fg_samples);
        let mb_s = (bg_bytes.load(Ordering::Relaxed) as f64 / 1e6) / elapsed;
        println!(
            "{:>12} | {:10.1} | {:10.1} | {:10.1} | {:12.1} | {:8}",
            label,
            p50,
            p99,
            p999,
            mb_s,
            sched.total_yields()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
