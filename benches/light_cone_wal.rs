//! Honest real-disk (NVMe + btrfs) benchmarks for A1: Light-Cone Commit (External Synchrony).
//!
//! Measures:
//! 1. Visible `put()` latency (token mode, background batched fdatasync) vs classic durable `put_durable()`.
//! 2. `fdatasync -> output_gate` release wake latency when a thread blocks on `output_gate`.
//! 3. Fraction (%) of `output_gate()` calls already satisfied with synthetic 50 ms / 300 ms / 1000 ms
//!    delays modeling outbound LLM/tool latency.
//! 4. WAL recovery time vs data size (1k, 10k, 50k durable records), verifying 100% payload & crystal recovery.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use kiban_omega::wal::{FileBackend, WalConfig, WalEngine};

fn percentiles_ns(samples: &mut [u64]) -> (u64, u64, u64) {
    samples.sort_unstable();
    let n = samples.len();
    (
        samples[n / 2],
        samples[(n * 99) / 100],
        samples[(n * 999) / 1000],
    )
}

fn main() {
    // Use workspace target/ directory on real NVMe + dm-crypt + btrfs (NOT tmpfs /tmp!).
    let base_dir = std::path::PathBuf::from(format!(
        "target/a1_bench_nvme_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base_dir);
    std::fs::create_dir_all(&base_dir).unwrap();

    println!("=== A1: Visible put() Latency (Light-Cone Token vs Classic Durable put_durable) ===");
    bench_visible_put(&base_dir);

    println!("\n=== A1: fsync -> output_gate Release Delay (blocking wake path) ===");
    bench_fsync_to_gate_release(&base_dir);

    println!("\n=== A1: output_gate Pre-Satisfaction Rate Under Synthetic LLM Delays (50 / 300 / 1000 ms) ===");
    bench_llm_delay_satisfaction(&base_dir);

    println!("\n=== A1: Real-Disk WAL Recovery Time vs Data Size (ValueManifold + CrystalRegistry) ===");
    for &n in &[1_000usize, 10_000, 50_000] {
        bench_recovery(&base_dir, n);
    }

    let _ = std::fs::remove_dir_all(&base_dir);
}

fn bench_visible_put(base_dir: &std::path::Path) {
    let payload = [0xABu8; 64];
    let prefix = b"ag:bench:";

    // 1. Classic durable put (per-op fdatasync on real NVMe + btrfs)
    let dir_dur = base_dir.join("durable");
    let backend_dur = Arc::new(FileBackend::open(&dir_dur, 1).unwrap());
    let eng_dur = Arc::new(WalEngine::new(
        backend_dur,
        WalConfig {
            num_lanes: 1,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(5),
            arena_capacity: 4 * 1024 * 1024,
        },
    ));

    let dur_iters = 100usize;
    let mut dur_samples = Vec::with_capacity(dur_iters);
    for i in 0..dur_iters {
        let key = format!("ag:bench:d{i:06}").into_bytes();
        let t = Instant::now();
        eng_dur
            .put_durable(0, prefix, &key, &payload, Some(i as u64 + 1), Some(b"f"))
            .unwrap();
        dur_samples.push(t.elapsed().as_nanos() as u64);
    }
    let (dp50, dp99, dp999) = percentiles_ns(&mut dur_samples);

    // 2. Light-cone token put (returns immediately with DurabilityToken, bg flusher batches fdatasync)
    let dir_lc = base_dir.join("light_cone");
    let backend_lc = Arc::new(FileBackend::open(&dir_lc, 4).unwrap());
    let eng_lc = Arc::new(WalEngine::new(
        backend_lc,
        WalConfig {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(2),
            arena_capacity: 4 * 1024 * 1024,
        },
    ));
    eng_lc.start_background_flusher();

    let lc_iters = 20_000usize;
    let mut lc_samples = Vec::with_capacity(lc_iters);
    let mut last_tok = Default::default();
    for i in 0..lc_iters {
        let lane = (i % 4) as u16;
        let key = format!("ag:bench:l{i:06}").into_bytes();
        let t = Instant::now();
        let (_, tok) = eng_lc
            .put(lane, prefix, &key, &payload, Some(i as u64 + 1), Some(b"f"))
            .unwrap();
        lc_samples.push(t.elapsed().as_nanos() as u64);
        last_tok = tok;
    }
    let _ = eng_lc.wait_durable(last_tok);
    eng_lc.stop_background_flusher();
    let (lp50, lp99, lp999) = percentiles_ns(&mut lc_samples);

    println!(
        "  Classic put_durable (n={dur_iters:5}): p50 = {:8} ns ({:.3} ms) | p99 = {:8} ns | p999 = {:8} ns",
        dp50,
        dp50 as f64 / 1e6,
        dp99,
        dp999
    );
    println!(
        "  Light-Cone put()    (n={lc_iters:5}): p50 = {:8} ns ({:.4} ms) | p99 = {:8} ns | p999 = {:8} ns | speedup(p50) = {:.1}x",
        lp50,
        lp50 as f64 / 1e6,
        lp99,
        lp999,
        dp50 as f64 / (lp50.max(1) as f64)
    );
}

fn bench_fsync_to_gate_release(base_dir: &std::path::Path) {
    let dir = base_dir.join("gate_wake");
    let backend = Arc::new(FileBackend::open(&dir, 1).unwrap());
    let eng = Arc::new(WalEngine::new(
        backend,
        WalConfig {
            num_lanes: 1,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(5),
            arena_capacity: 1024 * 1024,
        },
    ));
    eng.start_background_flusher();

    let trials = 60usize;
    let mut wake_ns = Vec::with_capacity(trials);
    let mut total_wait_ns = Vec::with_capacity(trials);

    for i in 0..trials {
        let key = format!("ag:w:k{i:04}").into_bytes();
        let (_, tok) = eng
            .put(0, b"ag:w:", &key, b"outbound_msg_payload", Some(i as u64 + 1), None)
            .unwrap();
        let (_, stats) = eng.output_gate(tok, || ());
        if !stats.was_already_durable {
            wake_ns.push(stats.fsync_to_release.as_nanos() as u64);
            total_wait_ns.push(stats.wait_duration.as_nanos() as u64);
        }
    }
    eng.stop_background_flusher();

    if !wake_ns.is_empty() {
        let (wp50, wp99, wp999) = percentiles_ns(&mut wake_ns);
        let (tp50, tp99, _) = percentiles_ns(&mut total_wait_ns);
        println!(
            "  Blocked wakes (n={}): fsync->gate_release p50/p99/p999 = {} / {} / {} ns | total wait p50/p99 = {:.2} / {:.2} ms",
            wake_ns.len(),
            wp50,
            wp99,
            wp999,
            tp50 as f64 / 1e6,
            tp99 as f64 / 1e6
        );
    }
}

fn bench_llm_delay_satisfaction(base_dir: &std::path::Path) {
    let dir = base_dir.join("llm_delays");
    let backend = Arc::new(FileBackend::open(&dir, 2).unwrap());
    let eng = Arc::new(WalEngine::new(
        backend,
        WalConfig {
            num_lanes: 2,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(5),
            arena_capacity: 1024 * 1024,
        },
    ));
    eng.start_background_flusher();

    for &(delay_ms, trials) in &[(50u64, 10usize), (300u64, 5usize), (1000u64, 3usize)] {
        let mut already_satisfied = 0usize;
        let mut max_gate_wait_ns = 0u64;
        for t in 0..trials {
            let key = format!("ag:llm:d{delay_ms}_t{t}").into_bytes();
            let (_, tok) = eng
                .put((t % 2) as u16, b"ag:llm:", &key, b"agent_thought", Some(10), None)
                .unwrap();
            // Simulate outbound LLM call / tool execution latency before releasing output.
            thread::sleep(Duration::from_millis(delay_ms));
            let (_, stats) = eng.output_gate(tok, || ());
            if stats.was_already_durable {
                already_satisfied += 1;
            }
            max_gate_wait_ns = max_gate_wait_ns.max(stats.wait_duration.as_nanos() as u64);
        }
        let pct = (already_satisfied as f64 / trials as f64) * 100.0;
        println!(
            "  Synthetic LLM delay = {:4} ms (n={:2}): {:.1}% gates already satisfied | max gate wait = {} ns",
            delay_ms, trials, pct, max_gate_wait_ns
        );
    }

    eng.stop_background_flusher();
}

fn bench_recovery(base_dir: &std::path::Path, n: usize) {
    let dir = base_dir.join(format!("rec_{n}"));
    let backend = Arc::new(FileBackend::open(&dir, 4).unwrap());
    let eng = WalEngine::new(
        Arc::clone(&backend),
        WalConfig {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 4 * 1024 * 1024,
        },
    );

    let payload = [0xCDu8; 64];
    let prefix = b"ag:rec:";
    let mut ids = Vec::with_capacity(n);
    for i in 0..n {
        let key = format!("ag:rec:k{i:06}").into_bytes();
        let (id, _) = eng
            .put((i % 4) as u16, prefix, &key, &payload, Some(i as u64 + 1), Some(b"f"))
            .unwrap();
        ids.push(id);
    }
    eng.sync_all().unwrap();
    drop(eng);

    let t = Instant::now();
    let rec = WalEngine::recover(backend.as_ref(), 4, 4 * 1024 * 1024, true).unwrap();
    let dt = t.elapsed();

    // Verify 100% of recovered records & crystal count!
    assert_eq!(rec.records_replayed, n);
    assert_eq!(rec.state.crystals.get(prefix).unwrap().count.live(), n as u64);
    assert_eq!(rec.state.manifold.get(ids[0]).unwrap().unwrap(), &payload);
    assert_eq!(rec.state.manifold.get(ids[n - 1]).unwrap().unwrap(), &payload);

    let wal_mb = (rec.frames_replayed * 4096) as f64 / 1e6;
    println!(
        "  N = {:6} ({:5.2} MB WAL, {:4} frames): recovery = {:7.2} ms ({:.1} MB/s, {:.0} rec/s)",
        n,
        wal_mb,
        rec.frames_replayed,
        dt.as_secs_f64() * 1e3,
        wal_mb / dt.as_secs_f64(),
        n as f64 / dt.as_secs_f64()
    );
}
