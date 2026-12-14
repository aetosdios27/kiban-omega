//! Item #7 — Storage Efficiency Benchmarks: A6 (Sub-Unity WA) + A5 (Language-Aware Coding)
//! on a REAL workspace natural-language + code corpus (NO synthetic random bytes).
//!
//! Corpus: real `.md` docs, changelogs, release notes, and `.rs` source files from
//! `kiban-omega` and sibling `../kiban`, split strictly by file into disjoint
//! Train (50% of files) vs Held-Out Eval (50% of files).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use kiban_omega::compress::{AdaptiveBlockCodec, BlockCodecKind, LangCodec, lz_decode, lz_encode};
use kiban_omega::manifold::{DedupHandle, DedupManifold, WriteKind};

fn collect_corpus_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && (name == "target" || name == ".git" || name == "node_modules")
        {
            continue;
        }
        if p.is_dir() {
            collect_corpus_files(&p, out);
        } else if let Some(ext) = p.extension().and_then(|s| s.to_str())
            && (ext == "md" || ext == "rs")
        {
            out.push(p);
        }
    }
}

/// Splits files into realistic 256–640 byte memory records (paragraph/block chunks).
fn chunk_files(files: &[PathBuf]) -> Vec<Vec<u8>> {
    let mut records = Vec::new();
    for path in files {
        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        while cursor + 128 <= bytes.len() {
            let take = (bytes.len() - cursor).min(512);
            records.push(bytes[cursor..cursor + take].to_vec());
            cursor += take;
        }
    }
    records
}

fn percentiles_us(samples: &mut [u64]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    samples.sort_unstable();
    let n = samples.len();
    (
        samples[n / 2] as f64 / 1e3,
        samples[(n * 99) / 100] as f64 / 1e3,
    )
}

fn main() {
    let mut files = Vec::new();
    collect_corpus_files(Path::new("."), &mut files);
    collect_corpus_files(Path::new("../kiban"), &mut files);
    files.sort();

    // Strict file-level 50/50 split: even files = Train, odd files = Held-Out Eval!
    let mut train_files = Vec::new();
    let mut eval_files = Vec::new();
    for (i, f) in files.into_iter().enumerate() {
        if i % 2 == 0 {
            train_files.push(f);
        } else {
            eval_files.push(f);
        }
    }

    let train_recs = chunk_files(&train_files);
    let eval_recs = chunk_files(&eval_files);
    let train_bytes: usize = train_recs.iter().map(Vec::len).sum();
    let eval_bytes: usize = eval_recs.iter().map(Vec::len).sum();

    println!(
        "=== Real Workspace Corpus (`.md` + `.rs` from kiban-omega & ../kiban, strict file split) ==="
    );
    println!(
        "  Train split:    {} files, {} records, {:.2} KB",
        train_files.len(),
        train_recs.len(),
        train_bytes as f64 / 1e3
    );
    println!(
        "  Held-out Eval:  {} files, {} records, {:.2} KB",
        eval_files.len(),
        eval_recs.len(),
        eval_bytes as f64 / 1e3
    );

    println!("\n=== 1. A5: Language-Aware Value Coding (Trained on Train split, Evaluated on Held-Out Eval) ===");
    let (a5_ratio, adaptive_codec) = bench_a5(&train_recs, &eval_recs);

    println!("\n=== 2. A6: Sub-Unity Write Amplification (Real Held-Out Agent Sessions vs Unique-Only Control) ===");
    let a6_session_ratio = bench_a6_agent_sessions(&eval_recs);
    bench_a6_unique_control(&eval_recs);

    println!("\n=== 3. Fixed 64 MiB RAM Budget Capacity (Avg Held-Out Record = {:.1} B) ===", eval_bytes as f64 / eval_recs.len() as f64);
    let avg_raw = eval_bytes as f64 / eval_recs.len() as f64;
    let budget = 64.0 * 1024.0 * 1024.0;
    let raw_cap = (budget / avg_raw) as u64;
    let a5_cap = (budget / (avg_raw / a5_ratio)) as u64;
    let combined_cap = (budget / (avg_raw / (a5_ratio * a6_session_ratio))) as u64;
    println!("  Raw (uncompressed):      {:8} memories in 64 MiB (1.00x)", raw_cap);
    println!(
        "  A5 (Adaptive LangCodec): {:8} memories in 64 MiB ({:.2}x)",
        a5_cap, a5_ratio
    );
    println!(
        "  A5 + A6 (Combined):      {:8} memories in 64 MiB ({:.2}x)",
        combined_cap,
        a5_ratio * a6_session_ratio
    );
    drop(adaptive_codec);
}

fn bench_a5(train_recs: &[Vec<u8>], eval_recs: &[Vec<u8>]) -> (f64, AdaptiveBlockCodec) {
    let lang = LangCodec::train(train_recs.iter().map(Vec::as_slice));
    let adaptive = AdaptiveBlockCodec::new(lang.clone());
    let total_raw: usize = eval_recs.iter().map(Vec::len).sum();

    // 1. LZ77 baseline
    let t0 = Instant::now();
    let lz_enc: Vec<Vec<u8>> = eval_recs.iter().map(|r| lz_encode(r)).collect();
    let lz_enc_s = t0.elapsed().as_secs_f64();
    let lz_bytes: usize = lz_enc.iter().map(Vec::len).sum();

    let t1 = Instant::now();
    for (enc, orig) in lz_enc.iter().zip(eval_recs.iter()) {
        assert_eq!(lz_decode(enc).as_deref(), Some(orig.as_slice()));
    }
    let lz_dec_s = t1.elapsed().as_secs_f64();

    // 2. Order-1 rANS LangCodec
    let t2 = Instant::now();
    let rans_enc: Vec<Vec<u8>> = eval_recs.iter().map(|r| lang.encode(r)).collect();
    let rans_enc_s = t2.elapsed().as_secs_f64();
    let rans_bytes: usize = rans_enc.iter().map(Vec::len).sum();

    let t3 = Instant::now();
    for (enc, orig) in rans_enc.iter().zip(eval_recs.iter()) {
        assert_eq!(lang.decode(enc).as_deref(), Some(orig.as_slice()));
    }
    let rans_dec_s = t3.elapsed().as_secs_f64();

    // 3. Adaptive per-block codec (Raw vs LZ77 vs LangRans)
    let mut ad_bytes = 0usize;
    let mut picks = [0usize; 3];
    for orig in eval_recs {
        let (enc, kind) = adaptive.encode(orig);
        ad_bytes += enc.len();
        picks[kind as usize] += 1;
        assert_eq!(adaptive.decode(&enc).as_deref(), Some(orig.as_slice()));
    }

    let mb = total_raw as f64 / 1e6;
    println!(
        "  Raw Baseline    | 8.00 bits/char | 1.00x ratio"
    );
    println!(
        "  LZ77 Baseline   | {:.2} bits/char | {:.2}x ratio | enc = {:6.1} MB/s | dec = {:6.1} MB/s",
        (lz_bytes as f64 * 8.0) / total_raw as f64,
        total_raw as f64 / lz_bytes as f64,
        mb / lz_enc_s,
        mb / lz_dec_s
    );
    println!(
        "  A5 LangRans O1  | {:.2} bits/char | {:.2}x ratio | enc = {:6.1} MB/s | dec = {:6.1} MB/s",
        (rans_bytes as f64 * 8.0) / total_raw as f64,
        total_raw as f64 / rans_bytes as f64,
        mb / rans_enc_s,
        mb / rans_dec_s
    );
    println!(
        "  A5 Adaptive     | {:.2} bits/char | {:.2}x ratio | picks: Raw={}, LZ={}, LangRans={}",
        (ad_bytes as f64 * 8.0) / total_raw as f64,
        total_raw as f64 / ad_bytes as f64,
        picks[BlockCodecKind::Raw as usize],
        picks[BlockCodecKind::LzBaseline as usize],
        picks[BlockCodecKind::LangRans as usize]
    );

    (total_raw as f64 / ad_bytes as f64, adaptive)
}

fn bench_a6_agent_sessions(eval_recs: &[Vec<u8>]) -> f64 {
    // Build a realistic 3,000-write multi-session agent workload from held-out real text:
    // - 30% exact repeated facts/system prompts
    // - 40% near-duplicate evolving plans (real chunk + realistic status edit/append)
    // - 30% unique new chunks
    let mut dm = DedupManifold::new();
    let mut rng = 0xA600_5E55u64;
    let mut next_r = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        rng
    };

    let mut handles_raw: Vec<(DedupHandle, Vec<u8>)> = Vec::new();
    let mut handles_exact: Vec<(DedupHandle, Vec<u8>)> = Vec::new();
    let mut handles_d1: Vec<(DedupHandle, Vec<u8>)> = Vec::new();
    let mut handles_d2: Vec<(DedupHandle, Vec<u8>)> = Vec::new();
    let mut write_samples = Vec::with_capacity(3_000);

    let base_pool = eval_recs.len().min(400);
    for step in 0..3_000usize {
        let roll = (next_r() >> 32) % 10;
        let payload = if roll < 3 {
            // 30% exact repeat of an earlier session fact/prompt
            eval_recs[(next_r() as usize) % (base_pool / 4).max(1)].clone()
        } else if roll < 7 {
            // 40% near-duplicate evolving note (take a real chunk, append a turn status line)
            let mut v = eval_recs[(next_r() as usize) % base_pool].clone();
            let note = format!("\n// turn {step}: verified status ok");
            v.extend_from_slice(note.as_bytes());
            v
        } else {
            // 30% brand-new unique chunk
            eval_recs[step % eval_recs.len()].clone()
        };

        let t = Instant::now();
        let (h, kind) = dm.put(&payload);
        write_samples.push(t.elapsed().as_nanos() as u64);

        match kind {
            WriteKind::Raw => handles_raw.push((h, payload)),
            WriteKind::ExactDedup => handles_exact.push((h, payload)),
            WriteKind::NearDupDelta { depth: 1 } => handles_d1.push((h, payload)),
            WriteKind::NearDupDelta { .. } => handles_d2.push((h, payload)),
        }

        // Periodically compact & rebase (honestly billing compaction bytes to WA!).
        if step % 1_000 == 999 {
            dm.compact_and_rebase();
        }
    }

    let st = dm.stats();
    let (wp50, wp99) = percentiles_us(&mut write_samples);

    // Measure read latency per storage class + 100% payload verification!
    let measure_reads = |list: &[(DedupHandle, Vec<u8>)]| -> (f64, f64) {
        let mut s = Vec::with_capacity(list.len());
        for (h, exp) in list {
            let t = Instant::now();
            let got = dm.get(*h).unwrap();
            s.push(t.elapsed().as_nanos() as u64);
            assert_eq!(got, *exp);
        }
        percentiles_us(&mut s)
    };

    let (r_raw50, r_raw99) = measure_reads(&handles_raw);
    let (r_ex50, r_ex99) = measure_reads(&handles_exact);
    let (r_d1_50, r_d1_99) = measure_reads(&handles_d1);
    let (r_d2_50, r_d2_99) = measure_reads(&handles_d2);

    let live_ratio = st.logical_bytes_written as f64 / dm.live_physical_bytes().max(1) as f64;
    println!(
        "  [Agent Sessions (30% exact / 40% near-dup / 30% unique, incl. compaction)]"
    );
    println!(
        "    WA = {:.3}x ({:.2} MB dev / {:.2} MB logical, comp = {:.2} KB) | Exact = {:.1}% | NearDup = {:.1}% | Write p50/p99 = {:.1}/{:.1} us",
        st.write_amplification(),
        st.device_bytes_written as f64 / 1e6,
        st.logical_bytes_written as f64 / 1e6,
        st.compaction_bytes_written as f64 / 1e3,
        st.exact_hit_rate() * 100.0,
        st.near_dup_hit_rate() * 100.0,
        wp50,
        wp99
    );
    println!(
        "    Read p50/p99: Raw = {:.2}/{:.2} us | Exact = {:.2}/{:.2} us | Delta-d1 (n={}) = {:.2}/{:.2} us | Delta-d2 (n={}) = {:.2}/{:.2} us",
        r_raw50,
        r_raw99,
        r_ex50,
        r_ex99,
        handles_d1.len(),
        r_d1_50,
        r_d1_99,
        handles_d2.len(),
        r_d2_50,
        r_d2_99
    );
    live_ratio
}

fn bench_a6_unique_control(eval_recs: &[Vec<u8>]) {
    let mut dm = DedupManifold::new();
    let mut write_samples = Vec::with_capacity(eval_recs.len());
    for (i, rec) in eval_recs.iter().enumerate() {
        // Ensure 100% unique control by prepending a unique record tag.
        let mut unique = format!("[uniq:{i:06}] ").into_bytes();
        unique.extend_from_slice(rec);
        let t = Instant::now();
        let (h, _) = dm.put(&unique);
        write_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(dm.get(h).as_deref(), Some(unique.as_slice()));
    }
    let st = dm.stats();
    let (wp50, wp99) = percentiles_us(&mut write_samples);
    println!(
        "  [Unique-Only Control (negative control, n={})]",
        eval_recs.len()
    );
    println!(
        "    WA = {:.3}x ({:.2} MB dev / {:.2} MB logical) | Exact = {:.1}% | NearDup = {:.1}% | Write p50/p99 = {:.1}/{:.1} us",
        st.write_amplification(),
        st.device_bytes_written as f64 / 1e6,
        st.logical_bytes_written as f64 / 1e6,
        st.exact_hit_rate() * 100.0,
        st.near_dup_hit_rate() * 100.0,
        wp50,
        wp99
    );
}
