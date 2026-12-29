//! How long `purge_deleted` takes: `purge_bench <dir> <iterations> [scenario]`. Run it on a real
//! disk; on tmpfs a sync is free.
//!
//! Each round purges a fresh copy of the same store, opened again after it was written.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use kiban_omega::db::{KibanOmega, KibanOmegaOptions};

const AGENTS: u32 = 4;

fn percentile(sorted: &[f64], p: usize) -> f64 {
    sorted[(sorted.len() * p).div_ceil(100).clamp(1, sorted.len()) - 1]
}

fn report(name: &str, mut ms: Vec<f64>) {
    ms.sort_by(f64::total_cmp);
    println!(
        "{name:<34} p50 {:>8.3} ms  p99 {:>8.3} ms  min {:>8.3}  max {:>8.3}  n {}",
        percentile(&ms, 50),
        percentile(&ms, 99),
        ms[0],
        ms[ms.len() - 1],
        ms.len()
    );
}

fn timed(rounds: usize, mut f: impl FnMut() -> io::Result<()>) -> io::Result<Vec<f64>> {
    (0..rounds)
        .map(|_| {
            let start = Instant::now();
            f()?;
            Ok(start.elapsed().as_secs_f64() * 1e3)
        })
        .collect()
}

fn copy(from: &Path, to: &Path) -> io::Result<()> {
    let _ = fs::remove_dir_all(to);
    fs::create_dir(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let mut file = File::create(to.join(entry.file_name()))?;
        file.write_all(&fs::read(entry.path())?)?;
        file.sync_all()?;
    }
    File::open(to)?.sync_all()
}

/// Deletes `deleted` of `total` memories, all of one agent or of one agent per lane.
fn purge(dir: &Path, rounds: usize, name: &str, total: usize, deleted: usize, agents: u32) -> io::Result<()> {
    let (template, store) = (dir.join("template"), dir.join("store"));
    let _ = fs::remove_dir_all(&template);
    let opts = KibanOmegaOptions {
        checkpoint_on_close: false,
        ..Default::default()
    };
    let db = KibanOmega::open(&template, opts.clone())?;
    let mut ids = Vec::new();
    for i in 0..total {
        let agent = i as u32 % agents;
        let text = format!("Record {i} {:016x}", (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        ids.push((agent, db.put_memory_cognitive(agent, &text, &[], &[], 0., 1., 1., None)?.0));
    }
    db.sync_all()?;
    drop(db);
    let mut ms = Vec::new();
    for _ in 0..rounds {
        copy(&template, &store)?;
        let db = KibanOmega::open(&store, opts.clone())?;
        for i in 0..deleted {
            // Not always the same distance, which can miss some of the lanes.
            let (agent, id) = ids[(i * (total / deleted) + i % AGENTS as usize) % total];
            assert!(db.delete_memory(agent, id)?.is_some());
        }
        db.sync_all()?;
        // Not a file: marks the start and the end for a tracer.
        let _ = fs::remove_file("__purge_begin__");
        let start = Instant::now();
        db.purge_deleted()?;
        ms.push(start.elapsed().as_secs_f64() * 1e3);
        let _ = fs::remove_file("__purge_end__");
        drop(db);
    }
    report(name, ms);
    fs::remove_dir_all(&template)?;
    fs::remove_dir_all(&store)
}

/// Repeated purges of one store that stays open.
fn steady(dir: &Path, rounds: usize) -> io::Result<()> {
    let store = dir.join("steady");
    let _ = fs::remove_dir_all(&store);
    let db = KibanOmega::open(&store, KibanOmegaOptions::default())?;
    let mut n = 0;
    let mut put = |count: usize| -> io::Result<Vec<_>> {
        (0..count)
            .map(|_| {
                n += 1;
                Ok(db.put_memory_cognitive(0, &format!("Record {n}"), &[], &[], 0., 1., 1., None)?.0)
            })
            .collect()
    };
    let mut ids = put(2000)?;
    let mut ms = Vec::new();
    for _ in 0..rounds {
        ids.extend(put(200)?);
        for id in ids.iter().step_by(ids.len() / 200).take(200) {
            db.delete_memory(0, *id)?;
        }
        let step = ids.len() / 200;
        let mut at = 0;
        ids.retain(|_| {
            at += 1;
            !((at - 1) % step == 0 && (at - 1) / step < 200)
        });
        db.sync_all()?;
        let _ = fs::remove_file("__purge_begin__");
        let start = Instant::now();
        db.purge_deleted()?;
        ms.push(start.elapsed().as_secs_f64() * 1e3);
        let _ = fs::remove_file("__purge_end__");
    }
    report("same store, 200 new, 200 deleted", ms);
    drop(db);
    fs::remove_dir_all(&store)
}

/// What the drive and file system charge for the operations a purge is made of.
fn floor(dir: &Path, rounds: usize) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let path = dir.join("floor");
    let block = [7u8; 4096];
    let file = File::create(&path)?;
    file.write_all_at(&[1; 1 << 20], 0)?;
    file.sync_all()?;
    let mut at = 0;
    report("fdatasync, 4 KiB overwritten", timed(rounds, || {
        at = (at + 4096) % (1 << 20);
        file.write_all_at(&block, at)?;
        file.sync_data()
    })?);
    let mut end = 1 << 20;
    report("fdatasync, 4 KiB appended", timed(rounds, || {
        end += 4096;
        file.write_all_at(&block, end)?;
        file.sync_data()
    })?);
    report("write temp, fsync, rename, fsync dir", timed(rounds, || {
        let tmp = dir.join("floor.tmp");
        let mut file = File::create(&tmp)?;
        file.write_all(&block)?;
        file.sync_all()?;
        fs::rename(&tmp, &path)?;
        File::open(dir)?.sync_all()
    })?);
    fs::remove_file(path)
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(1).expect("purge_bench <dir> <iterations> [scenario]"));
    let rounds: usize = args.get(2).map_or(30, |n| n.parse().expect("a number"));
    let only = args.get(3).map(String::as_str);
    fs::create_dir_all(dir)?;
    let run = |name: &str| only.is_none_or(|o| o == name);
    if run("floor") {
        floor(dir, rounds * 10)?;
    }
    if run("lane") {
        purge(dir, rounds, "200 of 2,000, one lane", 2000, 200, 1)?;
    }
    if run("lanes") {
        purge(dir, rounds, "200 of 2,000, all four lanes", 2000, 200, AGENTS)?;
    }
    if run("one") {
        purge(dir, rounds, "1 of 2,000, one lane", 2000, 1, 1)?;
    }
    if run("large") {
        purge(dir, rounds, "200 of 100,000, one lane", 100_000, 200, 1)?;
    }
    if run("none") {
        purge(dir, rounds, "nothing deleted", 2000, 0, 1)?;
    }
    if run("steady") {
        steady(dir, rounds)?;
    }
    Ok(())
}
