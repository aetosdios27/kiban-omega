//! A small workload for `tools/unsynced/purge.sh`.
//!
//! `purge_probe write DIR` writes durable keys, deletes a memory and purges it (which rotates
//! the active lane), then writes and confirms more keys. Every `saved i` print is an
//! acknowledgement that key `k{i}` must survive a crash.
//!
//! `purge_probe check DIR MARKS` opens the store and verifies every acknowledged key.
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::wal::{DurabilityToken, FileBackend};
use std::io::Write;
use std::path::Path;

fn open(dir: &Path) -> std::io::Result<KibanOmega<FileBackend>> {
    KibanOmega::open(dir, KibanOmegaOptions { num_lanes: 1, ..Default::default() })
}

fn value(i: u32) -> Vec<u8> {
    format!("value-{i}-{}", "x".repeat(800)).into_bytes()
}

fn put(db: &KibanOmega<FileBackend>, i: u32) -> std::io::Result<DurabilityToken> {
    db.put(format!("k{i}").as_bytes(), &value(i))
}

fn write(dir: &Path) -> std::io::Result<()> {
    let db = open(dir)?;
    let mut out = std::io::stdout();
    let mut save = |i: u32| -> std::io::Result<()> {
        let token = put(&db, i)?;
        db.wait_durable(token)?;
        writeln!(out, "saved {i}")?;
        out.flush()
    };
    for i in 0..3 {
        save(i)?;
    }
    let (id, token) = db.put_memory_cognitive(
        1,
        "deleted memory text",
        &[1.0, 0.0],
        &[],
        1e-6,
        1.0,
        100.0,
        None,
    )?;
    db.wait_durable(token)?;
    if let Some(token) = db.delete_memory(1, id)? {
        db.wait_durable(token)?;
    }
    db.purge_deleted()?;
    for i in 3..5 {
        save(i)?;
    }
    Ok(())
}

fn check(dir: &Path, marks_path: &Path) -> std::io::Result<()> {
    let marks = std::fs::read_to_string(marks_path)?;
    let db = open(dir)?;
    for line in marks.lines() {
        let Some(i) = line.strip_prefix("saved ").and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        if db.get(format!("k{i}").as_bytes()).as_deref() != Some(value(i).as_slice()) {
            return Err(std::io::Error::other(format!("saved key k{i} is missing or wrong")));
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(&args[2]);
    let result = match args[1].as_str() {
        "write" => write(dir),
        "check" => check(dir, Path::new(&args[3])),
        _ => panic!("usage: purge_probe write DIR | check DIR MARKS"),
    };
    if let Err(err) = result {
        eprintln!("{err}");
        std::process::exit(1);
    }
}
