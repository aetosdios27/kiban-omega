//! Blocks of the log go bad and parity cannot repair them. That must not look like the end of the
//! log: opening would cut off every save that comes after.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::wal::FRAME_SIZE;

const SAVES: u32 = 120;

fn options(parity: bool, checkpoint: bool) -> KibanOmegaOptions {
    KibanOmegaOptions {
        num_lanes: 1,
        enable_parity: parity,
        checkpoint_on_close: checkpoint,
        ..KibanOmegaOptions::default()
    }
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let at = std::env::temp_dir().join(format!("kiban-damaged-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&at);
        Self(at)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn key(i: u32) -> Vec<u8> {
    format!("key {i:05}").into_bytes()
}
fn value(i: u32) -> Vec<u8> {
    // Some take more than one frame.
    vec![i as u8; if i % 17 == 3 { 9000 } else { 900 }]
}

/// Saves `from..to`, and waits for each to be on the disk.
fn save(dir: &Path, opts: KibanOmegaOptions, from: u32, to: u32) {
    let db = KibanOmega::open(dir, opts).unwrap();
    for i in from..to {
        let token = db.put(&key(i), &value(i)).unwrap();
        db.wait_durable(token).unwrap();
    }
    db.sync_all().unwrap();
}

type Files = BTreeMap<PathBuf, Vec<u8>>;

fn files(dir: &Path) -> Files {
    let all = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path());
    all.filter(|p| p.is_file()).map(|p| (p.clone(), std::fs::read(&p).unwrap())).collect()
}

fn put_back(dir: &Path, all: &Files) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    for (path, bytes) in all {
        std::fs::write(path, bytes).unwrap();
    }
}

/// Damages `run` blocks from each block on, and opens the store. Returns how often it refused.
fn damage_each(dir: &Path, opts: impl Fn() -> KibanOmegaOptions, run: usize, skip: usize) -> usize {
    let good = files(dir);
    let log = dir.join("wal_lane_00.log");
    let blocks = good[&log].len() / FRAME_SIZE;
    assert!(blocks > skip + 20, "{blocks} blocks");
    let mut refused = 0;
    for at in skip..=blocks - run {
        let mut bad = good.clone();
        for b in at..at + run {
            bad.get_mut(&log).unwrap()[b * FRAME_SIZE + 100] ^= 1;
        }
        put_back(dir, &bad);
        match KibanOmega::open(dir, opts()) {
            Err(e) => {
                assert_eq!(e.kind(), std::io::ErrorKind::InvalidData, "{e}");
                assert!(e.to_string().contains("wal_lane_00.log is damaged at byte"), "{e}");
                refused += 1;
                let now = files(dir);
                for (path, bytes) in &bad {
                    assert!(now.get(path) == Some(bytes), "block {at}: refused, and changed {path:?}");
                }
            }
            Ok(db) => {
                let lost: Vec<u32> = (0..SAVES).filter(|&i| db.get(&key(i)) != Some(value(i))).collect();
                // Nothing is written after the last sync, so nothing can tell that the last
                // frame was there. With one bad block an older version of it is left, which has
                // all but the last save. With two there is none, and it holds up to four.
                let at_the_end = at + run + 4 > blocks;
                let may_lose = if run == 1 { 1 } else { 4 };
                assert!(
                    lost.is_empty() || at_the_end && lost[0] >= SAVES - may_lose,
                    "block {at} of {blocks}: saves {lost:?} lost without an error"
                );
            }
        }
    }
    put_back(dir, &good);
    refused
}

#[test]
fn one_bad_block_without_parity() {
    let dir = Dir::new("plain");
    save(&dir.0, options(false, false), 0, SAVES);
    assert!(damage_each(&dir.0, || options(false, false), 1, 0) > 20);
}

#[test]
fn two_bad_blocks_with_parity() {
    let dir = Dir::new("parity");
    save(&dir.0, options(true, false), 0, SAVES);
    assert!(damage_each(&dir.0, || options(true, false), 2, 0) > 10);
}

#[test]
fn damage_from_before_the_last_open() {
    let dir = Dir::new("reopened");
    save(&dir.0, options(false, false), 0, SAVES - 1);
    save(&dir.0, options(false, false), SAVES - 1, SAVES);
    assert!(damage_each(&dir.0, || options(false, false), 1, 0) > 20);
}

#[test]
fn damage_after_a_checkpoint() {
    let dir = Dir::new("checkpoint");
    save(&dir.0, options(false, true), 0, SAVES / 2);
    let before = files(&dir.0)[&dir.0.join("wal_lane_00.log")].len() / FRAME_SIZE;
    save(&dir.0, options(false, false), SAVES / 2, SAVES);
    assert!(dir.0.join("kiban_omega.ckpt").exists());
    assert!(damage_each(&dir.0, || options(false, false), 1, before) > 10);
}
