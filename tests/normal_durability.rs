//! `Durability::Normal` against a real `SIGKILL`: whatever was acknowledged is there afterwards.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use kiban_omega::cognitive::HybridWeights;
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::wal::{Durability, FileBackend};

const DIR: &str = "KIBAN_NORMAL_DURABILITY_DIR";
const WRITERS: u32 = 4;

fn options(round: u32) -> KibanOmegaOptions {
    KibanOmegaOptions {
        num_lanes: 2,
        enable_parity: !round.is_multiple_of(2),
        low_memory: round % 4 >= 2,
        checkpoint_every_compactions: 1,
        arena_capacity: 64 * 1024,
        ..Default::default()
    }
}

fn embedding(i: u32) -> Vec<f32> {
    (0..32).map(|j| ((i * 31 + j * 17) % 101) as f32 - 50.0).collect()
}

/// The process that gets killed. It never stops by itself.
#[test]
#[ignore = "started by the other test"]
fn writer() {
    let Ok(dir) = std::env::var(DIR) else { return };
    let round: u32 = std::env::var("KIBAN_ROUND").unwrap().parse().unwrap();
    let db = KibanOmega::open(Path::new(&dir), options(round)).unwrap();
    std::thread::scope(|s| {
        for w in 0..WRITERS {
            let db = &db;
            s.spawn(move || {
                for i in 0..u32::MAX {
                    let text = format!("round {round} writer {w} memory {i} {}", "x".repeat(i as usize * 37 % 5000));
                    let ack = if i.is_multiple_of(3) {
                        let token = db.put_key(w as u16 % 2, text.as_bytes(), &i.to_le_bytes()).unwrap();
                        db.commit(token, Durability::Normal).unwrap();
                        format!("key {text}\n")
                    } else {
                        let (id, token) = db
                            .put_memory_cognitive(w, &text, &embedding(i), &[], 0.0, 1.0, i.into(), None)
                            .unwrap();
                        db.commit(token, Durability::Normal).unwrap();
                        format!("memory {} {w} {text}\n", id.0)
                    };
                    // One write, so that lines of several writers do not mix.
                    std::io::stderr().write_all(ack.as_bytes()).unwrap();
                }
            });
        }
        s.spawn(|| {
            loop {
                db.try_compact().unwrap();
            }
        });
    });
}

fn check(db: &KibanOmega<FileBackend>, acks: &[String]) {
    let mut last = HashMap::new();
    for ack in acks {
        let (kind, rest) = ack.split_once(' ').unwrap();
        if kind == "key" {
            assert!(db.get_key(rest.as_bytes()).is_some(), "lost {ack:.60}");
            continue;
        }
        let mut parts = rest.splitn(3, ' ');
        let mut next = || parts.next().unwrap();
        let (id, agent, text) = (MemoryId(next().parse().unwrap()), next().parse::<u32>().unwrap(), next());
        assert_eq!(db.get_id(id).unwrap().as_deref(), Some(text.as_bytes()), "lost {ack:.60}");
        last.insert(agent, (id, text));
    }
    // And the search index has them.
    for (agent, (id, text)) in last {
        let i: u32 = text.split(' ').nth(5).unwrap().parse().unwrap();
        let hits = db.search_cognitive(agent, text, &embedding(i), 1e6, 200, HybridWeights::default());
        assert!(hits.iter().any(|h| h.memory_id == id), "not found: {text:.60}");
    }
}

#[test]
fn nothing_acknowledged_is_lost_to_sigkill() {
    let dir = std::env::temp_dir().join(format!("kiban-normal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let mut acks: Vec<String> = Vec::new();
    for round in 0..8 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["writer", "--exact", "--ignored", "--nocapture"])
            .env(DIR, &dir)
            .env("KIBAN_ROUND", round.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stderr.take().unwrap());
        let before = acks.len();
        let mut line = Vec::new();
        while lines.read_until(b'\n', &mut line).unwrap() > 0 {
            // The last one may be cut off, and then it is no acknowledgment.
            if line.pop() == Some(b'\n') {
                acks.push(String::from_utf8(std::mem::take(&mut line)).unwrap());
            }
            line.clear();
            // What else is in the pipe by then still counts.
            if acks.len() == before + 150 * (round as usize + 1) {
                child.kill().unwrap();
            }
        }
        assert!(!child.wait().unwrap().success());
        assert!(acks.len() > before + 100, "the writer stopped by itself: {:?}", acks.last());
        // With and without low memory, whatever it was written with.
        check(&KibanOmega::open(&dir, options(round + 2)).unwrap(), &acks);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
