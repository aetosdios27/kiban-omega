//! The part of tools/powercut that runs inside the virtual machine.
//!
//! power_cut write <db> <ack device> <load> <ram|disk>              runs until the power goes
//! power_cut verify <db> <ack device> <slot> <ram|disk|none> <load>  exits with 0 if all is well
//!
//! The load is `explicit` or `budget` for keys, `memory` or `memory-small` for memories. The
//! last one opens the store with `low_memory`. Neither uses the hot tier, as memories do not.
//!
//! `ram` or `disk` is where the cold tier is. `none` opens without the hot tier.
//!
//! Each thread runs a fixed history on keys of its own: step `i` changes one key and then
//! writes `i` under the thread's counter. Now and then it waits until that is durable and
//! says so on the ack device. After a crash the counter says how far a history got, and
//! everything else follows from it.
//!
//! With memories, each thread is an agent. Step `i` stores memory `i`, then deletes the memories
//! that `deletes` names. The newest memory found says how far a history got.
use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config};
use kiban_omega::manifold::MemoryId;
use kiban_omega::wal::FileBackend;
use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::time::Duration;

const THREADS: u64 = 4;
const PER: u64 = 3000;
const FILLER: u64 = 20_000;

fn mix(i: u64) -> u64 {
    let z = (i ^ (i >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
fn key(i: u64) -> Vec<u8> {
    match i % 3 {
        0 => format!("a{i:06}").into_bytes(),
        1 => format!("user/{:03}/item/{i:08}", i % 50).into_bytes(),
        _ => i.to_be_bytes().to_vec(),
    }
}
/// 0 to 8 bytes, which stay in the hot tier's slots, and longer.
fn value(id: u64) -> Vec<u8> {
    let w = mix(id).to_le_bytes();
    match id % 5 {
        0 => w[..(id / 5 % 9) as usize].to_vec(),
        1 | 2 => w.to_vec(),
        3 => w.repeat(3),
        _ => w.repeat(1 + (id / 5 % 40) as usize),
    }
}
/// Step `i` of thread `t`: which key, and whether it is a delete.
fn step(t: u64, i: u64) -> (u64, bool) {
    let h = mix(t << 40 | i);
    (t * PER + (h >> 8) % PER, h.is_multiple_of(4))
}
fn counter(t: u64) -> Vec<u8> {
    format!("counter/{t}").into_bytes()
}
fn count(db: &KibanOmega<FileBackend>, t: u64) -> u64 {
    db.get(&counter(t))
        .map_or(0, |v| u64::from_le_bytes(v.try_into().unwrap()))
}
/// Small limits, so that draining and checkpoints happen all the time.
fn open(dir: &str, cold: &str) -> KibanOmega<FileBackend> {
    let l0 = PocketL0Config {
        memory_budget: 4 << 20,
        commit_interval: Duration::from_micros(500),
        journal_checkpoint_bytes: 6 << 20,
        huge_pages: false,
        cold_on_disk: cold == "disk",
        ..Default::default()
    };
    let options = KibanOmegaOptions {
        num_lanes: 4,
        checkpoint_every_compactions: 2,
        pocket_l0: (cold != "none").then_some(l0),
        ..Default::default()
    };
    KibanOmega::open(Path::new(dir), options).unwrap()
}

#[repr(align(4096))]
struct Sector([u8; 512]);

fn write(dir: &str, acks: &str, explicit: bool, cold: &str) {
    let acks = std::fs::OpenOptions::new()
        .write(true)
        .custom_flags(libc::O_DIRECT)
        .open(acks)
        .unwrap();
    println!("opening");
    let db = open(dir, cold);
    println!("writing");
    std::thread::scope(|sc| {
        for t in 0..THREADS {
            let (db, acks) = (&db, &acks);
            sc.spawn(move || {
                let mut out = Sector([0; 512]);
                for i in count(db, t) + 1..=u64::MAX {
                    let (k, del) = step(t, i);
                    if del {
                        db.delete(&key(k))
                    } else {
                        db.put(&key(k), &value(t << 40 | i))
                    }
                    .unwrap();
                    let token = db.put(&counter(t), &i.to_le_bytes()).unwrap();
                    if mix(i).is_multiple_of(64) {
                        db.wait_durable(token).unwrap();
                        out.0[..8].copy_from_slice(&i.to_le_bytes());
                        acks.write_all_at(&out.0, t * 512).unwrap();
                    }
                }
            });
        }
        sc.spawn(|| {
            for i in 0..=u64::MAX {
                if explicit {
                    db.drain_to_cold().unwrap();
                } else {
                    // Fills the budget, so that it has to drain by itself.
                    db.put(format!("~filler/{}", i % FILLER).as_bytes(), &[7; 200])
                        .unwrap();
                    if i % 64 != 0 {
                        continue;
                    }
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        sc.spawn(|| {
            loop {
                std::thread::sleep(Duration::from_millis(100));
                db.try_compact().unwrap();
            }
        });
    });
}

fn verify(dir: &str, acks: &str, slot: u64, cold: &str) {
    let mut acked = [0; THREADS as usize * 8];
    std::fs::File::open(acks)
        .unwrap()
        .read_exact_at(&mut acked, slot * 512)
        .unwrap();
    let acked = acked
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_le_bytes(*b));

    let db = open(dir, cold);
    let mut got: BTreeMap<_, _> = db.scan(b"", None, usize::MAX).into_iter().collect();
    got.retain(|k, v| !k.starts_with(b"~filler/") || *v != [7; 200]);
    let mut want = BTreeMap::new();
    let mut steps = 0;
    for (t, ack) in (0..THREADS).zip(acked) {
        let n = count(&db, t);
        assert!(
            n >= ack,
            "LOST: thread {t} is at step {n}, but {ack} was confirmed"
        );
        steps += n;
        if n > 0 {
            want.insert(counter(t), n.to_le_bytes().to_vec());
        }
        let last: BTreeMap<_, _> = (1..=n).map(|i| (step(t, i).0, i)).collect();
        for (k, i) in last {
            if !step(t, i).1 {
                want.insert(key(k), value(t << 40 | i));
            }
        }
        // The power may have gone between the two writes of the next step.
        let (k, del) = step(t, n + 1);
        let next = (!del).then(|| value(t << 40 | (n + 1)));
        if got.get(&key(k)) == next.as_ref() {
            match next {
                Some(v) => want.insert(key(k), v),
                None => want.remove(&key(k)),
            };
        }
    }
    let wrong = got.iter().filter(|(k, v)| want.get(*k) != Some(v)).count();
    let missing = want.keys().filter(|k| !got.contains_key(*k)).count();
    assert!(
        wrong + missing == 0,
        "WRONG: {wrong} keys have a wrong value, {missing} are missing"
    );
    // Point reads take another way than the scan.
    let all = (0..THREADS * PER).map(key);
    assert!(
        all.into_iter().all(|k| db.get(&k).as_ref() == want.get(&k)),
        "WRONG: get and scan disagree"
    );
    println!("steps {steps} keys {}", got.len());
}

const KEEP: u64 = 1500;
const FACTS: u64 = 40;

fn text(t: u64, i: u64) -> String {
    let h = mix(t << 40 | i);
    let filler = format!(" {h:016x}").repeat((h % 30) as usize);
    format!("note{t}x{i} agent {t} learned this in step {i}{filler}")
}
fn embedding(t: u64, i: u64) -> Vec<f32> {
    (0..16).map(|d| (mix(mix(t << 40 | i) ^ d) % 2001) as f32 / 1000.0 - 1.0).collect()
}
/// A third of the memories are versions of a fact.
fn fact(t: u64, i: u64) -> Option<String> {
    i.is_multiple_of(3).then(|| format!("fact/{}", mix(t << 40 | i) % FACTS))
}
fn deletes(i: u64) -> impl Iterator<Item = u64> {
    let recent = (i.is_multiple_of(7) && i > 3).then(|| i - 3);
    let old = i.checked_sub(KEEP).filter(|&j| j > 0 && !(j + 3).is_multiple_of(7));
    recent.into_iter().chain(old)
}
fn open_memories(dir: &str, load: &str) -> KibanOmega<FileBackend> {
    let options = KibanOmegaOptions {
        num_lanes: 4,
        checkpoint_every_compactions: 2,
        low_memory: load == "memory-small",
        ..Default::default()
    };
    KibanOmega::open(Path::new(dir), options).unwrap()
}
/// The memories in the store, by thread and step. Each has to be one that was written.
fn memories(db: &KibanOmega<FileBackend>) -> Vec<BTreeMap<u64, MemoryId>> {
    let mut all = vec![BTreeMap::new(); THREADS as usize];
    for (agent, id, dims) in db.embedding_dims() {
        let got = db.get_id(id).expect("WRONG: a memory cannot be read");
        let got = got.expect("WRONG: a search record has no text");
        let got = String::from_utf8(got).expect("WRONG: a text is garbled");
        let i = got.split([' ', 'x']).nth(1).and_then(|i| i.parse().ok());
        let i = i.unwrap_or_else(|| panic!("WRONG: a text is garbled: {got}"));
        let t = u64::from(agent);
        assert!(t < THREADS && got == text(t, i) && dims == 16, "WRONG: agent {t}, step {i}");
        assert!(all[t as usize].insert(i, id).is_none(), "WRONG: step {i} of {t} is there twice");
    }
    all
}

fn write_memories(dir: &str, acks: &str, load: &str) {
    let acks =
        std::fs::OpenOptions::new().write(true).custom_flags(libc::O_DIRECT).open(acks).unwrap();
    println!("opening");
    let db = open_memories(dir, load);
    let found = memories(&db);
    println!("writing");
    std::thread::scope(|sc| {
        for (t, mut ids) in (0..THREADS).zip(found) {
            let (db, acks) = (&db, &acks);
            sc.spawn(move || {
                let agent = t as u32;
                let mut out = Sector([0; 512]);
                let mut tokens = Vec::new();
                let last = ids.last_key_value().map_or(0, |(i, _)| *i);
                // The power may have gone before the last step had deleted everything.
                for i in last.max(1)..=u64::MAX {
                    if i > last {
                        let (at, fact) = (i as f64, fact(t, i));
                        let (id, token) = db
                            .put_memory_bitemporal(
                                agent, &text(t, i), &embedding(t, i), &["kiban"], 1e-5, 1.0, at,
                                fact.as_deref(), Bitemporal::point(at),
                            )
                            .unwrap();
                        ids.insert(i, id);
                        tokens.push(token);
                    }
                    for j in deletes(i) {
                        if let Some(id) = ids.remove(&j) {
                            tokens.push(db.delete_memory(agent, id).unwrap().expect("it was there"));
                        }
                    }
                    if i > last && mix(i).is_multiple_of(16) {
                        for token in tokens.drain(..) {
                            db.wait_durable(token).unwrap();
                        }
                        out.0[..8].copy_from_slice(&i.to_le_bytes());
                        acks.write_all_at(&out.0, t * 512).unwrap();
                    }
                }
            });
        }
        sc.spawn(|| {
            for i in 1..=u64::MAX {
                std::thread::sleep(Duration::from_millis(100));
                if i.is_multiple_of(4) { db.purge_deleted() } else { db.try_compact() }.unwrap();
            }
        });
    });
}

fn verify_memories(dir: &str, acks: &str, slot: u64, load: &str) {
    let mut acked = [0; THREADS as usize * 8];
    std::fs::File::open(acks).unwrap().read_exact_at(&mut acked, slot * 512).unwrap();
    let acked = acked.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b));
    let db = open_memories(dir, load);
    let (mut steps, mut kept, mut confirmed) = (0, 0, 0);
    for ((t, ack), got) in (0..THREADS).zip(acked).zip(memories(&db)) {
        let agent = t as u32;
        let n = got.last_key_value().map_or(0, |(i, _)| *i);
        assert!(n >= ack, "LOST: agent {t} is at step {n}, but {ack} was confirmed");
        let mut want: BTreeSet<u64> = (n.saturating_sub(KEEP) + 1..=n)
            .filter(|j| !(j + 3).is_multiple_of(7) || j + 3 > n)
            .collect();
        // The last step may not have deleted everything, unless it was confirmed.
        if n > ack {
            want.extend(deletes(n).filter(|j| got.contains_key(j)));
        }
        let missing: Vec<_> = want.iter().filter(|j| !got.contains_key(j)).collect();
        let back: Vec<_> = got.keys().filter(|j| !want.contains(j)).collect();
        assert!(missing.is_empty(), "LOST: agent {t} at step {n}, {ack} confirmed, without {missing:?}");
        assert!(back.is_empty(), "BACK: agent {t} at step {n}, {ack} confirmed, still has {back:?}");
        steps += n;
        kept += got.len();
        confirmed += got.range(..=ack).count();

        let current: BTreeMap<_, _> =
            got.keys().filter_map(|&i| Some((fact(t, i)?, i))).collect();
        for (&i, &id) in &got {
            let old = fact(t, i).is_some_and(|f| current[&f] != i);
            assert!(db.is_superseded(agent, id) == old, "WRONG: agent {t}, step {i}, replaced: {}", !old);
        }
        // Search has to find them too. The newest ones are the likeliest to be missing.
        let current = got.iter().filter(|(i, id)| **i <= ack && !db.is_superseded(agent, **id));
        for (nth, (&i, &id)) in current.rev().enumerate() {
            if nth < 20 || nth.is_multiple_of(50) {
                let hits = db.search_cognitive(
                    agent, &format!("note{t}x{i}"), &embedding(t, i), n as f64, 1, HybridWeights::default(),
                );
                assert!(hits.first().is_some_and(|h| h.memory_id == id), "WRONG: search misses {t}, {i}");
            }
        }
    }
    println!("steps {steps} memories {kept} confirmed {confirmed}");
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "write" if a[4].starts_with("memory") => write_memories(&a[2], &a[3], &a[4]),
        "verify" if a.get(6).is_some_and(|l| l.starts_with("memory")) => {
            verify_memories(&a[2], &a[3], a[4].parse().unwrap(), &a[6])
        }
        "write" => write(&a[2], &a[3], a[4] == "explicit", &a[5]),
        "verify" => verify(&a[2], &a[3], a[4].parse().unwrap(), &a[5]),
        _ => panic!("write or verify"),
    }
}
