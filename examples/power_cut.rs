//! The part of tools/powercut that runs inside the virtual machine.
//!
//! power_cut write <db> <ack device> <explicit|budget> <ram|disk>  runs until the power goes
//! power_cut verify <db> <ack device> <slot> <ram|disk|none>       exits with 0 if all is well
//!
//! The last argument is where the cold tier is. `none` opens without the hot tier.
//!
//! Each thread runs a fixed history on keys of its own: step `i` changes one key and then
//! writes `i` under the thread's counter. Now and then it waits until that is durable and
//! says so on the ack device. After a crash the counter says how far a history got, and
//! everything else follows from it.
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config};
use kiban_omega::wal::FileBackend;
use std::collections::BTreeMap;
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "write" => write(&a[2], &a[3], a[4] == "explicit", &a[5]),
        "verify" => verify(&a[2], &a[3], a[4].parse().unwrap(), &a[5]),
        _ => panic!("write or verify"),
    }
}
