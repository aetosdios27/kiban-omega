//! What is on disk after closing, checkpointing and damage.
mod common;
use common::*;
use kiban_pocket::hash::mix;
use kiban_pocket::{Config, Engine, Op, log};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::time::{Duration, Instant};

type Map = BTreeMap<Vec<u8>, Vec<u8>>;

/// The state on disk, read without an engine. `None` if recovery refuses.
fn on_disk(d: &Dir) -> Option<(u64, bool, Map)> {
    let f = log::recover(&d.0, 4).ok()?;
    let mut m = Map::new();
    if let Some(c) = &f.checkpoint {
        for i in 0..c.chunks() {
            c.read(i, |k, v| assert!(m.insert(k.to_vec(), v.to_vec().unwrap()).is_none())).unwrap();
        }
        assert_eq!(m.len() as u64, c.entries);
    }
    f.replay(|_, k, v| {
        match v.to_vec() {
            Some(v) => m.insert(k.to_vec(), v),
            None => m.remove(&k.to_vec()),
        };
    })
    .unwrap();
    Some((f.tail.epoch, f.tail.torn, m))
}
fn only(d: &Dir, prefix: &str) -> std::path::PathBuf {
    let f: Vec<_> = d.files().into_iter().filter(|f| f.starts_with(prefix)).collect();
    assert_eq!(f.len(), 1, "{f:?}");
    d.0.join(&f[0])
}

/// Cut the log anywhere: what is left must be the exact state of an earlier epoch.
#[test]
fn a_torn_tail_leaves_an_exact_epoch() {
    let d = Dir::new("torn");
    let cfg = small(&d.0);
    let eng = Engine::open(cfg.clone()).unwrap();
    let seen = hammer(&eng, 8, 4000, 1000, 1000, 1);
    drop(eng);
    let oracle = Oracle::new(&seen);
    let all = log::recover(&d.0, 4).unwrap().epochs();
    let seg = only(&d, "epochs-");
    let bytes = std::fs::read(&seg).unwrap();
    // `ends[i]`: where the log ends if its newest epoch is `ends[i].1`.
    let mut ends = vec![(4096, 0)];
    ends.extend(all.iter().scan(4096, |at, e| {
        *at += e.3;
        Some((*at, e.0))
    }));
    assert_eq!(ends.last().unwrap().0, bytes.len());
    let mut r = Rng(5);
    for i in 0..120 {
        // Right at, just before and just after a record's end, and anywhere.
        let at = r.below(ends.len() as u64 - 1) as usize;
        let cut = match i % 4 {
            0 => ends[at].0,
            1 => ends[at].0 + 1,
            2 => ends[at + 1].0 - 1,
            _ => 4096 + r.below(bytes.len() as u64 - 4096) as usize,
        };
        let mut b = bytes[..cut].to_vec();
        if i % 3 == 0 {
            // Preallocated but never written.
            b.resize(bytes.len() + 8192, 0);
        }
        std::fs::write(&seg, &b).unwrap();
        // The last bytes of a record are padding, and zeros do for those.
        let whole = |e: usize| b.len() >= e && b[..e] == bytes[..e];
        let want = ends.iter().rev().find(|e| whole(e.0)).unwrap().1;
        let (epoch, _, got) = on_disk(&d).unwrap();
        assert_eq!(epoch, want, "cut at {cut}");
        same(&got, &oracle.at(want), "after the cut");
        if i % 10 == 0 {
            // A real reopen drops the torn bytes, and the store works on.
            let eng = Engine::open(cfg.clone()).unwrap();
            assert_eq!(eng.recovered().epoch, want);
            let mut s = eng.session();
            s.put(b"written after the crash", b"yes").unwrap();
            s.sync().unwrap();
            assert!(s.last_write() > want);
            drop(s);
            let live = state(&eng);
            drop(eng);
            same(&on_disk(&d).unwrap().2, &live, "continued");
            assert_eq!(live.len(), got.len() + 1);
        }
    }
}

/// Garbage in the middle: either nothing acknowledged was after it, and the epochs
/// before it survive, or opening must fail. It must never pass unnoticed.
#[test]
fn damage_is_cut_off_or_refused() {
    let d = Dir::new("damage");
    let eng = Engine::open(small(&d.0)).unwrap();
    let mut seen = hammer(&eng, 8, 6000, 1000, 1000, 2);
    // However busy the machine is, there are enough epochs for a middle.
    for round in 3..63 {
        seen.extend(hammer(&eng, 8, 60, 1000, 0, round));
        eng.wait_durable(eng.epoch()).unwrap();
    }
    drop(eng);
    let oracle = Oracle::new(&seen);
    let all = log::recover(&d.0, 4).unwrap().epochs();
    let seg = only(&d, "epochs-");
    let bytes = std::fs::read(&seg).unwrap();
    let (mut cut, mut refused, mut r) = (0, 0, Rng(6));
    for i in 0..200 {
        let mut b = bytes.clone();
        // Half of the time in the last few records, where nothing vouches for it yet.
        let n = if i % 2 == 0 { all.len() - 1 - r.below(all.len().min(3) as u64) as usize } else { r.below(all.len() as u64) as usize };
        let from = 4096 + all[..n].iter().map(|e| e.3).sum::<usize>();
        let at = from + r.below(all[n].3 as u64) as usize;
        match i % 3 {
            0 => b[at] ^= 1 << r.below(8),
            1 => b[at / 4096 * 4096..][..4096].fill(0),
            _ => b[at / 512 * 512..][..512].iter_mut().for_each(|x| *x = r.next() as u8),
        }
        if b == bytes {
            continue;
        }
        std::fs::write(&seg, &b).unwrap();
        let before = if n == 0 { 0 } else { all[n - 1].0 };
        match on_disk(&d) {
            None => refused += 1,
            Some((e, torn, got)) => {
                // A flipped bit in the padding after a record is no damage to it.
                if e == all.last().unwrap().0 {
                    same(&got, &oracle.last(), "harmless damage");
                    continue;
                }
                // The last record turned to zeros looks as if it had never been written.
                let wiped = n == all.len() - 1 && b[from..from + all[n].3].iter().all(|x| *x == 0);
                assert!((torn || wiped) && e == before, "kept epoch {e}, damaged the one after {before}, torn: {torn}");
                same(&got, &oracle.at(e), "before the damage");
                cut += 1;
            }
        }
        if n + 40 < all.len() {
            assert!(on_disk(&d).is_none(), "lost {} acknowledged epochs silently", all.len() - n);
        }
    }
    println!("cut {cut}, refused {refused}");
    assert!(cut > 10 && refused > 10, "cut {cut}, refused {refused}");
    // The segment header has nothing before it.
    for at in [0, 8, 20, 40, 70] {
        let mut b = bytes.clone();
        b[at] ^= 1;
        std::fs::write(&seg, &b).unwrap();
        assert!(on_disk(&d).is_none(), "damaged header accepted");
    }
}

/// Checkpoints while 16 threads write and the table grows, with both ways of writing.
#[test]
fn checkpoints_under_load() {
    for io_uring in [true, false] {
        let d = Dir::new(&format!("ckpt{io_uring}"));
        let cfg = Config { io_uring, ..small(&d.0) };
        let eng = Engine::open(cfg.clone()).unwrap();
        let done = AtomicBool::new(false);
        let (seen, n) = std::thread::scope(|sc| {
            let c = sc.spawn(|| {
                let mut n = 0;
                while !done.load(Relaxed) {
                    eng.checkpoint().unwrap();
                    n += 1;
                }
                n
            });
            let mut seen = Vec::new();
            // On a slow disk a checkpoint can take longer than all eight rounds.
            for round in 0..200 {
                if round >= 8 && eng.stats().checkpoints >= 3 {
                    break;
                }
                seen.extend(hammer(&eng, 16, 6000, 3000, 6000, round));
            }
            done.store(true, Relaxed);
            (seen, c.join().unwrap())
        });
        assert!(n >= 3 && eng.stats().resizes > 0, "{n} checkpoints, {:?}", eng.stats());
        eng.wait_durable(eng.epoch()).unwrap();
        let want = Oracle::new(&seen).last();
        same(&state(&eng), &want, "live");
        same(&on_disk(&d).unwrap().2, &want, "checkpoint and log");
        only(&d, "checkpoint-");
        drop(eng);
        let eng = Engine::open(cfg).unwrap();
        assert!(eng.recovered().checkpoint.is_some());
        same(&state(&eng), &want, "reopened");
    }
}

/// With the automatic trigger, disk use follows the live data and not the writes.
#[test]
fn the_log_stays_bounded() {
    let d = Dir::new("bounded");
    let cfg = Config { checkpoint_log_bytes: Some(4 << 20), ..small(&d.0) };
    let eng = Engine::open(cfg.clone()).unwrap();
    let size = || -> u64 { std::fs::read_dir(&d.0).unwrap().filter_map(|e| Some(e.ok()?.metadata().ok()?.len())).sum() };
    let (mut s, mut most) = (eng.session(), 0);
    for i in 0..3_000_000u64 {
        s.put(&key(i % 5000), &content(i)).unwrap();
        if i % 20_000 == 0 {
            s.sync().unwrap();
            most = most.max(size());
        }
    }
    s.sync().unwrap();
    drop(s);
    let st = eng.stats();
    println!("wrote {} MB, at most {} MB on disk, {} checkpoints", st.log_bytes >> 20, most >> 20, st.checkpoints);
    assert!(st.log_bytes > 200 << 20 && most < st.log_bytes / 3 && st.checkpoints > 5);
    let live = state(&eng);
    drop(eng);
    same(&state(&Engine::open(cfg).unwrap()), &live, "reopened");
}

/// Opening replaces a long log with a checkpoint, so that it need not be replayed again.
#[test]
fn a_long_log_is_replayed_once() {
    let d = Dir::new("replayed-once");
    // The limit for the running engine is far away.
    let cfg = Config { checkpoint_log_bytes: Some(1 << 40), ..small(&d.0) };
    let eng = Engine::open(cfg.clone()).unwrap();
    let mut s = eng.session();
    let mut i = 0u64;
    while eng.stats().log_bytes < 12 << 20 {
        for _ in 0..1000 {
            i += 1;
            s.put(&(i % 1000).to_le_bytes(), &[i as u8; 100]).unwrap();
        }
        eng.wait_durable(eng.epoch()).unwrap();
    }
    drop(s);
    drop(eng);

    let eng = Engine::open(cfg.clone()).unwrap();
    assert!(eng.recovered().log_bytes > 8 << 20 && eng.recovered().checkpoint.is_none());
    let t = std::time::Instant::now();
    while eng.stats().checkpoints == 0 {
        assert!(t.elapsed().as_secs() < 30, "no checkpoint after opening");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    drop(eng);

    let eng = Engine::open(cfg).unwrap();
    assert_eq!((eng.recovered().checkpoint, eng.len()), (Some(1000), 1000));
    assert!(eng.recovered().log_bytes < 1 << 20);
}

/// A store whose checkpoint or segments are damaged or missing must not open; one
/// with leftovers of an interrupted checkpoint must, and must clean them up.
#[test]
fn checkpoint_files_are_checked() {
    let d = Dir::new("files");
    let copy = Dir::new("files-copy");
    let cfg = Config { interval: Duration::from_millis(1), ..small(&d.0) };
    let eng = Engine::open(cfg.clone()).unwrap();
    drop(hammer(&eng, 4, 5000, 2000, 0, 1));
    eng.wait_durable(eng.epoch()).unwrap();
    let old: Vec<_> = d.files().into_iter().filter(|f| f != "LOCK").map(|f| (std::fs::read(d.0.join(&f)).unwrap(), f)).collect();
    eng.checkpoint().unwrap();
    drop(hammer(&eng, 4, 2000, 2000, 0, 2));
    let want = state(&eng);
    drop(eng);
    let (snap, seg) = (only(&d, "checkpoint-"), only(&d, "epochs-"));
    let there = |p: &std::path::Path| copy.0.join(p.file_name().unwrap());
    let opens = || log::recover(&copy.0, 4).is_ok() && Engine::open(small(&copy.0)).is_ok();

    let (len, mut r) = (std::fs::metadata(&snap).unwrap().len(), Rng(7));
    for i in 0..60 {
        copy_dir(&d.0, &copy.0);
        let mut b = std::fs::read(&snap).unwrap();
        // Every part of head and foot, then the body.
        let at = match i {
            0..16 => i * 4,
            16..40 => len - 4096 + (i - 16) * 160 / 24,
            _ => 64 + r.below(len / 2),
        };
        b[at as usize] ^= 0x10;
        std::fs::write(there(&snap), &b).unwrap();
        assert!(!opens(), "opened with byte {at} of {len} of the checkpoint damaged");
    }
    for cut in [0, 100, 4096, len / 2, len - 1] {
        copy_dir(&d.0, &copy.0);
        std::fs::OpenOptions::new().write(true).open(there(&snap)).unwrap().set_len(cut).unwrap();
        assert!(!opens(), "opened with a checkpoint cut to {cut} bytes");
    }
    copy_dir(&d.0, &copy.0);
    std::fs::remove_file(there(&seg)).unwrap();
    assert!(!opens(), "opened without the segment after the checkpoint");
    copy_dir(&d.0, &copy.0);
    std::fs::remove_file(there(&snap)).unwrap();
    assert!(!opens(), "opened a log without its beginning");

    // Everything an interrupted checkpoint can leave behind.
    copy_dir(&d.0, &copy.0);
    for (b, f) in &old {
        std::fs::write(copy.0.join(f), b).unwrap();
    }
    std::fs::write(copy.0.join("checkpoint.tmp"), b"half").unwrap();
    std::fs::write(copy.0.join("segment.tmp"), b"half").unwrap();
    let eng = Engine::open(small(&copy.0)).unwrap();
    same(&state(&eng), &want, "with leftovers");
    assert_eq!(copy.files(), d.files());
}

/// One long random history with every kind of call, checkpoints and reopens.
#[test]
fn a_model_through_many_lives() {
    let d = Dir::new("lives");
    let (mut m, mut r, mut id) = (Map::new(), Rng(8), 0);
    for life in 0..40u64 {
        let cfg = Config {
            seed: None,
            io_uring: life % 2 == 0,
            pocket_bits: 15 + (life % 3) as u32,
            interval: Duration::from_micros(20 << (life % 8)),
            checkpoint_log_bytes: (life % 4 == 0).then_some(1 << 20),
            ..small(&d.0)
        };
        let eng = Engine::open(cfg).unwrap();
        same(&state(&eng), &m, "reopened");
        let mut s = eng.session();
        for _ in 0..r.below(8000) {
            id += 1;
            let k = key(r.skewed(20_000));
            match r.below(20) {
                0..=9 => {
                    let old = m.insert(k.clone(), content(id));
                    assert_eq!(s.put(&k, &content(id)).unwrap().old.1 != 0, old.is_some());
                }
                10..=13 => assert_eq!(s.delete(&k).unwrap().epoch != 0, m.remove(&k).is_some()),
                14..=17 => assert_eq!(s.get(&k).as_ref(), m.get(&k)),
                18 => {
                    // 8-byte keys of the same space, with values the size of a batch's.
                    let mut ops = [Op::<8>::Delete { key: 0 }; 16];
                    for (j, o) in ops.iter_mut().enumerate() {
                        let key = mix(id << 5 | j as u64) % 500 * 10;
                        *o = if j % 3 == 0 { Op::Delete { key } } else { Op::Put { key, val: mix(id).to_le_bytes() } };
                    }
                    s.batch(&mut ops).unwrap();
                    for o in ops {
                        match o {
                            Op::Put { key, val } => drop(m.insert(key.to_le_bytes().to_vec(), val.to_vec())),
                            Op::Delete { key } => drop(m.remove(key.to_le_bytes().as_slice())),
                            Op::Get { .. } => unreachable!(),
                        }
                    }
                }
                _ if r.below(100) == 0 => eng.checkpoint().unwrap(),
                _ => eng.seal(),
            }
        }
    }
}

/// Children that have forked but not yet exec'd hold copies of all descriptors; they
/// must not keep the store locked.
#[test]
fn reopening_beside_forks() {
    let d = Dir::new("forks");
    let stop = AtomicBool::new(false);
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| {
                while !stop.load(Relaxed) {
                    assert!(std::process::Command::new("true").status().unwrap().success());
                }
            });
        }
        // Also after a failure, or the scope waits for ever.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Relaxed);
            }
        }
        let _stop = Stop(&stop);
        for i in 0..100u64 {
            let eng = Engine::open(small(&d.0)).expect("reopen");
            assert_eq!(eng.len() as u64, i);
            eng.session().put_u64(i, i).unwrap();
        }
    });
}

/// Epochs that follow each other faster than they can be written must not put off the
/// sync for ever.
#[test]
fn a_storm_of_epochs_does_not_hold_up_the_sync() {
    for io_uring in [true, false] {
        let d = Dir::on_disk(&format!("storm{io_uring}"));
        let eng = Engine::open(Config { io_uring, ..small(&d.0) }).unwrap();
        let stop = AtomicBool::new(false);
        let longest = std::thread::scope(|sc| {
            for t in 0..4 {
                let (eng, stop) = (&eng, &stop);
                sc.spawn(move || {
                    let mut s = eng.session();
                    let mut i = 0;
                    while !stop.load(Relaxed) {
                        i += 1;
                        s.put(&key((t << 32) | (i % 1000)), &content(i)).unwrap();
                        eng.seal();
                    }
                });
            }
            let mut s = eng.session();
            let mut longest = Duration::ZERO;
            let begin = Instant::now();
            for i in 0..u64::MAX {
                if begin.elapsed() > Duration::from_secs(2) {
                    break;
                }
                s.put_u64(i, i).unwrap();
                let t = Instant::now();
                // Not `wait_durable`, which would hang the test.
                while eng.durable_epoch() < s.last_write() && t.elapsed() < Duration::from_secs(5) {
                    std::thread::yield_now();
                }
                longest = longest.max(t.elapsed());
            }
            stop.store(true, Relaxed);
            longest
        });
        println!("io_uring {io_uring}: longest wait {longest:?}, {:?}", eng.stats());
        assert!(longest < Duration::from_secs(5), "a write was not durable after 5 s, io_uring: {io_uring}");
    }
}

/// Closing the store while an automatic checkpoint is running must not deadlock.
#[test]
fn drop_during_automatic_checkpoint() {
    let (tx, rx) = std::sync::mpsc::channel();
    let h = std::thread::spawn(move || {
        let d = Dir::new("drop-ckpt");
        for round in 0..300u64 {
            let cfg = Config {
                checkpoint_log_bytes: Some(256 << 10),
                interval: Duration::from_micros(50),
                ..small(&d.0)
            };
            let eng = Engine::open(cfg).unwrap();
            let mut s = eng.session();
            for i in 0..(12_000 + (round % 37) * 200) {
                s.put(&key(i % 2000), &content(round * 20_000 + i)).unwrap();
            }
            drop(s);
            drop(eng);
            let _ = tx.send(());
        }
    });
    // The limit is for one round, not for all of them, so a slow machine is not taken for a hang.
    for round in 0..300 {
        assert!(
            rx.recv_timeout(Duration::from_secs(20)).is_ok(),
            "Engine::drop hung during automatic checkpoint, round {round}"
        );
    }
    h.join().unwrap();
}

#[test]
fn parallel_replay_preserves_deletes_and_reinsertions_across_checkpoint() {
    let dir = Dir::new("reverse-replay");
    let cfg = Config {
        interval: Duration::from_secs(1),
        journal_cap: 16384,
        ..small(&dir.0)
    };
    let key = |i: u64| {
        let mut bytes = i.to_le_bytes().to_vec();
        match i % 3 {
            0 => bytes.truncate(4),
            1 => bytes.extend_from_slice(b"long key"),
            _ => {}
        }
        bytes
    };
    let eng = Engine::open(cfg.clone()).unwrap();
    let mut s = eng.session();
    for i in 0..6000 {
        s.put(&key(i), b"old").unwrap();
    }
    eng.checkpoint().unwrap();
    for i in (0..6000).step_by(2) {
        s.delete(&key(i)).unwrap();
    }
    eng.wait_durable(eng.epoch()).unwrap();
    for i in (0..6000).step_by(5) {
        s.put(&key(i), b"new value").unwrap();
    }
    drop(s);
    drop(eng);
    let eng = Engine::open(cfg).unwrap();
    let mut s = eng.session();
    for i in 0..6000 {
        let want = if i % 5 == 0 {
            Some(b"new value".to_vec())
        } else if i % 2 == 0 {
            None
        } else {
            Some(b"old".to_vec())
        };
        assert_eq!(s.get(&key(i)), want, "key {i}");
    }
}
