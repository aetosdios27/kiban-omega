//! `kill -9` against a store under load, many times over.
//!
//! The victim is this binary again, running only [`child`]. Each of its threads runs a
//! fixed history on keys of its own: step `i` changes one key, notes the newest step
//! it has seen of its neighbour, and then writes `i` under the thread's counter key.
//! After a crash the counters say how far each history got; all else follows from it.
mod common;
use common::*;
use kiban_pocket::hash::mix;
use kiban_pocket::{Config, Engine, Session};
use std::collections::BTreeMap;
use std::os::unix::fs::FileExt;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const THREADS: u64 = 12;
const KEYS: u64 = 12_000;
const GONE: &[u8] = b"\0deleted\0";

fn counter(t: u64) -> Vec<u8> {
    format!("counter/{t}").into_bytes()
}
fn saw(t: u64) -> Vec<u8> {
    format!("saw/{t}").into_bytes()
}
/// Step `i` of thread `t`: which key, and whether it is a delete.
fn step(t: u64, i: u64) -> (Vec<u8>, bool) {
    let h = mix(t << 40 | i);
    (key(t * KEYS + (h >> 8) % KEYS), h.is_multiple_of(5))
}
fn value(t: u64, i: u64) -> Vec<u8> {
    content(t << 40 | i)
}
fn number(v: Option<Vec<u8>>) -> u64 {
    v.map_or(0, |v| u64::from_le_bytes(v.try_into().unwrap()))
}

fn config(dir: &Path, mode: &str) -> Config {
    Config {
        io_uring: !mode.contains("plain"),
        checkpoint_log_bytes: Some(if mode.contains("points") { 1 << 30 } else { 3 << 20 }),
        interval: Duration::from_micros(300),
        ..small(&dir.join("hot"))
    }
}
struct Store {
    hot: Engine,
    /// Another engine that the first is drained into.
    cold: Option<Engine>,
}
fn open(dir: &Path, mode: &str) -> Store {
    let cold = mode.contains("drain").then(|| Engine::open(small(&dir.join("cold"))).unwrap());
    Store { hot: Engine::open(config(dir, mode)).unwrap(), cold }
}
fn look(hot: &mut Session, cold: &mut Option<Session>, k: &[u8]) -> Option<Vec<u8>> {
    hot.get(k).or_else(|| cold.as_mut()?.get(k)).filter(|v| v != GONE)
}

/// Not a test of its own: does nothing unless a test below started it.
#[test]
fn child() {
    let Ok(dir) = std::env::var("POCKET_CRASH_DIR") else { return };
    let mode = std::env::var("POCKET_CRASH_MODE").unwrap();
    let st = open(Path::new(&dir), &mode);
    // Outlives this process in the page cache.
    let acks = std::fs::OpenOptions::new().write(true).open(Path::new(&dir).join("acks")).unwrap();
    std::thread::scope(|sc| {
        for t in 0..THREADS {
            let (st, acks, drains) = (&st, &acks, st.cold.is_some());
            sc.spawn(move || {
                let mut s = st.hot.session();
                let mut cold = st.cold.as_ref().map(|c| c.session());
                let from = number(look(&mut s, &mut cold, &counter(t)));
                for i in from + 1..=u64::MAX {
                    let (k, del) = step(t, i);
                    match (del, drains) {
                        (false, _) => s.put(&k, &value(t, i)),
                        (true, true) => s.put(&k, GONE),
                        (true, false) => s.delete(&k),
                    }
                    .unwrap();
                    let other = number(look(&mut s, &mut cold, &counter((t + 1) % THREADS)));
                    s.put(&saw(t), &other.to_le_bytes()).unwrap();
                    s.put(&counter(t), &i.to_le_bytes()).unwrap();
                    if mix(i).is_multiple_of(256) {
                        s.sync().unwrap();
                        acks.write_all_at(&i.to_le_bytes(), t * 8).unwrap();
                    }
                }
            });
        }
        if let Some(c) = &st.cold {
            let (mut s, mut c) = (st.hot.session(), c.session());
            loop {
                let sink = |p: &[(Vec<u8>, Vec<u8>)]| {
                    for (k, v) in p {
                        c.put(k, v)?;
                    }
                    Ok(c.sync()?)
                };
                s.drain_cold_epoch(2, sink).unwrap();
            }
        }
        if mode.contains("points") {
            loop {
                std::thread::sleep(Duration::from_millis(60));
                st.hot.checkpoint().unwrap();
            }
        }
    });
}

fn start(dir: &Path, mode: &str, point: &str) -> Child {
    Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child", "--nocapture"])
        .env("POCKET_CRASH_DIR", dir)
        .env("POCKET_CRASH_MODE", mode)
        .env("KIBAN_POCKET_CRASH", point)
        .stdout(Stdio::null())
        .spawn()
        .unwrap()
}
fn acks(dir: &Path) -> Vec<u64> {
    let b = std::fs::read(dir.join("acks")).unwrap();
    b.as_chunks::<8>().0.iter().map(|x| u64::from_le_bytes(*x)).collect()
}

/// Reopen after a crash and check all of it. Returns the steps done by each thread.
fn verify(dir: &Path, mode: &str) -> Vec<u64> {
    let st = open(dir, mode);
    let mut got = st.cold.as_ref().map(state).unwrap_or_default();
    got.extend(state(&st.hot));
    got.retain(|_, v| v != GONE);
    let mut take = |k: Vec<u8>| number(got.remove(&k));
    let done: Vec<u64> = (0..THREADS).map(|t| take(counter(t))).collect();
    let seen: Vec<u64> = (0..THREADS).map(|t| take(saw(t))).collect();
    for (t, (&n, &ack)) in done.iter().zip(&acks(dir)).enumerate() {
        assert!(n >= ack, "thread {t} is at step {n}, but {ack} was acknowledged");
        // An effect must not survive its cause.
        assert!(seen[t] <= done[(t + 1) % THREADS as usize], "thread {t} saw a step that is gone");
    }
    let mut want = BTreeMap::new();
    for t in 0..THREADS {
        // The newest step on each key, or 0. A plain array: there are millions of steps.
        let mut last = vec![0; KEYS as usize];
        (1..=done[t as usize]).for_each(|i| last[((mix(t << 40 | i) >> 8) % KEYS) as usize] = i);
        // The epoch may have ended inside the next step, after its first write.
        let (k, del) = step(t, done[t as usize] + 1);
        let next = (!del).then(|| value(t, done[t as usize] + 1));
        for i in last.into_iter().filter(|&i| i > 0) {
            let (k, del) = step(t, i);
            if !del {
                want.insert(k, value(t, i));
            }
        }
        if got.get(&k) == next.as_ref() {
            match next {
                Some(v) => want.insert(k, v),
                None => want.remove(&k),
            };
        }
    }
    same(&got, &want, "after the crash");
    done
}

fn setup(name: &str) -> Dir {
    let d = Dir::on_disk(name);
    for x in ["hot", "cold"] {
        std::fs::create_dir(d.0.join(x)).unwrap();
    }
    std::fs::write(d.0.join("acks"), vec![0; THREADS as usize * 8]).unwrap();
    d
}
fn kill_rounds(mode: &str, rounds: u64) {
    let d = setup(&format!("kill-{mode}"));
    let (mut r, mut before, mut ckpts) = (Rng(mode.len() as u64), vec![0; THREADS as usize], 0);
    for round in 0..rounds {
        let was = acks(&d.0);
        let mut c = start(&d.0, mode, "");
        let t0 = Instant::now();
        // Sometimes during recovery, mostly under load.
        if round % 5 != 4 {
            while acks(&d.0) == was {
                assert!(c.try_wait().unwrap().is_none(), "the child died by itself");
                assert!(t0.elapsed().as_secs() < 30, "the child makes no progress");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        std::thread::sleep(Duration::from_micros(r.below(250_000)));
        c.kill().unwrap();
        assert_eq!(c.wait().unwrap().signal(), Some(9), "the child died by itself");
        ckpts += std::fs::read_dir(d.0.join("hot")).unwrap().any(|f| f.unwrap().file_name().to_string_lossy().starts_with("checkpoint-")) as u64;
        let now = verify(&d.0, mode);
        assert!(now.iter().zip(&before).all(|(n, b)| n >= b), "went back in time");
        before = now;
    }
    println!("{mode}: {rounds} kills, {} steps, {ckpts} times with a checkpoint", before.iter().sum::<u64>());
    assert!(ckpts > rounds / 3 && before.iter().all(|&n| n > 1000));
}

#[test]
fn kill_9_uring() {
    kill_rounds("uring", 25);
}
#[test]
fn kill_9_plain() {
    kill_rounds("plain", 25);
}
/// Draining into a second engine at the same time.
#[test]
fn kill_9_while_draining() {
    kill_rounds("drain", 20);
}

/// Dying at each step of publishing a checkpoint.
#[test]
fn die_inside_a_checkpoint() {
    let d = setup("points");
    for round in 0..3 {
        for point in ["checkpoint-unpublished", "checkpoint-published", "checkpoint-half-removed"] {
            let mut c = start(&d.0, "points", point);
            let t0 = Instant::now();
            let status = loop {
                if let Some(s) = c.try_wait().unwrap() {
                    break s;
                }
                if t0.elapsed().as_secs() > 30 {
                    c.kill().unwrap();
                    panic!("never got to {point}");
                }
                std::thread::sleep(Duration::from_millis(2));
            };
            assert_eq!(status.signal(), Some(9), "{point}");
            let files = Dir(d.0.join("hot"));
            let names = files.files();
            std::mem::forget(files);
            let n = |p: &str| names.iter().filter(|f| f.starts_with(p)).count();
            match point {
                "checkpoint-unpublished" => assert!(n("checkpoint.tmp") == 1 && n("epochs-") >= 2, "{names:?}"),
                "checkpoint-published" => assert!(n("checkpoint-") >= 1 && n("epochs-") >= 2, "{names:?}"),
                _ => assert!(n("checkpoint-") + n("epochs-") >= 2, "{names:?}"),
            }
            let done = verify(&d.0, "points");
            assert!(done.iter().sum::<u64>() > 0, "round {round}");
        }
    }
}
