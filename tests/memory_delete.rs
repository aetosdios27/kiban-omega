//! Deleting memories: gone from every read, from search, across crashes, and from the disk.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use kiban_omega::cognitive::{HybridWeights, TimeTravel};
use kiban_omega::compress::LangCodec;
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::retrieval::TypedCoverageConfig;
use kiban_omega::sim::SimBackend;
use kiban_omega::wal::StorageBackend;

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("kiban_delete_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn opts() -> KibanOmegaOptions {
    KibanOmegaOptions { num_lanes: 2, ..KibanOmegaOptions::default() }
}

/// `put_new` and the checkpoint used to take the agent and lane locks in opposite orders.
#[test]
fn checkpoints_during_puts_do_not_deadlock() {
    let dir = TempDir::new("race");
    let db = Arc::new(KibanOmega::open(&dir.0, opts()).unwrap());
    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    std::thread::spawn({
        let (db, stop) = (db.clone(), stop.clone());
        move || {
            std::thread::scope(|s| {
                for agent in 0..4 {
                    let (db, stop) = (&db, &stop);
                    s.spawn(move || {
                        for _ in 0..200_000 {
                            if stop.load(Ordering::Relaxed) {
                                break;
                            }
                            db.put_new(agent, 1.0, 1.0, b"some text").unwrap();
                        }
                    });
                }
                for _ in 0..30 {
                    db.flush_checkpoint().unwrap();
                }
                stop.store(true, Ordering::Relaxed);
            });
            tx.send(()).unwrap();
        }
    });
    rx.recv_timeout(Duration::from_secs(60)).expect("deadlock between put_new and flush_checkpoint");
}

const DIM: usize = 16;

fn embedding(i: usize) -> Vec<f32> {
    (0..DIM).map(|d| if d == i % DIM { 1.0 } else { 0.001 * (i as f32 + 1.0) }).collect()
}

/// Varied text, so that it does not vanish from the disk merely by compressing well.
fn text(i: usize) -> String {
    format!("memory{i:04} likes zebra{} and quartz{} in town{}", i * 7919, i * 104_729, i * 31)
}

fn remember<B: StorageBackend>(db: &KibanOmega<B>, agent: u32, i: usize) -> MemoryId {
    let entity = format!("Entity{i:04}");
    let e = embedding(i);
    db.put_memory_cognitive(agent, &text(i), &e, &[&entity], 0.0, 1.0 + i as f64, i as f64, None)
        .unwrap()
        .0
}

fn forget<B: StorageBackend>(db: &KibanOmega<B>, agent: u32, id: MemoryId) {
    let tok = db.delete_memory(agent, id).unwrap().expect("it was there");
    db.wait_durable(tok).unwrap();
}

fn found<B: StorageBackend>(db: &KibanOmega<B>, agent: u32, i: usize) -> Vec<MemoryId> {
    let mut ids = Vec::new();
    let e = embedding(i);
    for tt in [TimeTravel::default(), TimeTravel { as_of_valid: Some(1e9), ..Default::default() }] {
        let w = HybridWeights::default();
        ids.extend(db.search_cognitive_time_travel(agent, &text(i), &e, 1e9, 1000, w, tt));
    }
    let w = HybridWeights::default();
    let cfg = TypedCoverageConfig::default();
    ids.extend(db.search_cognitive_sessions(agent, &text(i), &e, 1e9, 1000, w, &cfg, true, 1e12));
    ids.into_iter().map(|h| h.memory_id).collect()
}

fn listed<B: StorageBackend>(db: &KibanOmega<B>, agent: u32) -> (Vec<MemoryId>, Vec<MemoryId>) {
    let id = |loc| db.memory_id_at(loc).expect("lists only hold live memories");
    let top = db.top_important(agent, 10).iter().map(|e| id(e.locator)).collect();
    let recent = db.recent_for_agent(agent, 10).iter().map(|e| id(e.locator)).collect();
    (top, recent)
}

/// Everything the database says about `agent` matches `live` (in order of insertion, which is
/// also the order of importance).
fn check<B: StorageBackend>(db: &KibanOmega<B>, agent: u32, live: &[(usize, MemoryId)], dead: &[(usize, MemoryId)]) {
    check_ranked(db, agent, live, dead, true);
}

fn check_ranked<B: StorageBackend>(
    db: &KibanOmega<B>,
    agent: u32,
    live: &[(usize, MemoryId)],
    dead: &[(usize, MemoryId)],
    ranked: bool,
) {
    for (i, id) in live {
        assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(text(*i).as_bytes()));
        assert!(found(db, agent, *i).contains(id), "lost memory {i}");
    }
    for (i, id) in dead {
        assert_eq!(db.get_id(*id), Ok(None), "memory {i}");
        assert!(!found(db, agent, *i).contains(id), "found deleted memory {i}");
        assert!(db.delete_memory(agent, *id).unwrap().is_none(), "deleted {i} twice");
    }
    let newest: Vec<_> = live.iter().rev().take(10).map(|m| m.1).collect();
    let (top, recent) = listed(db, agent);
    assert_eq!(recent, newest, "recent list");
    assert_eq!(top.len(), newest.len(), "top list");
    if ranked {
        assert_eq!(top, newest, "top list");
    }
}

/// Names of the files under `dir` that contain `needle`.
fn files_with(dir: &Path, needle: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(files_with(&path, needle));
        } else if std::fs::read(&path).unwrap().windows(needle.len()).any(|w| w[0] == needle[0] && w == needle) {
            out.push(path.display().to_string());
        }
    }
    out
}

fn traces(codec: Option<&LangCodec>, dir: &Path, i: usize) -> Vec<String> {
    let t = text(i);
    let mut out = files_with(dir, &t.as_bytes()[..10]);
    out.extend(files_with(dir, format!("Entity{i:04}").as_bytes()));
    // The embedding, as stored in the search record.
    let e: Vec<u8> = embedding(i).iter().flat_map(|x| x.to_le_bytes()).collect();
    out.extend(files_with(dir, &e));
    if let Some(c) = codec {
        out.extend(files_with(dir, &c.encode(t.as_bytes())));
    }
    out
}

#[test]
fn deleted_memories_are_gone_from_everything_and_stay_gone() {
    let dir = TempDir::new("gone");
    let mut live = Vec::new();
    let mut dead = Vec::new();
    {
        let db = KibanOmega::open(&dir.0, opts()).unwrap();
        live.extend((0..40).map(|i| (i, remember(&db, 3, i))));
        let other = remember(&db, 4, 0);
        assert!(db.delete_memory(4, live[0].1).unwrap().is_none(), "not agent 4's memory");
        assert!(db.delete_memory(5, live[0].1).unwrap().is_none(), "same lane, wrong agent");
        assert!(db.delete_memory(3, MemoryId(12345)).unwrap().is_none());
        // Newest, oldest and one in the middle, enough to empty the lists' reserves.
        for at in [39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 0, 14] {
            let m = live.remove(live.iter().position(|m| m.0 == at).unwrap());
            forget(&db, 3, m.1);
            dead.push(m);
            check(&db, 3, &live, &dead);
        }
        check(&db, 4, &[(0, other)], &[]);
    }
    // From a checkpoint.
    let db = KibanOmega::open(&dir.0, opts()).unwrap();
    assert!(db.loaded_from_checkpoint());
    check(&db, 3, &live, &dead);
    // A delete in the log after that checkpoint.
    let m = live.pop().unwrap();
    forget(&db, 3, m.1);
    dead.push(m);
    let copy = TempDir::new("gone_copy");
    copy_dir(&dir.0, &copy.0);
    let crashed = KibanOmega::open(&copy.0, opts()).unwrap();
    assert!(crashed.loaded_from_checkpoint());
    check(&crashed, 3, &live, &dead);
    drop(crashed);
    // And from the log alone.
    std::fs::remove_file(copy.0.join("kiban_omega.ckpt")).unwrap();
    let replayed = KibanOmega::open(&copy.0, opts()).unwrap();
    assert!(!replayed.loaded_from_checkpoint());
    check(&replayed, 3, &live, &dead);
    // Deleting still works on a store that was replayed.
    let m = live.remove(5);
    forget(&replayed, 3, m.1);
    dead.push(m);
    let m = live.pop().unwrap();
    forget(&replayed, 3, m.1);
    dead.push(m);
    check(&replayed, 3, &live, &dead);
    // Nothing reuses the place of a deleted memory.
    live.push((50, remember(&replayed, 3, 50)));
    check(&replayed, 3, &live, &dead);
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let path = entry.unwrap().path();
        let to = to.join(path.file_name().unwrap());
        if path.is_dir() {
            copy_dir(&path, &to);
        } else {
            std::fs::copy(&path, &to).unwrap();
        }
    }
}

#[test]
fn deleting_the_current_version_of_a_fact_brings_back_the_one_before() {
    let dir = TempDir::new("fact");
    let version = |db: &KibanOmega<_>, i: usize| {
        let (t, key) = (i as f64, Some("ceo"));
        db.put_memory_cognitive(1, &text(i), &embedding(i), &[], 0.0, 1.0, t, key).unwrap().0
    };
    let current = |db: &KibanOmega<_>| {
        let hits = db.search_cognitive(1, "likes", &embedding(0), 9.0, 10, HybridWeights::default());
        let now: Vec<_> = hits.iter().filter(|h| !h.superseded).map(|h| h.memory_id).collect();
        assert_eq!(now.len(), 1, "one version is current");
        now[0]
    };
    let db = KibanOmega::open(&dir.0, opts()).unwrap();
    let ids: Vec<_> = (0..4).map(|i| version(&db, i)).collect();
    assert_eq!(current(&db), ids[3]);
    forget(&db, 1, ids[1]);
    assert_eq!(current(&db), ids[3]);
    forget(&db, 1, ids[3]);
    assert_eq!(current(&db), ids[2]);
    drop(db);
    let db = KibanOmega::open(&dir.0, opts()).unwrap();
    assert_eq!(current(&db), ids[2]);
    forget(&db, 1, ids[2]);
    assert_eq!(current(&db), ids[0]);
}

// One test for each way to store the text, so that they run side by side.
#[test]
fn purging_removes_plain_text_from_every_file() {
    purging_removes_the_text_from_every_file("plain", false, CompressionPolicy::HotRawColdRans);
}
#[test]
fn purging_removes_text_compressed_later_from_every_file() {
    purging_removes_the_text_from_every_file("codec", true, CompressionPolicy::HotRawColdRans);
}
#[test]
fn purging_removes_text_compressed_inline_from_every_file() {
    purging_removes_the_text_from_every_file("inline", true, CompressionPolicy::InlineRans);
}

fn purging_removes_the_text_from_every_file(name: &str, compressed: bool, policy: CompressionPolicy) {
    let corpus: Vec<String> = (0..200).map(text).collect();
    let codec = compressed.then(|| LangCodec::train(corpus.iter().map(|t| t.as_bytes())));
    let dir = TempDir::new(&format!("purge_{name}"));
    let c = codec.as_ref();
    // Compressing inline adds to the importance of unusual text.
    let ranked = policy != CompressionPolicy::InlineRans;
    let opts = KibanOmegaOptions { lang_codec: codec.clone(), compression_policy: policy, ..opts() };
    let mut live: Vec<_> = Vec::new();
    let mut dead = Vec::new();
    let mut db = KibanOmega::open(&dir.0, opts.clone()).unwrap();
    for round in 0..6 {
        live.extend((round * 100..(round + 1) * 100).map(|i| (i, remember(&db, 1, i))));
        db.sync_all().unwrap();
        if round % 2 == 1 {
            db.flush_checkpoint().unwrap();
        }
        // One from every age, so some are in the log and some in old segments.
        for at in (0..=round).rev().map(|r| r * 93 + 3) {
            let m = live.remove(at);
            assert!(!traces(c, &dir.0, m.0).is_empty(), "{name}: the search must work");
            forget(&db, 1, m.1);
            dead.push(m);
        }
        if round % 3 == 2 {
            // The delete must be enough on its own, without anything kept in memory.
            drop(db);
            db = KibanOmega::open(&dir.0, opts.clone()).unwrap();
        }
        db.purge_deleted().unwrap();
        for m in &dead {
            assert_eq!(traces(c, &dir.0, m.0), Vec::<String>::new(), "{name}: round {round}");
        }
        check_ranked(&db, 1, &live, &dead, ranked);
    }
    drop(db);
    for m in &dead {
        assert_eq!(traces(c, &dir.0, m.0), Vec::<String>::new(), "{name}: after closing");
    }
    let _ = std::fs::remove_file(dir.0.join("kiban_omega.ckpt"));
    let db = KibanOmega::open(&dir.0, opts.clone()).unwrap();
    check_ranked(&db, 1, &live, &dead, ranked);
}

#[test]
fn deletes_race_with_writes_searches_compactions_and_checkpoints() {
    let dir = TempDir::new("stress");
    let kept: Vec<Vec<(usize, MemoryId)>>;
    {
        let db = KibanOmega::open(&dir.0, opts()).unwrap();
        let stop = AtomicBool::new(false);
        kept = std::thread::scope(|s| {
            let (db, stop) = (&db, &stop);
            s.spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    db.purge_deleted().unwrap();
                }
            });
            s.spawn(move || {
                // Deletes whatever agent 9 wrote last, possibly before its writer is done.
                while !stop.load(Ordering::Relaxed) {
                    for e in db.recent_for_agent(9, 10) {
                        if let Some(id) = db.memory_id_at(e.locator) {
                            db.delete_memory(9, id).unwrap();
                        }
                    }
                }
            });
            let writers: Vec<_> = (0..3u32)
                .map(|agent| {
                    s.spawn(move || {
                        let mut kept = Vec::new();
                        for i in 0..150 {
                            let id = remember(db, agent, i);
                            if i % 3 == 0 {
                                forget(db, agent, id);
                                assert!(!found(db, agent, i).contains(&id));
                            } else {
                                kept.push((i, id));
                            }
                            remember(db, 9, i);
                        }
                        kept
                    })
                })
                .collect();
            let kept = writers.into_iter().map(|w| w.join().unwrap()).collect();
            stop.store(true, Ordering::Relaxed);
            kept
        });
        db.sync_all().unwrap();
        for (agent, kept) in kept.iter().enumerate() {
            check(&db, agent as u32, kept, &[]);
        }
    }
    for checkpoint in [true, false] {
        if !checkpoint {
            std::fs::remove_file(dir.0.join("kiban_omega.ckpt")).unwrap();
        }
        let db = KibanOmega::open(&dir.0, opts()).unwrap();
        for (agent, kept) in kept.iter().enumerate() {
            check(&db, agent as u32, kept, &[]);
        }
    }
}

/// Cuts the power at random points, up to and including between the two records of a delete.
#[test]
fn acknowledged_deletes_survive_crashes_and_the_store_always_opens() {
    for seed in 0..300u64 {
        let mut backend = Arc::new(SimBackend::new(2));
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        // Durable, and so certain to be there; deleted durably, and so certain to be gone.
        let (mut live, mut dead) = (Vec::new(), Vec::new());
        let mut n = 0;
        for reboot in 0..4 {
            let db = KibanOmega::open_with_backend(backend.clone(), opts()).unwrap();
            for (i, id) in &live {
                assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(text(*i).as_bytes()));
                assert!(found(&db, 1, *i).contains(id), "seed {seed}: lost {i}");
            }
            for (i, id) in &dead {
                assert_eq!(db.get_id(*id), Ok(None), "seed {seed}, reboot {reboot}: memory {i}");
                assert!(!found(&db, 1, *i).contains(id), "seed {seed}: found {i}");
            }
            listed(&db, 1);
            let mut unsure = Vec::new();
            for _ in 0..next(30) {
                match next(6) {
                    5 => {
                        // New embeddings must lose nothing, wherever the power goes.
                        let mut some: Vec<_> = live.iter().collect();
                        some.truncate(next(4) as usize);
                        let new: Vec<_> = some.iter().map(|m| embedding(m.0)).collect();
                        let set: Vec<_> = some.iter().zip(&new).map(|(m, e)| (m.1, &e[..])).collect();
                        assert_eq!(db.set_embeddings(1, &set).unwrap(), set.len());
                    }
                    0 | 1 => {
                        let id = remember(&db, 1, n);
                        assert!(!dead.iter().any(|d| d.1 == id), "an id was used twice");
                        unsure.push((n, id, true));
                        n += 1;
                    }
                    2 if !live.is_empty() => {
                        let m = live.swap_remove(next(live.len() as u64) as usize);
                        db.delete_memory(1, m.1).unwrap().unwrap();
                        unsure.push((m.0, m.1, false));
                    }
                    3 => {
                        db.sync_all().unwrap();
                        for (i, id, alive) in unsure.drain(..) {
                            if alive { live.push((i, id)) } else { dead.push((i, id)) }
                        }
                    }
                    _ => drop(db.purge_deleted().unwrap()),
                }
            }
            let crashed = backend.crash_and_reboot(next(u64::MAX));
            backend = Arc::new(crashed);
        }
    }
}

/// Finds a memory by its embedding alone.
fn nearest<B: StorageBackend>(db: &KibanOmega<B>, agent: u32, e: &[f32]) -> Vec<MemoryId> {
    let hits = db.search_cognitive(agent, "", e, 1e9, 1000, HybridWeights::default());
    hits.into_iter().filter(|h| h.semantic_score > 0.0).map(|h| h.memory_id).collect()
}

#[test]
fn embeddings_can_be_added_replaced_and_taken_away_later() {
    let dir = TempDir::new("embed");
    let dims = |db: &KibanOmega<_>| -> Vec<usize> {
        db.embedding_dims().into_iter().filter(|m| m.0 == 1).map(|m| m.2).collect()
    };
    let long = |i: usize| -> Vec<f32> { (0..32).map(|d| if d == i { 1.0 } else { 0.0 }).collect() };
    let mut db = KibanOmega::open(&dir.0, opts()).unwrap();
    // More than the 64 after which the index moves its centre.
    let ids: Vec<_> = (0..100)
        .map(|i| {
            let e = if i < 50 { embedding(i) } else { Vec::new() };
            let fact = (i < 2).then_some("fact");
            db.put_memory_cognitive(1, &text(i), &e, &["Someone"], 0.0, 1.0, i as f64, fact).unwrap().0
        })
        .collect();
    let other = remember(&db, 2, 7);
    let before: Vec<_> = (0..100).map(|i| found(&db, 1, i)).collect();
    assert!(before.iter().zip(&ids).all(|(f, id)| f.contains(id)));
    assert_eq!(dims(&db), [[DIM; 50], [0; 50]].concat());

    // Added where there was none.
    let late: Vec<_> = (50..100).map(embedding).collect();
    let set: Vec<_> = ids[50..].iter().zip(&late).map(|(id, e)| (*id, &e[..])).collect();
    assert_eq!(db.set_embeddings(1, &set).unwrap(), 50);
    assert_eq!(db.set_embeddings(1, &[(other, &late[0]), (MemoryId(1), &late[0])]).unwrap(), 0);
    assert_eq!(dims(&db), [DIM; 100]);

    // Another length only fits once the old ones are gone.
    db.set_embeddings(1, &[(ids[0], &long(0))]).unwrap();
    assert_eq!(dims(&db)[..2], [0, DIM]);
    let none: Vec<_> = ids.iter().map(|id| (*id, &[][..])).collect();
    db.set_embeddings(1, &none).unwrap();
    assert_eq!(dims(&db), [0; 100]);
    assert!(nearest(&db, 1, &embedding(3)).is_empty());
    let new: Vec<_> = (0..100).map(|i| long(i % 32)).collect();
    let set: Vec<_> = ids.iter().zip(&new).map(|(id, e)| (*id, &e[..])).collect();
    db.set_embeddings(1, &set).unwrap();

    // What was replaced is gone from the disk, and all else is as it was.
    db.purge_deleted().unwrap();
    for i in 0..100 {
        let e: Vec<u8> = embedding(i).iter().flat_map(|x| x.to_le_bytes()).collect();
        let copies = files_with(&dir.0, &e);
        assert_eq!(copies.is_empty(), i != 7, "old embedding {i} in {copies:?}");
    }
    forget(&db, 1, ids[40]);
    db.purge_deleted().unwrap();
    assert!(files_with(&dir.0, &text(40).as_bytes()[..10]).is_empty());
    for how in ["running", "checkpoint", "log"] {
        if how != "running" {
            drop(db);
            if how == "log" {
                std::fs::remove_file(dir.0.join("kiban_omega.ckpt")).unwrap();
            }
            db = KibanOmega::open(&dir.0, opts()).unwrap();
            assert_eq!(db.loaded_from_checkpoint(), how == "checkpoint");
        }
        assert_eq!(dims(&db), [32; 99], "{how}");
        for (i, id) in ids.iter().enumerate() {
            assert_eq!(found(&db, 1, i).contains(id), i != 40, "{how}: {i}");
            assert_eq!(nearest(&db, 1, &long(i % 32)).contains(id), i != 40, "{how}: {i}");
            assert_eq!(db.is_superseded(1, *id), i == 0, "{how}: {i}");
        }
        assert_eq!(nearest(&db, 2, &embedding(7)), [other]);
    }
}

/// The top list keeps more than the ten it shows. What it shows must not depend on that.
#[test]
fn the_top_list_is_right_whatever_was_deleted_or_added_before() {
    let dir = TempDir::new("top");
    let mut db = KibanOmega::open(&dir.0, opts()).unwrap();
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |n: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng as usize % n
    };
    // Importance and id, most important first.
    let mut live: Vec<(usize, MemoryId)> = Vec::new();
    let put = |db: &KibanOmega<_>, live: &mut Vec<_>, importance: usize| {
        let id = db.put_new(1, importance as f64, 1.0, b"text").unwrap().0;
        live.push((importance, id));
        live.sort_by_key(|m: &(usize, MemoryId)| std::cmp::Reverse(m.0));
    };
    // Every importance is there once: the lowest digits count.
    for n in 1..=100 {
        put(&db, &mut live, (1 + next(1000)) * 10_000 + n);
    }
    for step in 101..1500 {
        match next(10) {
            // Mostly from the top, sometimes from what is kept below it or from the rest.
            0..=5 if live.len() > 5 => {
                let below = [10, 10, 10, 40, live.len()][next(5)].min(live.len());
                let (_, id) = live.remove(next(below));
                db.delete_memory(1, id).unwrap().unwrap();
            }
            // Less important than everything there is.
            6 => put(&db, &mut live, step),
            _ => put(&db, &mut live, (1 + next(1000)) * 10_000 + step),
        }
        if step % 200 == 0 {
            drop(db);
            if step % 400 == 0 {
                std::fs::remove_file(dir.0.join("kiban_omega.ckpt")).unwrap();
            }
            db = KibanOmega::open(&dir.0, opts()).unwrap();
            assert_eq!(db.loaded_from_checkpoint(), step % 400 != 0);
        }
        let want: Vec<_> = live.iter().take(10).map(|m| m.1).collect();
        assert_eq!(listed(&db, 1).0, want, "step {step}, {} memories", live.len());
    }
    // Down to nothing.
    while !live.is_empty() {
        db.delete_memory(1, live.remove(0).1).unwrap().unwrap();
        let want: Vec<_> = live.iter().take(10).map(|m| m.1).collect();
        assert_eq!(listed(&db, 1).0, want, "{} memories", live.len());
    }
}

/// The new records of a call are written first and the old ones erased after. The power may go
/// in the middle of either.
#[test]
fn a_power_cut_while_embeddings_are_replaced_leaves_each_memory_one_of_the_two() {
    const N: usize = 40;
    let axis = |i: usize| -> Vec<f32> { (0..DIM).map(|d| f32::from(d == i)).collect() };
    let (old, new) = (|i: usize| axis(i % 8), |i: usize| axis(8 + i % 8));
    let new_ones: Vec<_> = (0..N).map(new).collect();
    let too_long = vec![0.0; 1 << 16];
    for seed in 0..60u64 {
        let backend = Arc::new(SimBackend::new(2));
        let db = KibanOmega::open_with_backend(backend.clone(), opts()).unwrap();
        let ids: Vec<_> = (0..N)
            .map(|i| db.put_memory_cognitive(1, &text(i), &old(i), &[], 0.0, 1.0, i as f64, None).unwrap().0)
            .collect();
        db.sync_all().unwrap();
        let set: Vec<_> = ids.iter().zip(&new_ones).map(|(id, e)| (*id, &e[..])).collect();
        // Which memories have the new embedding, after a power cut.
        let crash = |backend: &SimBackend, seed: u64| {
            let backend = Arc::new(backend.crash_and_reboot(seed));
            let db = KibanOmega::open_with_backend(backend.clone(), opts()).unwrap();
            assert_eq!(db.embedding_dims(), ids.iter().map(|id| (1, *id, DIM)).collect::<Vec<_>>());
            let is_new: Vec<bool> = (0..N)
                .map(|i| {
                    assert_eq!(db.get_id(ids[i]).unwrap().as_deref(), Some(text(i).as_bytes()));
                    let found = [old(i), new(i)].map(|e| nearest(&db, 1, &e).contains(&ids[i]));
                    assert_ne!(found[0], found[1], "seed {seed}, memory {i}: {found:?}");
                    found[1]
                })
                .collect();
            (backend, db, is_new)
        };

        let finished = seed % 3 == 0;
        let written = seed % 3 == 1;
        if finished {
            // The same memory twice in one call: the last one counts.
            let twice: Vec<_> = [(ids[N - 1], &new_ones[0][..])].into_iter().chain(set.clone()).collect();
            assert_eq!(db.set_embeddings(1, &twice).unwrap(), N + 1);
        } else {
            // Stops after 30 new records, before any old one is erased.
            let mut broken = set.clone();
            broken[30].1 = &too_long;
            assert!(db.set_embeddings(1, &broken).is_err());
            if written {
                db.sync_all().unwrap();
            }
        }
        let (backend, db, is_new) = crash(&backend, seed);
        let n = is_new.iter().filter(|x| **x).count();
        if finished {
            assert_eq!(n, N, "seed {seed}: it was durable when the call returned");
        } else {
            assert!(!is_new[30..].contains(&true));
            assert!(!written || n == 30, "seed {seed}: lost {} new records", 30 - n);
        }
        db.sync_all().unwrap();
        drop(db);
        let (backend, db, again) = crash(&backend, seed + 1000);
        assert_eq!(again, is_new, "seed {seed}: changed by opening it");
        // Whatever was left behind, it can be done again.
        assert_eq!(db.set_embeddings(1, &set).unwrap(), N);
        drop(db);
        let (backend, db, all_new) = crash(&backend, seed + 2000);
        assert_eq!(all_new, [true; N], "seed {seed}");
        // One alone is durable too, with nothing else written that would sync its lane.
        let one = seed as usize % N;
        assert_eq!(db.set_embeddings(1, &[(ids[one], &old(one))]).unwrap(), 1);
        drop(db);
        let is_new = crash(&backend, seed + 3000).2;
        assert!((0..N).all(|i| is_new[i] != (i == one)), "seed {seed}, memory {one}: {is_new:?}");
    }
}
