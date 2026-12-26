//! The hyperbolic index behind `KibanOmega`: deep neighbours, bands of radii, and that a store
//! still finds the same after deletes, new embeddings, crashes and reopens.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::manifold::MemoryId;
use kiban_omega::vector::{lorentz_boost_from_origin, lorentz_distance_f64};
use kiban_omega::sim::SimBackend;
use kiban_omega::wal::backend::StorageBackend;
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};

const DIM: usize = 32;
const AGENT: u32 = 7;
/// Radii are limited to this.
const MOST: f64 = 16.0;

fn opts() -> KibanOmegaOptions {
    KibanOmegaOptions { num_lanes: 2, arena_capacity: 256 * 1024, ..KibanOmegaOptions::default() }
}

fn open(disk: &Arc<SimBackend>) -> KibanOmega<SimBackend> {
    KibanOmega::open_with_backend(Arc::clone(disk), opts()).unwrap()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Spatial coordinates of a point in a random direction at this radius.
    fn at(&mut self, radius: f64) -> Vec<f64> {
        let v: Vec<f64> = (0..DIM).map(|_| (0..12).map(|_| self.next()).sum::<f64>() - 6.0).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / norm * radius.sinh()).collect()
    }
    /// A point about 1 away from another one.
    fn near(&mut self, center: &[f64]) -> Tangent {
        let r = 0.8 + 0.4 * self.next();
        Tangent::to(&lorentz_boost_from_origin(center, &self.at(r), 1.0).1)
    }
}

/// A point as the API takes it.
#[derive(Clone, Debug)]
struct Tangent {
    v: Vec<f32>,
    radius: Option<f32>,
}

impl Tangent {
    fn to(xs: &[f64]) -> Self {
        let norm = xs.iter().map(|x| x * x).sum::<f64>().sqrt();
        Self { v: xs.iter().map(|x| (x / norm) as f32).collect(), radius: Some(norm.asinh() as f32) }
    }
    fn radius(&self) -> f64 {
        self.radius.map_or_else(|| self.norm(), f64::from).min(MOST)
    }
    fn norm(&self) -> f64 {
        self.v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt()
    }
    /// The point that this really means, rounded coordinates and all.
    fn xs(&self) -> Vec<f64> {
        let times = self.radius().sinh() / self.norm();
        self.v.iter().map(|&x| f64::from(x) * times).collect()
    }
}

fn put<B: StorageBackend>(db: &KibanOmega<B>, p: &Tangent, t: f64) -> MemoryId {
    let bt = Bitemporal::point(t);
    db.put_memory_cognitive_hyperbolic(AGENT, "a memory", &p.v, p.radius, &[], 1e-9, 1.0, t, None, bt).unwrap().0
}

/// Compares searches with the truth and returns the recall@10. What is found has to have the right
/// distance and radius in any case.
fn recall<B: StorageBackend>(
    db: &KibanOmega<B>,
    live: &BTreeMap<MemoryId, Tangent>,
    queries: &[Tangent],
    band: Option<(f32, f32)>,
) -> f64 {
    let (mut found, mut all) = (0, 0);
    let points: Vec<(MemoryId, f64, Vec<f64>)> = (live.iter())
        .map(|(&id, p)| (id, p.radius(), p.xs()))
        .filter(|p| band.is_none_or(|(min, max)| (min..=max).contains(&(p.1 as f32))))
        .collect();
    for q in queries {
        let xs = q.xs();
        let mut truth: Vec<_> = points.iter().map(|p| (lorentz_distance_f64(&xs, &p.2, 1.0), p.0)).collect();
        truth.sort_by(|a, b| a.0.total_cmp(&b.0));
        let hits =
            db.search_cognitive_hyperbolic(AGENT, &q.v, q.radius, band.map(|b| b.0), band.map(|b| b.1), 10, 0);
        assert_eq!(hits.len(), truth.len().min(10));
        assert!(hits.windows(2).all(|two| two[0].distance <= two[1].distance));
        for hit in &hits {
            let distance = truth.iter().find(|t| t.1 == hit.memory_id).expect("a live memory in the band").0;
            // At the largest radius `f64` ends to be enough for the truth as well.
            let most = if q.radius() > 12.0 { 2e-2 } else { 2e-3 };
            assert!((f64::from(hit.distance) - distance).abs() < most, "{hit:?} {distance}");
            assert!((f64::from(hit.radius) - live[&hit.memory_id].radius()).abs() < 1e-3);
            found += usize::from(truth[..hits.len()].iter().any(|t| t.1 == hit.memory_id));
        }
        all += hits.len();
    }
    if all == 0 { 1.0 } else { found as f64 / all as f64 }
}

#[test]
fn neighbours_at_radius_10_are_found_and_survive_deletes_crashes_and_reopens() {
    let mut rng = Rng(0x1DB_7E57);
    let disk = Arc::new(SimBackend::new(2));
    let mut db = open(&disk);
    let centers: Vec<_> = (0..12).map(|_| rng.at(10.0)).collect();
    let mut live = BTreeMap::new();
    // Enough for the cones to be made anew a few times.
    for i in 0..3_000 {
        let p = rng.near(&centers[i % centers.len()]);
        live.insert(put(&db, &p, i as f64), p);
        if i == 100 || i == 1_700 {
            let queries: Vec<_> = centers.iter().map(|c| rng.near(c)).collect();
            assert!(recall(&db, &live, &queries, None) >= 0.99, "after {i}");
        }
    }
    let queries: Vec<_> = (0..60).map(|i| rng.near(&centers[i % centers.len()])).collect();
    let bands = [None, Some((9.5, 10.0)), Some((10.6, 10.65)), Some((0.0, 11.0)), Some((14.0, 16.0))];
    let check = |db: &KibanOmega<SimBackend>, live: &BTreeMap<MemoryId, Tangent>, when: &str| {
        for band in bands {
            let recall = recall(db, live, &queries, band);
            assert!(recall >= 0.99, "{recall} for {band:?} {when}");
        }
    };
    check(&db, &live, "at first");

    let gone: Vec<_> = live.keys().copied().filter(|id| id.0 % 3 == 0).collect();
    assert!(gone.len() > 500);
    for id in gone {
        assert!(db.delete_memory(AGENT, id).unwrap().is_some());
        live.remove(&id);
    }
    check(&db, &live, "after deletes");

    db.sync_all().unwrap();
    drop(db);
    let disk = Arc::new(disk.crash_and_reboot(11));
    db = open(&disk);
    check(&db, &live, "after a crash");

    db.compact();
    for i in 0..400 {
        let p = rng.near(&centers[i % centers.len()]);
        live.insert(put(&db, &p, 5_000.0 + i as f64), p);
    }
    let last = *live.keys().next().unwrap();
    db.delete_memory(AGENT, last).unwrap();
    live.remove(&last);
    check(&db, &live, "after more writes");
    db.sync_all().unwrap();
    drop(db);
    check(&open(&disk), &live, "after another reopen");
}

#[test]
fn a_checkpoint_has_the_radii() {
    let dir = std::env::temp_dir().join(format!("kiban_hyperbolic_db_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut rng = Rng(0xC4EC_7E57);
    let mut live = BTreeMap::new();
    let center = rng.at(8.0);
    {
        let db = KibanOmega::open(&dir, opts()).unwrap();
        for i in 0..600 {
            let mut p = rng.near(&center);
            if i % 5 == 0 {
                // The length of the vector is the radius, also if that is more than 6 or 16.
                let long = if i % 10 == 0 { 7.25 } else { 40.0 };
                p.v.iter_mut().for_each(|x| *x *= long);
                p.radius = None;
            }
            live.insert(put(&db, &p, i as f64), p);
        }
        db.sync_all().unwrap();
        db.flush_checkpoint().unwrap().unwrap();
    }
    let db = KibanOmega::open(&dir, opts()).unwrap();
    assert!(db.loaded_from_checkpoint());
    let queries: Vec<_> = live.values().step_by(17).cloned().collect();
    for band in [None, Some((7.0, 7.5)), Some((15.5, 16.0))] {
        assert!(recall(&db, &live, &queries, band) >= 0.99, "{band:?}");
    }
    drop(db);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_new_embedding_moves_the_point_and_keeps_the_radius() {
    let disk = Arc::new(SimBackend::new(2));
    let mut db = open(&disk);
    let one = |dim: usize, i: usize| {
        let mut v = vec![0.0f32; dim];
        v[i] = 1.0;
        v
    };
    let put = |db: &KibanOmega<SimBackend>, v: &[f32], radius| {
        let bt = Bitemporal::point(1.0);
        db.put_memory_cognitive_hyperbolic(AGENT, "x", v, radius, &[], 1e-9, 1.0, 1.0, None, bt).unwrap().0
    };
    let a = put(&db, &one(16, 0), Some(9.0));
    let b = put(&db, &one(16, 1), Some(3.0));
    // There was no model at the time.
    let c = put(&db, &[], Some(5.0));
    let (plain, _) = db.put_memory_cognitive(AGENT, "plain", &one(16, 5), &[], 1e-9, 1.0, 1.0, None).unwrap();
    let find = |db: &KibanOmega<SimBackend>, v: &[f32], radius: f32| -> Vec<(MemoryId, f32)> {
        let hits = db.search_cognitive_hyperbolic(AGENT, v, Some(radius), None, None, 10, 64);
        hits.iter().map(|h| (h.memory_id, h.radius)).collect()
    };
    assert_eq!(find(&db, &one(16, 0), 9.0), [(a, 9.0), (b, 3.0)]);

    db.set_embeddings(AGENT, &[(a, &one(16, 7)), (c, &one(16, 9)), (plain, &one(16, 7))]).unwrap();
    for _ in 0..2 {
        assert_eq!(find(&db, &one(16, 7), 9.0)[0], (a, 9.0));
        assert_eq!(find(&db, &one(16, 9), 5.0)[0], (c, 5.0));
        assert_eq!(find(&db, &one(16, 0), 9.0).len(), 3, "a plain memory stays out");
        let top = db.search_cognitive_hyperbolic(AGENT, &one(16, 7), Some(9.0), None, None, 1, 64)[0];
        assert!(top.distance < 1e-3, "{top:?}");
        db.sync_all().unwrap();
        drop(db);
        db = open(&disk);
    }

    // Another model with longer vectors: the old ones have to go first.
    db.set_embeddings(AGENT, &[(a, &[]), (b, &[]), (c, &[]), (plain, &[])]).unwrap();
    assert!(find(&db, &one(16, 7), 9.0).is_empty());
    db.set_embeddings(AGENT, &[(b, &one(24, 20)), (a, &one(24, 21))]).unwrap();
    for _ in 0..2 {
        assert_eq!(find(&db, &one(24, 21), 9.0), [(a, 9.0), (b, 3.0)]);
        assert!(find(&db, &one(16, 7), 9.0).is_empty());
        db.sync_all().unwrap();
        drop(db);
        db = open(&disk);
    }
}

#[test]
fn searches_and_deletes_during_the_upkeep_miss_nothing() {
    let db = open(&Arc::new(SimBackend::new(2)));
    let mut rng = Rng(0x2ACE_7E57);
    let centers: Vec<_> = (0..4).map(|_| rng.at(9.0)).collect();
    let first = rng.near(&centers[0]);
    let first_id = put(&db, &first, 0.0);
    let done = AtomicBool::new(false);
    let live = std::thread::scope(|s| {
        let writers: Vec<_> = (0..3u64)
            .map(|w| {
                let (db, centers) = (&db, &centers);
                s.spawn(move || {
                    let mut rng = Rng(0xA11C_E000 + w);
                    let mut live = BTreeMap::new();
                    for i in 0..1_200 {
                        let p = rng.near(&centers[i % centers.len()]);
                        let id = put(db, &p, i as f64);
                        // Some go at once, so that cones made meanwhile still have them.
                        if i % 3 == 0 {
                            db.delete_memory(AGENT, id).unwrap().unwrap();
                        } else {
                            live.insert(id, p);
                        }
                    }
                    live
                })
            })
            .collect();
        let reader = s.spawn(|| {
            while !done.load(Ordering::Acquire) {
                let hits = db.search_cognitive_hyperbolic(AGENT, &first.v, first.radius, None, None, 5, 64);
                assert_eq!(hits[0].memory_id, first_id);
                let ids: HashSet<_> = hits.iter().map(|h| h.memory_id).collect();
                assert_eq!(ids.len(), hits.len());
            }
        });
        let live: BTreeMap<_, _> = writers.into_iter().flat_map(|w| w.join().unwrap()).collect();
        done.store(true, Ordering::Release);
        reader.join().unwrap();
        live
    });
    let mut live = live;
    live.insert(first_id, first);
    let queries: Vec<_> = live.values().step_by(41).cloned().collect();
    assert!(recall(&db, &live, &queries, None) >= 0.99);
    // Everything that there should be, and nothing else.
    let hits = db.search_cognitive_hyperbolic(AGENT, &queries[0].v, None, None, None, 100_000, 0);
    assert_eq!(hits.iter().map(|h| h.memory_id).collect::<HashSet<_>>(), live.keys().copied().collect());
    // The other searches have it all as well.
    let hits = db.search_cognitive(AGENT, "memory", &queries[0].v, 1.0, 5, HybridWeights::default());
    assert_eq!(hits.len(), 5);
}
