//! `KibanOmegaOptions::low_memory` changes where data is and nothing else.

use std::collections::HashMap;
use std::path::PathBuf;

use kiban_omega::cognitive::{Bitemporal, HybridWeights, TimeTravel};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::retrieval::TypedCoverageConfig;
use kiban_omega::wal::FileBackend;

const DIM: usize = 64;

struct Store {
    dir: PathBuf,
    low_memory: bool,
    db: Option<KibanOmega<FileBackend>>,
}

impl Store {
    fn new(low_memory: bool) -> Self {
        let dir = std::env::temp_dir().join(format!("kiban-low-memory-{low_memory}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let mut store = Self { dir, low_memory, db: None };
        store.open(low_memory);
        store
    }

    fn open(&mut self, low_memory: bool) {
        self.db = None;
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            low_memory,
            arena_capacity: 256 * 1024,
            checkpoint_on_close: !self.low_memory,
            ..Default::default()
        };
        self.db = Some(KibanOmega::open(&self.dir, opts).unwrap());
    }

    fn db(&self) -> &KibanOmega<FileBackend> {
        self.db.as_ref().unwrap()
    }
}

fn embedding(seed: usize) -> Vec<f32> {
    let mut x = (seed as u32 + 1).wrapping_mul(0x9e37_79b1);
    let next = |_| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x as i32 as f32 / 2f32.powi(33)
    };
    (0..DIM).map(next).collect()
}

fn text(i: usize) -> String {
    format!("note {i} about project{} for team{} {}", i % 37, i % 5, "and so on ".repeat(i % 7))
}

/// All that can be read.
fn seen(store: &Store, ids: &[MemoryId]) -> Vec<String> {
    let db = store.db();
    let mut all: Vec<String> = ids.iter().map(|&id| format!("{:?}", db.get_id(id).unwrap())).collect();
    for q in (0..ids.len()).step_by(97) {
        let (words, near) = (format!("project{} team{}", q % 37, q % 5), embedding(q + 1));
        let weights = HybridWeights::default();
        all.push(format!("{:?}", db.search_cognitive(1, &words, &near, 1e6, 20, weights)));
        let back = TimeTravel { as_of_valid: Some(q as f64), ..Default::default() };
        all.push(format!("{:?}", db.search_cognitive_time_travel(1, &words, &near, 1e6, 20, weights, back)));
        all.push(format!("{:?}", db.search_cognitive_changes(1, &words, &near, 1e6, 20, weights, None)));
        all.push(format!("{:?}", db.search_cognitive_sessions(
            1, &words, &near, 1e6, 20, weights, &TypedCoverageConfig::default(), true, 600.0,
        )));
        // The second agent works on several projects.
        all.push(format!("{:?}", db.search_cognitive(2, &format!("{words} of Person{}", q % 3), &near, 1e6, 20, weights)));
    }
    all
}

#[test]
fn everything_reads_the_same() {
    let mut stores = [Store::new(false), Store::new(true)];
    // More than the rows of one chunk of the file (1 MiB).
    let n = 9000usize;
    let mut ids = Vec::new();
    for store in &stores {
        ids = (0..n)
            .map(|i| {
                let fact = i.is_multiple_of(9).then(|| format!("fact {}", i % 400));
                let (channel, kind) = if i % 4 == 0 { ("general", "chat") } else { ("", "") };
                store
                    .db()
                    .put_memory_cognitive_with_context(
                        1, &text(i), &embedding(i), &["team"], 0.0, 1.0, i as f64, fact.as_deref(),
                        channel, kind, false, HashMap::new(), Vec::new(),
                    )
                    .unwrap()
                    .0
            })
            .collect::<Vec<_>>();
        for i in 0..1200 {
            let (scope, who) = (format!("scope{}", i % 3), format!("Person{}", i % 3));
            let at = Bitemporal::point(i as f64);
            let near = embedding(i / 2);
            store.db().put_memory_scoped(2, &scope, &text(i), &near, &[&who], 0.0, 1.0, 0.0, None, at).unwrap();
        }
    }
    let same = |stores: &[Store; 2], when: &str| {
        let [a, b] = [&stores[0], &stores[1]].map(|s| seen(s, &ids));
        for (i, (a, b)) in a.iter().zip(&b).enumerate() {
            assert!(a == b, "{when}: {i}\n{a}\n{b}");
        }
    };
    same(&stores, "written");

    for store in &stores {
        let db = store.db();
        for &id in ids.iter().step_by(11) {
            assert!(db.delete_memory(1, id).unwrap().is_some());
        }
        let new: Vec<(MemoryId, Vec<f32>)> =
            ids.iter().skip(3).step_by(22).map(|&id| (id, embedding(id.0 as usize % 5000))).collect();
        let new: Vec<(MemoryId, &[f32])> = new.iter().map(|(id, e)| (*id, e.as_slice())).collect();
        db.set_embeddings(1, &new).unwrap();
    }
    same(&stores, "changed");
    stores.iter().for_each(|s| _ = s.db().try_compact().unwrap());
    same(&stores, "compacted");
    stores.iter().for_each(|s| _ = s.db().purge_deleted().unwrap());
    same(&stores, "purged");

    // Each way of keeping it reads what the other has written.
    for low_memory in [[false, true], [true, false], [true, true]] {
        for (store, low_memory) in stores.iter_mut().zip(low_memory) {
            store.open(low_memory);
        }
        same(&stores, &format!("reopened with {low_memory:?}"));
    }
    for store in stores {
        drop(store.db);
        // The file without a name leaves nothing behind.
        let names = std::fs::read_dir(&store.dir).unwrap().map(|e| e.unwrap().file_name());
        assert!(names.into_iter().all(|n| !n.to_string_lossy().contains("scratch")));
        std::fs::remove_dir_all(&store.dir).unwrap();
    }
}
