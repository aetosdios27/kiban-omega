//! A memory is two records in the log: its text and its search record. Wherever a crash cuts the
//! log, both are there after the next open or none.
use kiban_omega::cognitive::HybridWeights;
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::wal::FileBackend;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const FRAME: u64 = 4096;
const LOG: &str = "wal_lane_00.log";

/// A directory that goes with the test.
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let name = format!("kiban_half_saved_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let dir = std::env::temp_dir().join(name);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn options(enable_parity: bool) -> KibanOmegaOptions {
    KibanOmegaOptions { num_lanes: 1, enable_parity, ..Default::default() }
}

fn copy(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            copy(&entry.path(), &to.join(entry.file_name()));
        } else {
            fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
}

/// Memory `i`, too long to share a frame with its search record. Every third is longer than one.
fn text(i: usize) -> String {
    let long = if i.is_multiple_of(3) { 6000 } else { 200 };
    format!("note{i} {}", "word ".repeat(long / 5))
}
fn embedding(i: usize) -> Vec<f32> {
    (0..768).map(|d| ((i * 31 + d * 17) % 101) as f32 / 50.0 - 1.0).collect()
}
fn save(db: &KibanOmega<FileBackend>, i: usize) {
    db.put_memory_cognitive(1, &text(i), &embedding(i), &["kiban"], 1e-5, 1.0, i as f64, None).unwrap();
}

/// The texts that `recent`, the top list and search know, each sorted.
fn known(db: &KibanOmega<FileBackend>) -> [Vec<String>; 3] {
    let read = |id| String::from_utf8(db.get_id(id).unwrap().unwrap()).unwrap();
    let recent = db.recent_for_agent(1, 10).iter().map(|m| read(db.memory_id_at(m.locator).unwrap())).collect();
    let top = db.top_important(1, 10).iter().map(|m| read(db.memory_id_at(m.locator).unwrap())).collect();
    let search = db.embedding_dims().into_iter().map(|(_, id, _)| read(id)).collect();
    [recent, top, search].map(|mut l: Vec<String>| {
        l.sort();
        l
    })
}

fn cut_everywhere(parity: bool, checkpoint: bool) {
    let dir = Dir::new();
    let store = dir.0.join("store");
    let before = if checkpoint {
        let db = KibanOmega::open(&store, options(parity)).unwrap();
        (0..2).for_each(|i| save(&db, i));
        drop(db);
        assert!(store.join("kiban_omega.ckpt").exists());
        2
    } else {
        0
    };
    let db = KibanOmega::open(&store, options(parity)).unwrap();
    let kept = fs::metadata(store.join(LOG)).unwrap().len() / FRAME;
    for i in before..6 {
        save(&db, i);
        db.sync_all().unwrap();
    }
    let crashed = dir.0.join("crashed");
    copy(&store, &crashed);
    drop(db);

    let frames = fs::metadata(crashed.join(LOG)).unwrap().len() / FRAME;
    let mut counts = Vec::new();
    for end in kept..=frames {
        let cut = dir.0.join(format!("cut{end}"));
        copy(&crashed, &cut);
        fs::OpenOptions::new().write(true).open(cut.join(LOG)).unwrap().set_len(end * FRAME).unwrap();
        // The second open finds what the first one left.
        for _ in 0..2 {
            let db = KibanOmega::open(&cut, options(parity)).unwrap();
            let [recent, top, search] = known(&db);
            assert_eq!(recent, search, "recent and search differ after a cut at frame {end} of {frames}");
            assert_eq!(top, search, "the top list and search differ after a cut at frame {end} of {frames}");
            let mut want: Vec<_> = (0..search.len()).map(text).collect();
            want.sort();
            assert_eq!(search, want, "a memory is missing or wrong after a cut at frame {end}");
            counts.push(search.len());
        }
        // The store goes on from here.
        let db = KibanOmega::open(&cut, options(parity)).unwrap();
        save(&db, 7);
        let hits = db.search_cognitive(1, "note7", &embedding(7), 9.0, 1, HybridWeights::default());
        assert_eq!(db.get_id(hits[0].memory_id).unwrap().unwrap(), text(7).as_bytes());
    }
    counts.dedup();
    assert_eq!(counts, (before..=6).collect::<Vec<_>>(), "some cut has to land after each memory");
}

#[test]
fn a_cut_log_has_whole_memories() {
    cut_everywhere(false, false);
}
#[test]
fn a_cut_log_has_whole_memories_with_parity() {
    cut_everywhere(true, false);
}
#[test]
fn a_cut_log_has_whole_memories_after_a_checkpoint() {
    cut_everywhere(false, true);
}
#[test]
fn a_cut_log_has_whole_memories_after_a_checkpoint_with_parity() {
    cut_everywhere(true, true);
}

/// `put_new` stores a text without a search record. Recovery must not take that for half a memory.
#[test]
fn a_plain_text_at_the_end_of_the_log_stays() {
    let dir = Dir::new();
    let (store, crashed) = (dir.0.join("store"), dir.0.join("crashed"));
    let db = KibanOmega::open(&store, options(true)).unwrap();
    save(&db, 0);
    let (id, token) = db.put_new(1, 1.0, 1.0, b"plain").unwrap();
    db.wait_durable(token).unwrap();
    copy(&store, &crashed);
    let db = KibanOmega::open(&crashed, options(true)).unwrap();
    assert_eq!(db.get_id(id).unwrap().unwrap(), b"plain");
    assert_eq!(db.recent_for_agent(1, 10).len(), 2);
}
