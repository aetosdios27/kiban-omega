//! The per-agent lists are rebuilt by scanning a shard. These tests bound how often that
//! happens, and check that the lists are right when it does not.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::sim::SimBackend;
use kiban_omega::wal::StorageBackend;

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ko-recompute-{}-{n}", std::process::id()));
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

fn opts(num_lanes: usize) -> KibanOmegaOptions {
    KibanOmegaOptions { num_lanes, checkpoint_on_close: false, ..KibanOmegaOptions::default() }
}

/// How often the lists under `prefix` were rebuilt by a scan.
fn scans<B: StorageBackend + 'static>(db: &KibanOmega<B>, lane: usize, prefix: &str) -> u64 {
    db.wal().with_shard(lane, |st| st.crystals.get(prefix.as_bytes()).map_or(0, |c| c.recompute_count))
}

fn agent_prefix(agent: u32) -> String {
    format!("ag:{agent:06}:")
}

/// The ids in the recent list of `agent`, newest first.
fn recent<B: StorageBackend + 'static>(db: &KibanOmega<B>, agent: u32) -> Vec<MemoryId> {
    db.recent_for_agent(agent, 10).iter().map(|e| db.memory_id_at(e.locator).unwrap()).collect()
}

fn newest(ids: &[MemoryId]) -> Vec<MemoryId> {
    ids.iter().rev().take(10).copied().collect()
}

#[test]
fn cognitive_writes_never_scan_the_shard() {
    let disk = Arc::new(SimBackend::new(1));
    let mut ids = Vec::new();
    let write = |db: &KibanOmega<SimBackend>, ids: &mut Vec<MemoryId>| {
        for _ in 0..2000 {
            let t = ids.len() as f64;
            ids.push(db.put_memory_cognitive(3, "note", &[], &[], 1e-6, 1.0, t, None).unwrap().0);
        }
        assert_eq!(scans(db, 0, "kv:"), 0);
        assert_eq!(scans(db, 0, &agent_prefix(3)), 0);
        assert_eq!(recent(db, 3), newest(ids));
    };
    let db = KibanOmega::open_with_backend(disk.clone(), opts(1)).unwrap();
    write(&db, &mut ids);
    db.sync_all().unwrap();
    let after = KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(5)), opts(1)).unwrap();
    write(&after, &mut ids);
}

/// Memories of one batch share their time and importance. That used to empty the recent list
/// with every tenth write, and to cost a scan per memory when the store was reopened.
#[test]
fn a_batch_of_equal_memories_keeps_its_recent_list_and_replays_without_scans() {
    let disk = Arc::new(SimBackend::new(1));
    let db = KibanOmega::open_with_backend(disk.clone(), opts(1)).unwrap();
    let mut ids = Vec::new();
    for i in 0..3000 {
        ids.push(db.put_new(1, 1.0, 1000.0, b"imported").unwrap().0);
        if i < 100 {
            assert_eq!(recent(&db, 1), newest(&ids), "after {} writes", i + 1);
        }
    }
    db.sync_all().unwrap();
    let after = KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(9)), opts(1)).unwrap();
    assert_eq!(recent(&after, 1), newest(&ids));
    assert_eq!(scans(&after, 0, &agent_prefix(1)), 0);
}

#[test]
fn a_checkpoint_with_many_agents_reopens_with_one_scan_at_most() {
    const AGENTS: u32 = 300;
    for tail_deletes in [false, true] {
        let dir = TempDir::new();
        let mut ids: Vec<Vec<MemoryId>> = vec![Vec::new(); AGENTS as usize];
        let mut scans_before = vec![0; AGENTS as usize];
        {
            let db = KibanOmega::open(&dir.0, opts(2)).unwrap();
            // Agents have 3 to 32 memories: lists that are not full, full, and overflowing.
            let mut put = |agent: u32, t: usize| {
                ids[agent as usize].push(db.put_new(agent, 1.0, t as f64, b"memory").unwrap().0);
            };
            for round in 0..32 {
                (0..AGENTS).filter(|a| round < 3 + (*a as usize % 30)).for_each(|a| put(a, round));
            }
            assert!(db.flush_checkpoint().unwrap().is_some());
            for a in 0..AGENTS {
                scans_before[a as usize] = scans(&db, a as usize % 2, &agent_prefix(a));
            }
            for round in 0..3 {
                (0..AGENTS).for_each(|a| put(a, 100 + round));
            }
            if tail_deletes {
                // Old and new ones, enough to run the longer lists short.
                for agent in 0..AGENTS {
                    let list = &mut ids[agent as usize];
                    for _ in 0..list.len() * 2 / 3 {
                        let id = list.pop().unwrap();
                        assert!(db.delete_memory(agent, id).unwrap().is_some());
                    }
                }
            }
            db.sync_all().unwrap();
        }
        let db = KibanOmega::open(&dir.0, opts(2)).unwrap();
        assert!(db.loaded_from_checkpoint());
        assert_eq!(db.snapshot().live_keys, ids.iter().map(Vec::len).sum::<usize>());
        for a in 0..AGENTS {
            assert_eq!(recent(&db, a), newest(&ids[a as usize]), "agent {a}");
            let done = scans(&db, a as usize % 2, &agent_prefix(a)) - scans_before[a as usize];
            assert!(done <= u64::from(tail_deletes), "agent {a}: {done} scans");
        }
    }
}

/// `compact()` used to sync only because it went on to fill the deduplication cache. The cache
/// is off now. The sync has to stay.
#[test]
fn compacting_with_default_options_syncs_and_copies_no_values() {
    let disk = Arc::new(SimBackend::new(4));
    let quiet = KibanOmegaOptions { bg_flush_interval: Duration::from_secs(3600), ..opts(4) };
    let db = KibanOmega::open_with_backend(disk.clone(), quiet.clone()).unwrap();
    for i in 0..40u16 {
        db.put_key(i % 4, format!("k{i}").as_bytes(), b"value").unwrap();
    }
    db.compact();
    assert_eq!(db.dedup_stats().logical_writes, 0);
    let after = KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(3)), quiet).unwrap();
    for i in 0..40u16 {
        assert_eq!(after.get_key(format!("k{i}").as_bytes()).as_deref(), Some(b"value".as_slice()));
    }
}
