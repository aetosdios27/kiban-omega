//! P0.1 foundations: exclusive per-store lock, non-creating open, and retryable
//! `forget_fact` scrub after an interrupted delete.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use kiban_omega::db::{KibanOmega, KibanOmegaOptions};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kiban_p01_{name}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dir_contains_bytes(dir: &Path, needle: &[u8]) -> bool {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file()
            && let Ok(bytes) = std::fs::read(&path)
            && bytes.windows(needle.len()).any(|window| window == needle)
        {
            return true;
        }
    }
    false
}

#[test]
fn second_open_is_locked_until_first_handle_is_dropped() {
    let dir = TempDir::new("lock");
    let opts = KibanOmegaOptions {
        num_lanes: 2,
        checkpoint_on_close: false,
        ..Default::default()
    };

    let first = KibanOmega::open(dir.path(), opts.clone()).unwrap();
    let err = match KibanOmega::open(dir.path(), opts.clone()) {
        Ok(_) => panic!("second open should fail while the first handle is alive"),
        Err(err) => err,
    };
    assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    assert_eq!(err.to_string(), "store is locked by another process (kiban.lock)");

    drop(first);

    let reopened = KibanOmega::open(dir.path(), opts).unwrap();
    assert!(dir.path().join("kiban.lock").exists());
    drop(reopened);
}

#[test]
fn create_if_missing_false_does_not_create_anything() {
    let base = TempDir::new("missing");
    let missing = base.path().join("nested").join("store");
    let opts = KibanOmegaOptions {
        create_if_missing: false,
        ..Default::default()
    };

    let err = match KibanOmega::open(&missing, opts.clone()) {
        Ok(_) => panic!("open should fail for a missing store with create_if_missing=false"),
        Err(err) => err,
    };
    assert_eq!(err.kind(), io::ErrorKind::NotFound);
    assert!(!missing.exists());
    assert!(!base.path().join("nested").exists());
    assert_eq!(std::fs::read_dir(base.path()).unwrap().count(), 0);

    // An existing but uninitialized directory is also left untouched.
    let empty = TempDir::new("empty");
    let err = match KibanOmega::open(empty.path(), opts) {
        Ok(_) => panic!("open should fail for an empty directory with create_if_missing=false"),
        Err(err) => err,
    };
    assert_eq!(err.kind(), io::ErrorKind::NotFound);
    assert_eq!(std::fs::read_dir(empty.path()).unwrap().count(), 0);
}

#[test]
fn forget_fact_retry_purges_bytes_after_interrupted_delete() {
    let dir = TempDir::new("forget");
    let opts = KibanOmegaOptions {
        num_lanes: 2,
        checkpoint_on_close: false,
        ..Default::default()
    };
    let db = KibanOmega::open(dir.path(), opts).unwrap();

    let marker = "57931f0e8c2d4b6a";
    let (id, _) = db
        .put_memory_cognitive(
            3,
            &format!("memory 7 likes {marker}"),
            &[],
            &[],
            0.0,
            1.0,
            1.9,
            Some("deploy:region"),
        )
        .unwrap();
    db.sync_all().unwrap();
    assert!(
        dir_contains_bytes(dir.path(), marker.as_bytes()),
        "setup: marker should be in the store files"
    );

    // Simulate a process killed after the delete was logged, before purge_deleted ran.
    assert!(db.delete_memory(3, id).unwrap().is_some());
    assert!(
        dir_contains_bytes(dir.path(), marker.as_bytes()),
        "delete without purge should still leave raw bytes on disk"
    );

    // The chain has no live IDs left, so this retry deletes nothing; it must still purge.
    let deleted = db.forget_fact(3, "deploy:region").unwrap();
    assert!(deleted.is_empty());
    assert!(
        !dir_contains_bytes(dir.path(), marker.as_bytes()),
        "forget_fact retry left raw bytes on disk"
    );
}
