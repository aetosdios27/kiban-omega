//! A store closed in order must refuse spoiled files without changing any of them.
use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let at = std::env::temp_dir().join(format!(
            "kiban-damaged-{name}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&at);
        std::fs::create_dir_all(&at).unwrap();
        Self(at)
    }
}
impl Drop for Dir { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
type Files = BTreeMap<String, Vec<u8>>;
fn read(dir: &Path, prefix: &str, out: &mut Files) {
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap();
        let name = e.file_name().to_string_lossy().into_owned();
        let rel = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
        if e.file_type().unwrap().is_dir() { read(&e.path(), &rel, out) } else { out.insert(rel, std::fs::read(e.path()).unwrap()); }
    }
}
fn files(dir: &Path) -> Files { let mut out = Files::new(); read(dir, "", &mut out); out }
fn restore(dir: &Path, files: &Files) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    for (rel, bytes) in files {
        let path = dir.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
}
fn refuse(dir: &Path, opts: KibanOmegaOptions, want: &Files) {
    let err = match KibanOmega::open(dir, opts) { Ok(_) => panic!("damaged store opened"), Err(e) => e };
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
    assert_eq!(files(dir), *want, "a refused open changed files: {err}");
}
fn spoil(files: &mut Files, name: &str, way: u8, remove: usize) {
    match way {
        0 => { let n = files[name].len(); files.get_mut(name).unwrap().truncate(n.saturating_sub(remove).max(4097)); }
        1 => files.get_mut(name).unwrap()[4196] ^= 1,
        2 => files.get_mut(name).unwrap()[4096..8192].fill(0),
        _ => { files.remove(name); }
    }
}
fn check_ways(dir: &Dir, opts: KibanOmegaOptions, good: &Files, name: &str, remove: usize) {
    for way in 0..4u8 {
        let mut bad = good.clone();
        spoil(&mut bad, name, way, remove);
        restore(&dir.0, &bad);
        refuse(&dir.0, opts.clone(), &bad);
    }
}
fn wal_opts() -> KibanOmegaOptions {
    KibanOmegaOptions { num_lanes: 1, enable_parity: false, checkpoint_on_close: false, ..KibanOmegaOptions::default() }
}
#[test]
fn damaged_wal_after_clean_close_is_refused_without_changes() {
    let dir = Dir::new("wal");
    {
        let db = KibanOmega::open(&dir.0, wal_opts()).unwrap();
        for i in 0..40u8 {
            let token = db.put(format!("key{i:02}").as_bytes(), &[i; 1200]).unwrap();
            db.wait_durable(token).unwrap();
        }
        db.sync_all().unwrap();
    }
    let good = files(&dir.0);
    let log = "wal_lane_00.log";
    assert!(good[log].len() >= 8192);
    for way in 0..4u8 {
        let mut bad = good.clone();
        spoil(&mut bad, log, way, good[log].len() / 3);
        restore(&dir.0, &bad);
        let err = match KibanOmega::open(&dir.0, wal_opts()) { Ok(_) => panic!("opened damaged WAL, way {way}"), Err(e) => e };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
        assert!(err.to_string().contains("wal_lane_00.log is damaged at byte"), "{err}");
        assert_eq!(files(&dir.0), bad, "way {way} changed files");
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn pocket_opts(cold_on_disk: bool) -> KibanOmegaOptions {
    use kiban_omega::db::PocketL0Config;
    KibanOmegaOptions {
        num_lanes: 2, enable_parity: true, checkpoint_on_close: false,
        pocket_l0: Some(PocketL0Config {
            memory_budget: 4 << 20, commit_interval: std::time::Duration::from_millis(1),
            drain_at: 0.99, drain_to: 0.98, journal_checkpoint_bytes: u64::MAX,
            huge_pages: false, cold_on_disk,
        }),
        ..KibanOmegaOptions::default()
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn damaged_pocket_log_after_clean_close_is_refused_without_changes() {
    let dir = Dir::new("pocket-log");
    let opts = pocket_opts(false);
    {
        let db = KibanOmega::open(&dir.0, opts.clone()).unwrap();
        for i in 0..30u8 {
            let token = db.put(format!("key{i:02}").as_bytes(), &[i; 2048]).unwrap();
            db.wait_durable(token).unwrap();
        }
        db.sync_all().unwrap();
    }
    let good = files(&dir.0);
    let log = good.keys().filter(|k| k.starts_with("pocket-l0/epochs-") && !good[*k].is_empty()).max().cloned().unwrap();
    assert!(good[&log].len() >= 8192);
    check_ways(&dir, opts, &good, &log, 100);
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn damaged_cold_manifest_or_pocket_checkpoint_does_not_touch_wal() {
    let dir = Dir::new("cold-manifest");
    let opts = pocket_opts(true);
    {
        let db = KibanOmega::open(&dir.0, opts.clone()).unwrap();
        for i in 0..20u8 {
            let token = db.put(format!("key{i:02}").as_bytes(), &[i; 1024]).unwrap();
            db.wait_durable(token).unwrap();
        }
        let _ = db.put_new(0, 1.0, 10.0, &[7; 2000]).unwrap();
        db.drain_to_cold().unwrap();
        db.sync_all().unwrap();
    }
    let good = files(&dir.0);
    assert!(good.contains_key("cold/MANIFEST"));
    assert!(good.keys().any(|k| k.starts_with("wal_lane_") && k.ends_with(".log") && !good[k].is_empty()));
    let mut targets = vec!["cold/MANIFEST".to_string()];
    if let Some(ckpt) = good.keys().filter(|k| k.starts_with("pocket-l0/checkpoint-")).max() { targets.push(ckpt.clone()); }
    for name in targets {
        for delete in [false, true] {
            let mut bad = good.clone();
            if delete { bad.remove(&name); } else { bad.get_mut(&name).unwrap()[if name.starts_with("cold/") { 0 } else { 8 }] ^= 1; }
            restore(&dir.0, &bad);
            refuse(&dir.0, opts.clone(), &bad);
        }
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn failed_open_writes_no_clean_marker_or_checkpoint() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("failed-open");
    let mut opts = pocket_opts(true);
    opts.checkpoint_on_close = true;
    let cold = dir.0.join("cold");
    std::fs::create_dir_all(&cold).unwrap();
    std::fs::set_permissions(&cold, PermissionsExt::from_mode(0o500)).unwrap();
    if std::fs::File::create(cold.join("probe")).is_ok() {
        std::fs::set_permissions(&cold, PermissionsExt::from_mode(0o700)).unwrap();
        return; // Root can write anywhere.
    }
    assert!(KibanOmega::open(&dir.0, opts.clone()).is_err());
    std::fs::set_permissions(&cold, PermissionsExt::from_mode(0o700)).unwrap();
    assert!(!dir.0.join("kiban_omega.closed").exists(), "failed open wrote a clean marker");
    assert!(!dir.0.join("kiban_omega.ckpt").exists(), "failed open wrote a checkpoint");
    {
        let db = KibanOmega::open(&dir.0, opts).unwrap();
        let token = db.put(b"key", b"value").unwrap();
        db.wait_durable(token).unwrap();
    }
    assert!(files(&dir.0).contains_key("kiban_omega.closed"));
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn cold_clean_marker_covers_only_committed_files() {
    let dir = Dir::new("cold-committed");
    let opts = pocket_opts(true);
    {
        let db = KibanOmega::open(&dir.0, opts.clone()).unwrap();
        for i in 0..20u8 {
            let token = db.put(format!("key{i:02}").as_bytes(), &[i; 1024]).unwrap();
            db.wait_durable(token).unwrap();
        }
        let _ = db.put_new(0, 1.0, 10.0, &[7; 2000]).unwrap();
        db.drain_to_cold().unwrap();
        db.sync_all().unwrap();
    }
    let good = files(&dir.0);
    let run = good.keys().find(|k| k.starts_with("cold/") && k.ends_with(".run")).cloned().unwrap();
    let mut bad = good.clone();
    bad.get_mut(&run).unwrap()[0] ^= 1;
    restore(&dir.0, &bad);
    refuse(&dir.0, opts.clone(), &bad);

    restore(&dir.0, &good);
    std::fs::write(dir.0.join("cold/MANIFEST.new"), b"stale staging manifest").unwrap();
    std::fs::write(dir.0.join("cold/deadbeefdeadbeef.run"), b"orphan run").unwrap();
    let db = KibanOmega::open(&dir.0, opts).expect("transient cold files are not damage");
    drop(db);
    assert!(!dir.0.join("cold/MANIFEST.new").exists());
    assert!(!dir.0.join("cold/deadbeefdeadbeef.run").exists());
}
