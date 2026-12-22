//! Starts a writer, `kill -9`s it at a random moment, reopens the store and checks that
//! every write it had confirmed is still there. Repeats.
//!
//! cargo run --release --example kill_me [rounds]
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config};
use kiban_omega::wal::FileBackend;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const KEYS: u64 = 100_000;
const BATCH: u64 = 5_000;

fn open(dir: &Path) -> std::io::Result<KibanOmega<FileBackend>> {
    KibanOmega::open(
        dir,
        KibanOmegaOptions {
            pocket_l0: Some(PocketL0Config::default()),
            ..Default::default()
        },
    )
}

/// Write number `n` sets key `n % KEYS` to `n`. Each batch is reported once it is on disk.
fn writer(dir: &Path, mut n: u64) -> std::io::Result<()> {
    let db = open(dir)?;
    let mut out = std::io::stdout().lock();
    loop {
        let mut last = None;
        for _ in 0..BATCH {
            n += 1;
            last = Some(db.put(&(n % KEYS).to_le_bytes(), &n.to_le_bytes())?);
        }
        db.wait_durable(last.expect("batch is not empty"))?;
        writeln!(out, "{n}")?;
    }
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|a| a == "--writer") {
        return writer(Path::new(&args[2]), args[3].parse().unwrap());
    }
    let rounds: u32 = args
        .get(1)
        .map_or(10, |a| a.parse().expect("number of rounds"));
    let dir = std::env::temp_dir().join(format!("kiban-kill-me-{}", std::process::id()));
    std::fs::create_dir(&dir)?;

    let mut confirmed = 0u64;
    let mut lost = 0u64;
    for round in 1..=rounds {
        let mut child = Command::new(std::env::current_exe()?)
            .arg("--writer")
            .arg(&dir)
            .arg(confirmed.to_string())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut lines = BufReader::new(child.stdout.take().expect("piped")).lines();
        // Let it confirm one batch, then pick a moment.
        let first = lines
            .next()
            .expect("writer stopped early")?
            .parse()
            .unwrap();
        let reader = std::thread::spawn(move || {
            lines
                .map_while(Result::ok)
                .filter_map(|l| l.parse().ok())
                .last()
                .unwrap_or(first)
        });
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        std::thread::sleep(Duration::from_millis(u64::from(nanos / 1000 % 1000)));
        child.kill()?; // SIGKILL: no destructors, no flush, no goodbye
        child.wait()?;
        let before = confirmed;
        confirmed = reader.join().unwrap();

        let t = Instant::now();
        let db = open(&dir)?;
        let reopened = t.elapsed();
        // The last confirmed write of each key, or a later one, must be there.
        let first = confirmed.saturating_sub(KEYS - 1).max(1);
        let missing = (first..=confirmed)
            .filter(|n| {
                let got = db.get(&(n % KEYS).to_le_bytes());
                got.is_none_or(|v| u64::from_le_bytes(v[..].try_into().unwrap()) < *n)
            })
            .count() as u64;
        lost += missing;
        println!(
            "kill -9 #{round:<3} {:>9} writes confirmed   back in {:>5.1} ms   {missing} lost",
            confirmed - before,
            reopened.as_secs_f64() * 1e3,
        );
        // Writes that were never confirmed may have survived. Number new ones after them.
        confirmed = (0..KEYS)
            .filter_map(|k| db.get(&k.to_le_bytes()))
            .map(|v| u64::from_le_bytes(v[..].try_into().unwrap()))
            .fold(confirmed, u64::max);
        db.sync_all()?;
    }
    std::fs::remove_dir_all(&dir)?;
    assert_eq!(lost, 0, "confirmed writes were lost");
    println!("\nstill here.");
    Ok(())
}
