//! The part of tools/powercut/failed_sync.sh that runs inside the virtual machine.
//!
//! failed_sync first <db>   saves `first`, waits for /tmp/go, and saves more while the drive refuses
//! failed_sync later <db>   saves `later`
//! failed_sync check <db>   says whether both are there
//!
//! None of them closes the database.
use std::path::Path;
use std::time::Duration;

use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opts = KibanOmegaOptions { num_lanes: 1, ..Default::default() };
    let db = KibanOmega::open(Path::new(&args[2]), opts).unwrap_or_else(|err| {
        println!("open: {err}");
        std::process::abort()
    });
    let put = |text: &str| db.put_memory_cognitive(1, text, &[1.0, 0.0], &[], 1e-6, 1.0, 100.0, None).unwrap();
    let save = |text: &str| {
        let (id, token) = put(text);
        db.wait_durable(token).unwrap();
        std::fs::write(format!("/tmp/{text}"), id.0.to_string()).unwrap();
    };
    match args[1].as_str() {
        "first" => {
            save("first");
            while !Path::new("/tmp/go").exists() {
                std::thread::sleep(Duration::from_millis(5));
            }
            // More frames than parity can repair.
            for i in 0..12 {
                put(&format!("{i} {}", "x".repeat(3000)));
            }
            std::thread::sleep(Duration::from_millis(30));
            println!("sync: {}", if db.sync_all().is_err() { "REFUSED" } else { "ok" });
            // The next attempt of the flusher is over by then, and the one after has not begun.
            std::thread::sleep(Duration::from_micros(700));
        }
        "later" => {
            save("later");
            println!("later: CONFIRMED");
        }
        _ => {
            for name in ["first", "later"] {
                let id = std::fs::read_to_string(format!("/tmp/{name}")).ok().and_then(|id| id.parse().ok());
                let text = id.and_then(|id| db.get_id(MemoryId(id)).ok().flatten());
                println!("{name}: {}", if text.as_deref() == Some(name.as_bytes()) { "THERE" } else { "LOST" });
            }
        }
    }
    std::process::abort();
}
