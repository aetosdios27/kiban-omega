//! Run via tools/dm-flakey.sh on a disposable filesystem.
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use std::{path::Path, time::Duration};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let db = KibanOmega::open(
        Path::new(&args[2]),
        KibanOmegaOptions {
            num_lanes: 2,
            lang_codec: Some(kiban_omega::compress::LangCodec::train([
                &[0xa5; 8193][..],
                &[42; 12289][..],
            ])),
            bg_flush_interval: Duration::from_secs(60),
            ..Default::default()
        },
    )
    .unwrap();
    let bytes = vec![0xa5; 8193];
    match args[1].as_str() {
        "seed" => {
            db.put_key(0, b"stable", &bytes).unwrap();
            db.put_new(1, 3.25, 12345.5, b"remember").unwrap();
            db.sync_all().unwrap();
        }
        "fault" => {
            db.put_key(0, b"uncommitted", &bytes).unwrap();
            let err = db.sync_all().expect_err("faulted write acknowledged");
            eprintln!("sync_all failed as expected: {err}");
            assert!(matches!(err.raw_os_error(), Some(libc::EIO | libc::EROFS)));
        }
        "update" => {
            db.put_key(1, b"second", &[42; 12289]).unwrap();
            db.sync_all().unwrap();
        }
        "compact" => {
            db.wal()
                .compact_cold_records(
                    Some(&kiban_omega::compress::LangCodec::train([
                        &[0xa5; 8193][..],
                        &[42; 12289][..],
                    ])),
                    None,
                )
                .unwrap();
            db.sync_all().unwrap();
        }
        "verify" | "both" => {
            if let Some(value) = db.get_key(b"second") {
                assert!(value == [42; 12289]);
            } else {
                assert_ne!(args[1], "both");
            }
            assert!(db.get_key(b"stable").as_ref() == Some(&bytes));
            let top = db.top_important(1, 10);
            assert_eq!(top.len(), 1);
            assert_eq!((top[0].s0, top[0].t0), (3.25, 12345.5));
            eprintln!("durable bytes and decay metadata survived remount");
        }
        _ => panic!("unknown mode"),
    }
    std::process::exit(0); // Skip DB destructors, including any final flush.
}
