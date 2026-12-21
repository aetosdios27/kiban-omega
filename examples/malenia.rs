//! A fresh DB per trial. Send stdout to an independent witness before any outage.
use kiban_omega::{
    db::{KibanOmega, KibanOmegaOptions},
    wal::CausalTokenVec,
};
use std::{
    io::{self, BufRead, Write},
    path::Path,
};
fn payload(i: u64, lane: u16) -> Vec<u8> {
    let mut v = vec![lane as u8 + 1; if i.is_multiple_of(3) { 8193 } else { 257 }];
    v[..8].copy_from_slice(&i.to_le_bytes());
    v
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(&args[2]);
    if args[1] == "write" {
        std::fs::create_dir(path).expect("use a fresh directory");
    } else {
        assert_eq!(args[1], "verify");
        assert!(path.join("kiban_omega.meta").exists());
    }
    let db = KibanOmega::open(
        path,
        KibanOmegaOptions {
            num_lanes: 2,
            lang_codec: Some(kiban_omega::compress::LangCodec::train([
                &[1; 512][..],
                &[2; 512][..],
            ])),
            ..Default::default()
        },
    )
    .unwrap();
    if args[1] == "write" {
        for i in 1..=4096u64 {
            let mut deps = CausalTokenVec::empty();
            let mut lsns = [0; 2];
            for lane in 0..2u16 {
                let t = db
                    .put_key(
                        lane,
                        format!("trial/{i}/{lane}").as_bytes(),
                        &payload(i, lane),
                    )
                    .unwrap();
                deps.record_token(t);
                lsns[lane as usize] = t.lsn;
            }
            db.output_gate(&deps, || {
                println!("{i} {} {}", lsns[0], lsns[1]);
                io::stdout().flush().unwrap();
            });
            if i.is_multiple_of(16) {
                assert!(db.compact().lthash_verified);
            }
        }
    } else {
        let mut n = 0;
        for line in io::stdin().lock().lines() {
            let fields: Vec<u64> = line
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            n += 1;
            assert_eq!(fields.len(), 3);
            assert_eq!(fields[0], n);
            assert!(fields[1] > 0 && fields[2] > 0);
            for lane in 0..2 {
                let v = db.get_key(format!("trial/{n}/{lane}").as_bytes()).unwrap();
                assert!(v == payload(n, lane), "lost gate {n} lane {lane}");
            }
        }
        assert!(n > 0);
        println!("verified {n} gates");
    }
    std::process::exit(0);
}
