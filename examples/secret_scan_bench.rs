//! Latency of the pre-WAL secret scanner on ordinary agent text.
//!
//! ```text
//! cargo build --release --example secret_scan_bench
//! taskset -c 2 target/release/examples/secret_scan_bench            # every case, CSV on stdout
//! taskset -c 2 target/release/examples/secret_scan_bench known      # by number of known secrets
//! taskset -c 2 target/release/examples/secret_scan_bench hot        # one buffer over and over
//! taskset -c 2 target/release/examples/secret_scan_bench turns      # several slices of secrets
//! taskset -c 2 target/release/examples/secret_scan_bench loop detect code 4096 0 benign 3000
//! ```
//!
//! Each case walks 64 different texts, so the branch predictor cannot learn one buffer by heart.
//! `hot` does repeat a single one, for comparison with older numbers taken that way.
//! `read32` is the same walk with nothing but 32-byte loads, as the floor for this machine.
//!
//! `detect` and `scrub` pass the secrets as a slice, which gets compared with the one before for
//! every text. `registry` and `registry-scrub` are the same with a `SecretRegistry`, as the database
//! has it. It uses only the public API. Without these two it builds against older versions.

use kiban_omega::security::{
    KnownSecret, SecretRegistry, contains_secret_with_known, scrub_text_with_known,
};
use std::{hint::black_box, time::Instant};

const TEXTS: usize = 64;
const RUNS: usize = 9;
const SIZES: [usize; 4] = [64, 256, 1024, 4096];
const CORPORA: [&str; 5] = ["prose", "code", "urls", "json", "markdown"];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 16) % n as u64) as usize
    }
    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[self.below(from.len())]
    }
    fn token(&mut self, alphabet: &[u8], len: usize) -> String {
        (0..len)
            .map(|_| char::from(alphabet[self.below(alphabet.len())]))
            .collect()
    }
}

const ALNUM: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
const HEX: &[u8] = b"0123456789abcdef";

/// Plain sentences without `_ - : =`, like the text of the earlier 60.8 ps/byte figure.
const SENTENCES: &[&str] = &[
    "Alice lives in Oslo and builds deterministic distributed memory architectures in Rust with strict verification in 2026. ",
    "The user prefers short answers and asked us not to touch the staging database again. ",
    "We moved the meeting to Thursday because the review took longer than anyone expected. ",
    "Her flight lands at nine in the morning, so somebody should be at the airport by half past eight. ",
    "He said (twice) that the report was fine, but that the second chart needs a better title. ",
    "Remember to water the plants on the balcony, and leave a key with the neighbours. ",
    "What does the customer actually want? Nobody has asked them yet! ",
    "I tried the new recipe yesterday; it needs less salt and about ten more minutes in the oven. ",
    "The café on the corner closes at 6, which is too early for us. ",
    "Most of the failures came from one machine, and replacing its power supply fixed them. ",
    "They would rather have a slow answer that is right than a quick one that is not. ",
    "Zoe asked for the figures by region, quarter and product line. ",
];

const WORDS: &[&str] = &[
    "user", "session", "memory", "report", "index", "project", "search", "orders", "result",
    "export", "team", "status", "region", "github", "resource", "task", "store", "core", "share",
    "invoice",
];
const HOSTS: &[&str] = &[
    "https://github.com",
    "https://api.example.com",
    "https://docs.rs",
    "https://en.wikipedia.org",
    "http://localhost:8080",
    "https://news.ycombinator.com",
    "https://www.nousresearch.com",
];

fn uuid(rng: &mut Rng) -> String {
    let h = rng.token(HEX, 32);
    format!(
        "{}-{}-{}-{}-{}",
        &h[..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..]
    )
}

fn url(rng: &mut Rng) -> String {
    let mut out = rng.pick(HOSTS).to_string();
    for _ in 0..1 + rng.below(4) {
        out.push('/');
        out.push_str(rng.pick(WORDS));
        if rng.below(3) == 0 {
            out.push(['-', '_'][rng.below(2)]);
            out.push_str(rng.pick(WORDS));
        }
    }
    for (i, _) in (0..rng.below(4)).enumerate() {
        out.push(if i == 0 { '?' } else { '&' });
        out.push_str(rng.pick(WORDS));
        out.push('=');
        if rng.below(2) == 0 {
            out.push_str(&rng.below(100_000).to_string());
        } else {
            out.push_str(rng.pick(WORDS));
        }
    }
    out
}

fn corpus(name: &str, rng: &mut Rng) -> String {
    let mut out = String::new();
    match name {
        // This repository's own source and readme, as they are.
        "code" => {
            for text in [
                include_str!("../src/simd/bitweaving.rs"),
                include_str!("../src/simd/lthash.rs"),
                include_str!("../src/simd/gf256.rs"),
                include_str!("../src/simd/vector.rs"),
                include_str!("../src/security/lease.rs"),
            ] {
                out.push_str(text);
            }
        }
        "markdown" => out.push_str(include_str!("../README.md")),
        "prose" => {
            while out.len() < 100_000 {
                out.push_str(rng.pick(SENTENCES));
            }
        }
        "urls" => {
            while out.len() < 100_000 {
                let (a, b) = (url(rng), url(rng));
                let (w, v) = (rng.pick(WORDS), rng.pick(WORDS));
                out.push_str(&format!("{a} {w} {v}\nsee {b}, then the {w} "));
            }
        }
        "json" => {
            while out.len() < 100_000 {
                let (id, link) = (uuid(rng), url(rng));
                let (a, b, c) = (rng.pick(WORDS), rng.pick(WORDS), rng.pick(WORDS));
                let (n, m) = (rng.below(1_000_000), rng.below(60));
                out.push_str(&format!(
                    "{{\"id\":\"{id}\",\"created_at\":\"2026-12-{:02}T07:{m:02}:23.{:03}Z\",\
                     \"{a}_{b}\":{{\"{c}_count\":{n},\"is_active\":true,\"score\":0.{n}}},\
                     \"owner\":\"{a}.{b}@example.com\",\"tags\":[\"{b}\",\"{c}-{a}\"],\
                     \"source_url\":\"{link}\",\"note\":\"moved the {c} to {b}\"}}\n",
                    1 + rng.below(28),
                    rng.below(1000),
                ));
            }
        }
        _ => panic!("no corpus {name}"),
    }
    out
}

/// A mix of what people register: tokens with a common prefix, random keys, hex and passphrases.
fn known_secrets(count: usize) -> (Vec<String>, Vec<KnownSecret>) {
    let mut rng = Rng(0x5EED_0000_1234_ABCD);
    let raw: Vec<String> = (0..count)
        .map(|i| match i % 6 {
            0 | 1 => format!("internal:{}", rng.token(ALNUM, 12)),
            2 | 3 => rng.token(ALNUM, 32),
            4 => rng.token(HEX, 24),
            _ => format!(
                "{}-{}-{}{}",
                rng.pick(WORDS),
                rng.token(b"abcdefghijklmnoprstuvwy", 7),
                rng.pick(WORDS),
                rng.below(100)
            ),
        })
        .collect();
    let known = raw
        .iter()
        .enumerate()
        .map(|(i, s)| KnownSecret::new(format!("k{i}"), s.as_bytes()))
        .collect();
    (raw, known)
}

fn cut(text: &str, start: usize, len: usize) -> Option<&str> {
    text.get(start..start + len)
}

fn texts(
    name: &str,
    size: usize,
    raw: &[String],
    known: &[KnownSecret],
    secret: bool,
) -> Vec<String> {
    let mut rng = Rng(0xC0FF_EE00_1234_5678 ^ size as u64);
    let source = corpus(name, &mut rng);
    let mut out = Vec::new();
    let mut skipped = 0;
    while out.len() < TEXTS {
        let Some(text) = cut(&source, rng.below(source.len() - size), size) else {
            continue;
        };
        if contains_secret_with_known(text, known) {
            skipped += 1;
            assert!(skipped < 10_000, "{name} is not benign");
            continue;
        }
        if !secret {
            out.push(text.to_string());
            continue;
        }
        let value = if raw.is_empty() {
            format!("{}live_{}", "sk_", rng.token(ALNUM, 24))
        } else {
            raw[rng.below(raw.len())].clone()
        };
        let value = format!(" {value} ");
        let at = rng.below(size - value.len() + 1);
        let (Some(head), Some(tail)) = (text.get(..at), text.get(at + value.len()..)) else {
            continue;
        };
        let text = format!("{head}{value}{tail}");
        assert!(contains_secret_with_known(&text, known));
        out.push(text);
    }
    if skipped > 0 {
        eprintln!("{name} {size}: skipped {skipped} slices the scanner calls secret");
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn read32_avx2(bytes: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_si256(); 4];
    let (chunks, rest) = bytes.as_chunks::<128>();
    for chunk in chunks {
        for (i, acc) in acc.iter_mut().enumerate() {
            // SAFETY: `i < 4`, so the load ends within the 128-byte chunk.
            let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().add(32 * i).cast()) };
            *acc = _mm256_or_si256(*acc, v);
        }
    }
    for chunk in rest.as_chunks::<32>().0 {
        // SAFETY: the chunk is 32 bytes long.
        let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
        acc[0] = _mm256_or_si256(acc[0], v);
    }
    let a = _mm256_or_si256(
        _mm256_or_si256(acc[0], acc[1]),
        _mm256_or_si256(acc[2], acc[3]),
    );
    _mm256_movemask_epi8(a) as u64
}

fn read32(bytes: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was just detected.
        return unsafe { read32_avx2(bytes) };
    }
    bytes.iter().fold(0, |a, &b| a | u64::from(b))
}

struct Case {
    op: &'static str,
    corpus: &'static str,
    size: usize,
    known: usize,
    secret: bool,
}

fn run(op: &str, texts: &[String], registry: &SecretRegistry, rounds: usize) -> u64 {
    let mut acc = 0;
    let known = registry.secrets();
    match op {
        "registry" => {
            for _ in 0..rounds {
                for t in texts {
                    acc += u64::from(registry.contains_secret(black_box(t)));
                }
            }
        }
        "detect" => {
            for _ in 0..rounds {
                for t in texts {
                    acc += u64::from(contains_secret_with_known(black_box(t), known));
                }
            }
        }
        "registry-scrub" => {
            for _ in 0..rounds {
                for t in texts {
                    acc += black_box(registry.scrub_text(black_box(t))).text.len() as u64;
                }
            }
        }
        "scrub" => {
            for _ in 0..rounds {
                for t in texts {
                    acc += black_box(scrub_text_with_known(black_box(t), known))
                        .text
                        .len() as u64;
                }
            }
        }
        "copy" => {
            for _ in 0..rounds {
                for t in texts {
                    acc += black_box(black_box(t).as_str().to_owned()).len() as u64;
                }
            }
        }
        "read32" => {
            for _ in 0..rounds {
                for t in texts {
                    acc ^= read32(black_box(t.as_bytes()));
                }
            }
        }
        _ => panic!("no op {op}"),
    }
    acc
}

fn measure(cases: &[Case], hot: bool) {
    let sets: Vec<_> = [0, 83, 500, 5_000]
        .map(|n| {
            let (raw, known) = known_secrets(n);
            (n, (raw, SecretRegistry::new(known)))
        })
        .into_iter()
        .collect();
    let set = |n: usize| &sets.iter().find(|(m, _)| *m == n).unwrap().1;
    let prepared: Vec<_> = cases
        .iter()
        .map(|c| {
            let (raw, known) = set(c.known);
            let mut t = texts(c.corpus, c.size, raw, known.secrets(), c.secret);
            if hot {
                t.truncate(1);
            }
            // About 1.5 ms per run at the speed of a first try.
            let start = Instant::now();
            for _ in 0..20 {
                black_box(run(c.op, &t, known, 1));
            }
            let round = start.elapsed().as_secs_f64() / 20.;
            (t, known, ((1.5e-3 / round) as usize).clamp(1, 1_000_000))
        })
        .collect();
    let mut ns = vec![Vec::new(); cases.len()];
    for _ in 0..RUNS {
        for (i, (c, (t, known, rounds))) in cases.iter().zip(&prepared).enumerate() {
            black_box(run(c.op, t, known, 1));
            let start = Instant::now();
            black_box(run(c.op, t, known, *rounds));
            ns[i].push(start.elapsed().as_secs_f64() * 1e9 / (rounds * t.len()) as f64);
        }
    }
    println!("op,corpus,bytes,known,text,ns_median,ns_min,ns_max,ps_per_byte");
    for (c, ns) in cases.iter().zip(&mut ns) {
        ns.sort_by(f64::total_cmp);
        println!(
            "{},{},{},{},{},{:.2},{:.2},{:.2},{:.1}",
            c.op,
            c.corpus,
            c.size,
            c.known,
            if c.secret { "secret" } else { "benign" },
            ns[RUNS / 2],
            ns[0],
            ns[RUNS - 1],
            ns[RUNS / 2] * 1000. / c.size as f64
        );
    }
}

/// One text and several slices of 83 secrets, a different one for every call.
fn turns() {
    let sets: Vec<_> = (0..32).map(|_| known_secrets(83).1).collect();
    let text = &SENTENCES[0][..64];
    println!("slices,count,ns_min");
    for count in [1, 2, 4, 8, 16, 32] {
        let separate: Vec<_> = sets[..count].iter().map(|set| &set[..]).collect();
        let same_first: Vec<_> = (0..count).map(|i| &sets[0][..83 - i]).collect();
        for (name, slices) in [("separate", separate), ("same_first", same_first)] {
            // More than 16 that share a secret are made again every time.
            if name == "same_first" && count > 16 {
                continue;
            }
            let ns = (0..RUNS).map(|_| {
                let start = Instant::now();
                for known in slices.iter().cycle().take(20_000) {
                    black_box(contains_secret_with_known(black_box(text), black_box(known)));
                }
                start.elapsed().as_secs_f64() * 1e9 / 20_000.
            });
            println!("{name},{count},{:.2}", ns.fold(f64::MAX, f64::min));
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map_or("all", String::as_str);
    let mut cases = Vec::new();
    match mode {
        "all" => {
            for op in ["detect", "scrub"] {
                for corpus in CORPORA {
                    for known in [0, 83] {
                        for secret in [false, true] {
                            for size in SIZES {
                                cases.push(Case {
                                    op,
                                    corpus,
                                    size,
                                    known,
                                    secret,
                                });
                            }
                        }
                    }
                }
            }
            for op in ["read32", "copy"] {
                for size in SIZES {
                    cases.push(Case {
                        op,
                        corpus: "prose",
                        size,
                        known: 0,
                        secret: false,
                    });
                }
            }
        }
        "known" => {
            for corpus in CORPORA {
                for known in [0, 83, 500, 5_000] {
                    for op in ["detect", "registry"] {
                        for size in SIZES {
                            cases.push(Case {
                                op,
                                corpus,
                                size,
                                known,
                                secret: false,
                            });
                        }
                    }
                }
            }
        }
        "hot" => {
            for corpus in CORPORA {
                for known in [0, 83] {
                    for size in SIZES {
                        cases.push(Case {
                            op: "detect",
                            corpus,
                            size,
                            known,
                            secret: false,
                        });
                    }
                }
            }
            for size in SIZES {
                cases.push(Case {
                    op: "read32",
                    corpus: "prose",
                    size,
                    known: 0,
                    secret: false,
                });
            }
        }
        "turns" => return turns(),
        // One case for a fixed time, to look at with `perf stat` or `perf record`.
        "loop" => {
            let [_, op, corpus, size, known, text, ms] = &args[..] else {
                panic!("loop <op> <corpus> <bytes> <known> <benign|secret> <milliseconds>");
            };
            let (raw, known) = known_secrets(known.parse().unwrap());
            let t = texts(
                corpus,
                size.parse().unwrap(),
                &raw,
                &known,
                text == "secret",
            );
            let known = SecretRegistry::new(known);
            let ms: u128 = ms.parse().unwrap();
            let (start, mut rounds) = (Instant::now(), 0u64);
            while start.elapsed().as_millis() < ms {
                black_box(run(op, &t, &known, 16));
                rounds += 16;
            }
            let bytes = rounds as f64 * t.iter().map(String::len).sum::<usize>() as f64;
            println!(
                "{:.1} ps/byte, {bytes} bytes",
                start.elapsed().as_secs_f64() * 1e12 / bytes
            );
            return;
        }
        _ => panic!("no mode {mode}"),
    }
    measure(&cases, mode == "hot");
}
