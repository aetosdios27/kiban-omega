#!/usr/bin/env bash
# Compare the release wire format in both directions with a historical Git revision.
set -euo pipefail
cd "$(dirname "$0")/.."
base=${1:-$(git rev-parse HEAD)}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git show "$base:src/compress/lang_codec.rs" > "$tmp/old.rs"
cp src/compress/lang_codec.rs "$tmp/new.rs"
cat > "$tmp/check.rs" <<'RS'
#![allow(dead_code)]
mod old;
mod new;
fn main() {
    let mut rng = 1234567u64;
    let mut count = 0;
    let skew = vec![b'a'; 2_000_000];
    let binary = (0..=255u8).collect::<Vec<_>>();
    let text = b"memory: the quick brown fox jumped over the lazy dog. ";
    for corpus in [skew.as_slice(), binary.as_slice(), text.as_slice(), &[]] {
        let a = old::LangCodec::train([corpus]);
        let b = new::LangCodec::train([corpus]);
        for len in (0..=1600).chain([2048,4096,65535,65536,262144]) {
            for mode in 0..3 {
                let raw: Vec<u8> = (0..len).map(|i| match mode {
                    0 => b'a',
                    1 => text[i % text.len()],
                    _ => { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng as u8 }
                }).collect();
                let legacy = a.encode(&raw);
                let current = b.encode(&raw);
                assert_eq!(legacy, current, "len={len} mode={mode}");
                assert_eq!(b.decode(&legacy).as_deref(), Some(raw.as_slice()));
                assert_eq!(a.decode(&current).as_deref(), Some(raw.as_slice()));
                count += 1;
            }
        }
    }
    println!("{count} byte-identical encodings and bidirectional round trips passed");
}
RS
rustc --edition 2024 -O "$tmp/check.rs" -o "$tmp/check"
echo "baseline $(git rev-parse "$base")"
"$tmp/check"
