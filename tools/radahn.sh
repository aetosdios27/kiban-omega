#!/usr/bin/env bash
# Compile the production seqlock against Loom atomics in an isolated crate.
set -euo pipefail
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
mkdir "$dir/src"
cat > "$dir/Cargo.toml" <<'TOML'
[package]
name = "omega-radahn"
version = "0.0.0"
edition = "2024"
[dependencies]
loom = "0.7"
TOML
sed -e '/^#\[cfg(test)\]/,$d' -e 's/std::sync::atomic/loom::sync::atomic/g' -e 's/std::hint::spin_loop()/loom::thread::yield_now()/g' src/algebra/seqlock.rs > "$dir/src/lib.rs"
cat >> "$dir/src/lib.rs" <<'RS'
#[test]
fn two_publishers_one_reader() {
    use loom::{sync::Arc,thread};
    let mut model = loom::model::Builder::new();
    model.preemption_bound = Some(2);
    model.check(|| {
        let cell = Arc::new(AtomicSeqlock::<[u64;2],2>::new([0, !0]));
        let writers = [1,2].map(|v| {
            let c=cell.clone();
            thread::spawn(move || c.store([v,!v]))
        });
        let [a,b]=cell.load();
        assert!(a<=2 && a==!b);
        for w in writers { w.join().unwrap(); }
        let [a,b]=cell.load();
        assert!((1..=2).contains(&a) && a==!b);
    });
}
RS
CARGO_TARGET_DIR="$PWD/target/radahn" timeout 300 cargo test --manifest-path "$dir/Cargo.toml" --lib
