#!/usr/bin/env bash
# Run as a regular user from the project root. Kernel probes are opt-in.
set -euo pipefail
timeout 600 cargo test --release --lib --test bosses -- --nocapture
cargo build --examples
timeout 180 python3 tools/margit.py
bash tools/radahn.sh
timeout 180 python3 tools/malenia.py
if [[ ${1:-} == --kernel ]]; then
    sudo bash tools/dm-flakey.sh
    sudo bash tools/morgott.sh
else
    echo 'Skipped sudo probes. Use --kernel for dm-flakey and dm-log-writes.'
fi
