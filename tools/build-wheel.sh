#!/usr/bin/env bash
# Builds Python wheels with the native library inside, into dist/. Publishes nothing.
#
#   tools/build-wheel.sh [target...]
#
# Any of them can be built on Linux: Zig (fetched by uv) brings the linkers and system headers.
# On a Mac, or with NATIVE=1, plain cargo is used.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ $# -gt 0 ]] || set -- x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu aarch64-apple-darwin x86_64-apple-darwin
[[ "$(uname)" == Darwin ]] && NATIVE=1
mkdir -p dist

for target in "$@"; do
    suffix="" ext=so
    case "$target" in
        x86_64-unknown-linux-gnu) platform=manylinux_2_28_x86_64 suffix=.2.28 ;;
        aarch64-unknown-linux-gnu) platform=manylinux_2_28_aarch64 suffix=.2.28 ;;
        aarch64-apple-darwin) platform=macosx_11_0_arm64 ext=dylib ;;
        x86_64-apple-darwin) platform=macosx_10_12_x86_64 ext=dylib ;;
        *) echo "unknown target: $target" >&2; exit 2 ;;
    esac
    if [[ -n "${NATIVE:-}" ]]; then
        cargo build --release -p kiban-omega-ffi --target "$target"
    else
        # Without wrappers: they do not know Zig's compiler.
        RUSTC_WRAPPER="" uv tool run --from cargo-zigbuild cargo-zigbuild build --release -p kiban-omega-ffi --target "$target$suffix"
    fi
    work="$(mktemp -d)"
    cp -r bindings/python/{pyproject.toml,setup.py,README.md,LICENSE,kiban_omega,kiban_omega_mcp} "$work"
    rm -f "$work"/kiban_omega/*.so "$work"/kiban_omega/*.dylib
    cp "target/$target/release/libkiban_omega_ffi.$ext" "$work/kiban_omega/"
    KIBAN_WHEEL_PLATFORM=$platform uv build --wheel "$work" --out-dir dist -q
    rm -rf "$work"
done
ls -l dist
