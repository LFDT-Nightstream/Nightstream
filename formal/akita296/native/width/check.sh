#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export CARGO_TARGET_DIR="$work/target" RUSTUP_TOOLCHAIN=nightly-2026-11-25
cargo rustc --manifest-path "$here/driver/Cargo.toml" --locked --release --lib -- --emit=llvm-ir -Cllvm-args=-unroll-force-peel-count=8
cargo run --manifest-path "$here/driver/Cargo.toml" --locked --release --quiet > "$work/dynamic"
ir=$(find "$CARGO_TARGET_DIR" -name 'draw_width*.ll')
python3 "$here/check.py" "$ir" "$work/dynamic" "${1:-$here/../../Fresh24NativeWidths.lean}"
