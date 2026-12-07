#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export CARGO_TARGET_DIR="$work/target" RUSTUP_TOOLCHAIN=nightly-2026-11-25
target=aarch64-apple-darwin
mkdir -p "$work/driver/src"
cp "$here/../width/driver/Cargo.toml" "$here/../width/driver/Cargo.lock" "$work/driver/"
cp "$here/driver.rs" "$work/driver/src/lib.rs"
cargo rustc --manifest-path "$work/driver/Cargo.toml" --locked --release --lib --target "$target" -- --emit=llvm-ir
ir=$(find "$CARGO_TARGET_DIR/$target/release" -name 'draw_width*.ll')
python3 "$here/project.py" "$ir" "${1:-$here/../../Fresh24NativePool.lean}"
