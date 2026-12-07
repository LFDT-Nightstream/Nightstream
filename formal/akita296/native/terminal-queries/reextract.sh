#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "${AKITA_REPO:?set the pinned Akita checkout}" && pwd)
test "$(git -C "$src" rev-parse HEAD)" = d50f700fb1a292395a717cef0e6f437c7ce2cdb1
git -C "$src" diff --quiet HEAD -- crates Cargo.toml Cargo.lock
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(cd "$src/crates/akita-verifier" && RUSTUP_TOOLCHAIN=nightly-2026-11-25 CARGO_TARGET_DIR="$work/target" \
  "${CHARON:?set the pinned Charon binary}" cargo --preset=aeneas --dest-file "$work/recover.llbc" \
  --start-from akita_verifier::terminal::direct --opaque '{impl core::fmt::Debug for _}' \
  --opaque '{impl core::fmt::Display for _}' -- --locked)
python3 "$here/extract.py" "$work/recover.llbc" "$work/recover.json.xz"
bash "$here/check.sh" "$work/recover.json.xz"
