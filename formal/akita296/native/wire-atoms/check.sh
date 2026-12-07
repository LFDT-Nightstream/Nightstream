#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
formal=$(cd "$src/../../.." && pwd)
akita=$(cd "${AKITA_REPO:?set the pinned Akita checkout}" && pwd)
test "$(git -C "$akita" rev-parse HEAD)" = d50f700fb1a292395a717cef0e6f437c7ce2cdb1
git -C "$akita" diff --quiet HEAD -- crates Cargo.toml Cargo.lock
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export RUSTUP_TOOLCHAIN=nightly-2026-11-25
export CARGO_TARGET_DIR="$work/target"
export PYTHONDONTWRITEBYTECODE=1
for driver in atom group; do
    mkdir -p "$work/$driver/src"
    cp "$src/Cargo.lock" "$work/$driver/"
    python3 - "$src/Cargo.toml.in" "$work/$driver/Cargo.toml" "$akita" "$driver" <<'PY'
from pathlib import Path
import sys
crate_type = {"atom": "cdylib", "group": "rlib"}[sys.argv[4]]
manifest = Path(sys.argv[1]).read_text()
Path(sys.argv[2]).write_text(manifest.replace("@AKITA@", sys.argv[3]).replace("@CRATE_TYPE@", crate_type))
PY
done
cp "$src/src/lib.rs" "$work/atom/src/"
cp "$src/src/lib.rs" "$work/group/src/atoms.rs"
cp "$src/group-driver/lib.rs" "$work/group/src/"
(cd "$work/atom" && cargo rustc --locked --release --target aarch64-apple-darwin -- --emit=llvm-ir)
ir=$(find "$work/target" -name 'native_wire.ll')
test -f "$ir"
python3 "$src/project_atoms.py" "$ir" "$work/NativeWire.lean"
(cd "$work/group" && "${CHARON:?set the pinned Charon executable}" cargo --mono --no-dedup-serialized-ast \
    --start-from crate::fields --start-from crate::extensions --start-from crate::atoms::field_atom \
    --start-from crate::atoms::extension_atom --start-from crate::atoms::field_encode --start-from crate::atoms::ext_encode \
    --include akita_transcript::proof_stream \
    --include spongefish::narg_verifier --include spongefish::narg_string --dest-file "$work/group.llbc" -- --locked)
python3 "$src/project_groups.py" "$work/group.llbc" "$work"
for name in NativeWire PinnedGroups; do cmp "$src/$name.lean" "$work/$name.lean"; done
cp "$src"/{Decoder,WordBytes,Groups,GroupWidths,RegisteredGroups}.lean "$work/"
lake_paths=$(cd "${SUPERNEO_FORMAL:?set the SuperNeo Lean project}" && lake env printenv LEAN_PATH)
export LEAN_PATH="$work:${PGL_W24_OLEANS:-$formal/.lake/akita-fresh-olean}:$lake_paths"
cd "$work"
for name in NativeWire Decoder WordBytes Groups GroupWidths PinnedGroups RegisteredGroups; do
    elan run leanprover/lean4:v4.36.0 lean -DElab.async=false -DwarningAsError=true -o "$name.olean" "$name.lean"
done
