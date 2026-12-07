#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
: "${SPONGEFISH_CRATE:?path to the published spongefish-0.8.0.crate archive}" "${SUPERNEO_FORMAL:?pinned SuperNeo Lake project with compiled imports}"
mkdir "${1:?supply a new output directory}"
out=$(cd "$1" && pwd)
mkdir "$out/pgl"
git -C "$repo" archive f22d22e11679e8aef6466f08e6eb796ba6878fa8 | tar -xf - -C "$out/pgl"
python3 - "$out" "$here" "$SPONGEFISH_CRATE" <<'PY'
from pathlib import Path
import hashlib
import sys
import tarfile
import tomllib

work, here, archive = map(Path, sys.argv[1:])
lock = work / "pgl/Cargo.lock"
source_lock = lock.read_text()
package, = [p for p in tomllib.loads(source_lock)["package"] if p["name"] == "spongefish"]
if package["version"] != "0.8.0" or hashlib.sha256(archive.read_bytes()).hexdigest() != package["checksum"]:
    raise ValueError("Spongefish archive differs from the pinned crate")
with tarfile.open(archive, "r:gz") as tar:
    tar.extractall(work, filter="data")
(work / "spongefish-0.8.0").rename(work / "spongefish")
entry = 'name = "spongefish"\nversion = "0.8.0"\n'
fields = f'source = "{package["source"]}"\nchecksum = "{package["checksum"]}"\n'
if source_lock.count(entry + fields) != 1:
    raise ValueError("unexpected Spongefish lock entry")
lock.write_text(source_lock.replace(entry + fields, entry))
suites = work / "spongefish/src/instantiations/suites.rs"
alias = "pub type Keccak = DuplexSponge<permutations::KeccakF1600, 200, 136>;"
source = suites.read_text()
if source.count(alias) != 1:
    raise ValueError("unexpected Spongefish Keccak declaration")
suites.write_text(source.replace(alias, (here / "keccak.rs").read_text()))
cargo = work / "pgl/Cargo.toml"
with cargo.open("a") as f:
    f.write('\n[patch.crates-io]\nspongefish = { path = "../spongefish" }\n')
crate = work / "pgl/crates/protogalattice"
with (crate / "src/compress/mod.rs").open("a") as f:
    f.write("\n" + (here / "opening.rs").read_text())
with (crate / "src/lib.rs").open("a") as f:
    f.write('\n#[cfg(feature="compress")]\npub use compress::{audit_native_w24_fixture, audit_prove_w24};\n')
(crate / "examples/field_fork.rs").write_text("""
fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    let dir = std::path::Path::new(&args[2]);
    match args[1].to_str().unwrap() {
        "prove" => protogalattice::audit_prove_w24(dir),
        "verify" => assert!(protogalattice::audit_native_w24_fixture(dir)),
        "reject" => assert!(!protogalattice::audit_native_w24_fixture(dir)),
        command => panic!("unknown command {command}"),
    }
}
""")
PY
export CARGO_PROFILE_RELEASE_LTO=false
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$out/target"}
(cd "$out/pgl" && cargo build --locked --release -p protogalattice --no-default-features --features compress,prover --example field_fork)
bin="$CARGO_TARGET_DIR/release/examples/field_fork"
cp -R "$here/input" "$out/fixture"
unset PGL_FORK_PREFIX PGL_AUDIT_DUPLEX
"$bin" prove "$out/fixture"
PGL_AUDIT_DUPLEX="$out/native.trace" "$bin" verify "$out/fixture"
run_case() (
    dir="$out/$1"
    mkdir "$dir"
    cp -R "$out/fixture" "$dir/fixture"
    python3 "$here/traces.py" prefix "$out" "$dir" "$2"
    export PGL_FORK_PREFIX="$dir/prefix"
    "$bin" prove "$dir/fixture"
    PGL_AUDIT_DUPLEX="$dir/fork.trace" "$bin" verify "$dir/fixture"
    (unset PGL_FORK_PREFIX; "$bin" reject "$dir/fixture")
    cp "$here/CheckFork.lean" "$dir/"
    cd "$SUPERNEO_FORMAL"
    lake env bash -eu -c '
        export LEAN_PATH="$1/.lake/akita-fresh-olean:$LEAN_PATH:$1/.lake/build/lib/lean"
        cd "$2"
        lean -DElab.async=false -DwarningAsError=true --run CheckFork.lean "$3"
    ' bash "$repo/formal" "$dir" "$2"
    python3 "$here/traces.py" check "$out" "$dir" "$2"
)
run_case root 57
run_case suffix 1228
