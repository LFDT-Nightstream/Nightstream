"""Reproduce the DR-034 setup observations from the pinned Starstream circuit templates.

Run with --starstream PATH --memory PATH. See crates/pgl-starstream/live/README.md. The template
generator requires the adapter's cached Cargo dependencies and Rust 1.99.1. All
added accessors and builds are confined to temporary copies.
The source of the templates is PglTransactionProver::templates in the patched
starstream-proving-runtime/src/prove/pgl.rs. The local conversion function is
extracted verbatim except for the error type. The native loader and LaneSetup
compute all values, including the PP digests and the direct lane ranges. No trace, proof or
benchmark is needed. Use --write to update observations and memory metadata.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "formal/akita296/fixtures"
STARSTREAM = "dd771974fe9b426eacb594e5179f4c36a6775d6d"
PATCH = ROOT / "crates/pgl-starstream/live/starstream-live.patch"
REGISTRATIONS = {
    "w24_registration.json": ("small", "interleaving"),
    "w24_medium_registration.json": ("medium",),
}
NAMES = tuple(name for names in REGISTRATIONS.values() for name in names)


def verify_memory(memory):
    manifest = json.loads((ROOT / "vectors/memory_package/blocks.json").read_text())
    for name in NAMES:
        block = next(b for b in manifest["blocks"] if b["name"] == name)
        for filename, expected in block["files"].items():
            path = memory / name / filename
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if path.stat().st_size != expected["bytes"] or digest != expected["sha256"]:
                raise ValueError(f"Memory package mismatch at {path}")


def prepare(directory, starstream):
    app = directory / "Starstream"
    app.mkdir()
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "-C", starstream, "archive", STARSTREAM], stdout=archive, check=True)
        archive.seek(0)
        subprocess.run(["tar", "-xf", "-"], cwd=app, stdin=archive, check=True)
    subprocess.run(["git", "apply", PATCH], cwd=app, check=True)
    project = directory / "ProtogaLattice"
    shutil.copytree(ROOT / "crates", project / "crates", ignore=shutil.ignore_patterns("target"))
    shutil.copy(ROOT / "Cargo.toml", project)
    probe = directory / "Probe"
    (probe / "src").mkdir(parents=True)
    shutil.copy(app / "Cargo.lock", probe)
    deps = tomllib.loads((app / "Cargo.toml").read_text())["workspace"]["dependencies"]
    templates = [
        f'{name} = {{ git = "{deps[name]["git"]}", rev = "{deps[name]["rev"]}" }}'
        for name in ("nightstream", "neo-wasm")
    ]
    (probe / "Cargo.toml").write_text("""
[package]
name="w24-profile"
version="0.0.1"
edition="2024"
[dependencies]
""" + "\n".join(templates) + """
starstream-interleaving-prover={path="../Starstream/starstream-interleaving-prover",features=["pgl-proving"]}
pgl-starstream={path="../ProtogaLattice/crates/pgl-starstream"}
anyhow="1"
[profile.release]
opt-level=1
""")

    def append(name, text):
        with (project / "crates" / name).open("a") as target:
            target.write(text)

    append('protogalattice/src/circuit/fprime/assembly.rs','''
impl LaneAssembly {
    pub fn joined_size(&self) -> [usize; 4] {
        [self.attached.at.first_column, self.attached.at.first_row,
         self.block().columns()-9, self.block().rows()]
    }
}
''')
    append('protogalattice/src/folding/setup.rs','''
impl LaneSetup {
    pub fn direct_profile(&self) -> [usize; 8] {
        assert!(self.is_direct_fresh());
        let ranges = self.lane_ranges();
        [self.assignment_len(), self.direct_cols(), self.direct_used_rows(),
         self.direct_fresh_rounds(), self.direct_fresh_degree(), self.direct_named_len(),
         ranges[0].0, ranges.iter().map(|(lo,hi)|hi-lo).sum()]
    }
}
''')
    append('pgl-starstream/src/live/mod.rs','''
pub fn registration(fprime: &Path, dir: &Path, name: &str, template: &Segment) {
    let memory = packages::memory(dir, name).unwrap();
    let n = memory.n;
    let (block, assembly) = circuit(packages::fprime(fprime).unwrap(),memory,template).unwrap();
    let stats=block.stats();
    let [first_column, first_row, own, rows] = assembly.joined_size();
    let setup = VerifierCircuit::new(assembly, template, n).key.prover_setup();
    let [assignment, direct, used, rounds, degree, named, first_lane, uncovered] = setup.direct_profile();
    let key = setup.verifier_key();
    println!("{}",serde_json::json!({
        "name": name, "protocol": format!("{:?}",key.protocol()), "steps": n,
        "first_column": first_column, "first_row": first_row, "own_columns": own,
        "block_rows": rows, "template_rows": template.rows.len(), "variables": template.variables,
        "assignment_len": assignment, "direct_cols": direct, "used_rows": used,
        "rounds": rounds, "degree": degree, "named": named, "first_uncovered": first_lane,
        "uncovered": uncovered, "pp":key.pp().words().map(|f|f.get()),
        "application_rows":stats.rows, "application_lanes":stats.lane_columns,
        "application_fields":stats.field_columns, "application_words_read":stats.words_read,
        "application_view_words":stats.view_words, "application_bit_rows":stats.bit_rows,
        "application_linear_rows":stats.linear_rows, "application_products":stats.products,
        "application_sboxes":stats.sboxes
    }));
}
''')

    src = (app / 'starstream-proving-runtime/src/prove/pgl.rs').read_text()

    def grab(start, end):
        return src[src.index(f'\nfn {start}('):src.index(f'\nfn {end}(')].replace('wasmtime::Result','anyhow::Result')

    runtime = (app / "starstream-proving-runtime/src/prove.rs").read_text()
    if "const BATCH_SIZE: usize = 16;" not in runtime:
        raise ValueError("Unexpected interleaving batch size")
    (probe / 'src/main.rs').write_text('''
use neo_wasm::nebula::{WasmApplication,WasmSize};
use nightstream::{nebula::{self,live as capture},PrimeField64,application::Affine};
use pgl_starstream::{Fq,MemoryGeometry,Segment,Statement,R1csRow,Form};
use starstream_interleaving_prover::proving::{LiveInterleaving,Limits,ProofConfig};
use std::path::Path;
'''+grab('fq','coefficients')+grab('geometry','run_start')+grab('template','segments')+'''
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let name = &args[1];
    let t = if name == "interleaving" {
        let il = LiveInterleaving::new(ProofConfig::for_limits(Limits::SMALL_DEFAULTS,16).unwrap()).unwrap();
        template(&il.geometry(),il.circuit().unwrap()).unwrap()
    } else {
        let size = match name.as_str() {
            "small" => WasmSize::Small,
            "medium" => WasmSize::Medium,
            _ => panic!("unknown WASM template {name}"),
        };
        let app = size.application().unwrap();
        let g = size.geometry();
        template(&g, capture::circuit(&g, &app, app.r1cs(), &WasmApplication::columns()).unwrap()).unwrap()
    };
    for path in &args[3..] {
        pgl_starstream::live::registration(Path::new(path),Path::new(&args[2]),name,&t);
    }
}
''')
    subprocess.run(
        ["cargo", "+1.99.1", "build", "--release", "--offline", "-j", "5"], cwd=probe,
        env={**os.environ, "CARGO_TARGET_DIR": str(probe / "target")}, check=True,
    )
    return probe / "target/release/w24-profile"


def observe(program, memory):
    packages = [ROOT / "vectors" / name for name in ("lane_package_v2", "lane_package")]
    for name in NAMES:
        output = subprocess.check_output([program, name, memory / name, *packages], text=True)
        rows = [json.loads(line) for line in output.splitlines()]
        if [(row["name"], row["protocol"]) for row in rows] != [(name, "CompactV2"), (name, "V1")]:
            raise ValueError(f"Unexpected setup observations for {name}")
        yield from rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starstream", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True,
                        help=f"Directory with subdirectories {', '.join(NAMES)}")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    verify_memory(args.memory)
    with tempfile.TemporaryDirectory() as scratch:
        program = prepare(Path(scratch), args.starstream)
        observations = list(observe(program, args.memory))
    for filename, names in REGISTRATIONS.items():
        rows = [row for row in observations if row["name"] in names]
        target = FIXTURES / filename
        if args.write:
            target.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
        if rows != json.loads(target.read_text()):
            raise ValueError(f"The setup observations differ from {filename}")
    for name in NAMES:
        metadata = args.memory / name / f"memory_{name}.json"
        target = FIXTURES / metadata.name
        if args.write:
            shutil.copy(metadata, target)
        if metadata.read_bytes() != target.read_bytes():
            raise ValueError(f"The memory metadata differs from {metadata.name}")


if __name__ == "__main__":
    main()
