"""Reproduce DR-034 setup observations from the pinned static PGL circuits.

Use --templates DIR --memory DIR for offline assembly with this workspace's
Cargo.lock. Use --starstream PATH --capture NEW_DIR to produce the three
portable inputs separately. Supplying --memory with --starstream also runs
assembly. Both builds use Rust 1.99.1 with cached dependencies. Only --write
replaces the observations and memory metadata. See W24_PROFILE.md for inputs.

The producer follows PglTransactionProver::templates and LiveInterleaving::circuit
in crates/pgl-starstream/live/starstream-live.patch, using the original Starstream
and LFDT Nightstream revisions below. The temporary accessor exports the static
application only. The PGL reader reconstructs Segment with the same Form::new
conversion. No trace, witness or benchmark is needed.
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

from check_w24_profile import TEMPLATES, verify_template

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "formal/akita296/fixtures"
STARSTREAM = "dd771974fe9b426eacb594e5179f4c36a6775d6d"
NIGHTSTREAM_URL = "https://github.com/LFDT-Nightstream/Nightstream.git"
NIGHTSTREAM = "730c07e9b15a3598a651f6dd54f21f1b6101a76c"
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


def build(probe):
    subprocess.run(
        ["cargo", "+1.99.1", "build", "--release", "--offline", "-j", "5"], cwd=probe,
        env={**os.environ, "CARGO_TARGET_DIR": str(probe / "target")}, check=True,
    )
    return probe / "target/release/w24-profile"


def capture_program(directory, starstream):
    app = directory / "Starstream"
    app.mkdir()
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "-C", starstream, "archive", STARSTREAM], stdout=archive, check=True)
        archive.seek(0)
        subprocess.run(["tar", "-xf", "-"], cwd=app, stdin=archive, check=True)
    manifest = app / "Cargo.toml"
    old = "ff21a0b2a4f47d38dd69bb1a156b3eb4e5243dd0"
    text = manifest.read_text().replace(old, NIGHTSTREAM)
    deps = tomllib.loads(text)["workspace"]["dependencies"]
    pin = {"git": NIGHTSTREAM_URL, "rev": NIGHTSTREAM}
    for name in ("nightstream", "neo-math", "neo-ccs", "neo-application", "neo-wasm"):
        if deps[name] != pin:
            raise ValueError(f"Unexpected producer pin for {name}")
    manifest.write_text(text)
    if "const BATCH_SIZE: usize = 16;" not in (app / "starstream-proving-runtime/src/prove.rs").read_text():
        raise ValueError("Unexpected interleaving batch size")
    with (app / "starstream-interleaving-prover/src/batch/proving.rs").open("a") as target:
        target.write("""
pub fn static_circuit() -> (nebula::Geometry, nebula::live::Circuit) {
    let config = ProofConfig::for_limits(Limits::SMALL_DEFAULTS, 16).unwrap();
    let batch = Batch::new(config.batch_size).unwrap();
    let app = application(&batch, &config).unwrap();
    let circuit = nebula::live::circuit(&config.geometry, &app, &app, batch.relation.columns()).unwrap();
    (config.geometry, circuit)
}
""")
    probe = directory / "Capture"
    (probe / "src").mkdir(parents=True)
    shutil.copy(app / "Cargo.lock", probe)
    (probe / "Cargo.toml").write_text(f"""
[package]
name = "w24-profile"
version = "0.0.1"
edition = "2024"
[dependencies]
nightstream = {{ git = "{NIGHTSTREAM_URL}", rev = "{NIGHTSTREAM}" }}
neo-wasm = {{ git = "{NIGHTSTREAM_URL}", rev = "{NIGHTSTREAM}" }}
starstream-interleaving-prover = {{ path = "../Starstream/starstream-interleaving-prover" }}
[profile.release]
opt-level = 1
""")
    (probe / "src/main.rs").write_text(r"""
use neo_wasm::nebula::{WasmApplication, WasmSize};
use nightstream::{nebula::live, PrimeField64};
use std::io::{self, Write};

fn main() -> io::Result<()> {
    let name = std::env::args().nth(1).unwrap();
    let (g, circuit) = if name == "interleaving" {
        starstream_interleaving_prover::proving::static_circuit()
    } else {
        let size = match name.as_str() {
            "small" => WasmSize::Small,
            "medium" => WasmSize::Medium,
            _ => panic!("unknown WASM template"),
        };
        let app = size.application().unwrap();
        let g = size.geometry();
        let circuit = live::circuit(&g, &app, app.r1cs(), &WasmApplication::columns()).unwrap();
        (g, circuit)
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    let word = |x: usize| u32::try_from(x).unwrap().to_le_bytes();
    out.write_all(b"PGL-W24-1")?;
    for x in [g.r, g.mu, g.w_ts, g.b_ops, g.b_scan, g.n, g.s_max, circuit.op_words]
        .into_iter().chain(circuit.op_fields) {
        out.write_all(&word(x))?;
    }
    for r in [circuit.app_in, circuit.app_out, circuit.app_aux, circuit.op_slots] {
        out.write_all(&word(r.start))?;
        out.write_all(&word(r.end))?;
    }
    out.write_all(&word(circuit.state.len()))?;
    for name in circuit.state {
        out.write_all(&word(name.len()))?;
        out.write_all(name.as_bytes())?;
    }
    assert_eq!(circuit.declared_boolean.len(), circuit.variables);
    out.write_all(&word(circuit.variables))?;
    for b in circuit.declared_boolean {
        out.write_all(&[u8::from(b)])?;
    }
    out.write_all(&word(circuit.rows.len()))?;
    for form in circuit.rows.into_iter().flatten() {
        out.write_all(&form.constant_term().as_canonical_u64().to_le_bytes())?;
        out.write_all(&word(form.terms().len()))?;
        for (var, coeff) in form.terms() {
            out.write_all(&word(var.index()))?;
            out.write_all(&coeff.as_canonical_u64().to_le_bytes())?;
        }
    }
    out.flush()
}
""")
    return build(probe)


def prepare(directory):
    project = directory / "ProtogaLattice"
    shutil.copytree(ROOT / "crates", project / "crates", ignore=shutil.ignore_patterns("target"))
    for filename in ("Cargo.toml", "Cargo.lock"):
        shutil.copy(ROOT / filename, project)

    def append(name, text):
        with (project / "crates" / name).open("a") as target:
            target.write(text)

    append('protogalattice/src/circuit/fprime/assembly.rs','''
impl LaneAssembly {
    pub fn joined_matrices(&self) -> impl Iterator<Item = impl Iterator<Item = crate::Cell>> + '_ {
        self.attached.matrices()
    }

    pub fn joined_size(&self) -> [usize; 4] {
        [self.attached.at.first_column, self.attached.at.first_row,
         self.block().columns()-9, self.block().rows()]
    }
}
''')
    append('protogalattice/src/folding/setup.rs','''
impl LaneSetup {
    pub fn direct_lanes(&self) -> &[(usize, usize)] {
        self.lane_ranges()
    }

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
fn write_matrices(assembly: &LaneAssembly, path: &Path) -> std::io::Result<Vec<usize>> {
    use std::io::{BufWriter, Write};
    let mut out = BufWriter::new(std::fs::File::create_new(path)?);
    let mut counts = Vec::new();
    for matrix in assembly.joined_matrices() {
        let mut count = 0usize;
        for cell in matrix.filter(|cell| cell.val != Fq::ZERO) {
            out.write_all(&cell.row.to_le_bytes())?;
            out.write_all(&cell.col.to_le_bytes())?;
            out.write_all(&cell.val.get().to_le_bytes())?;
            count += 1;
        }
        counts.push(count);
    }
    out.flush()?;
    Ok(counts)
}

pub fn registration(fprime: &Path, dir: &Path, name: &str, template: &Segment, matrices: Option<&Path>) {
    let memory = packages::memory(dir, name).unwrap();
    let n = memory.n;
    let (block, assembly) = circuit(packages::fprime(fprime).unwrap(),memory,template).unwrap();
    let stats=block.stats();
    let [first_column, first_row, own, rows] = assembly.joined_size();
    let export = matrices.filter(|_| assembly.package().protocol() == protogalattice::LaneProtocol::CompactV2)
        .map(|dir| (dir, write_matrices(&assembly, &dir.join(format!("{name}.bin"))).unwrap()));
    let setup = VerifierCircuit::new(assembly, template, n).key.prover_setup();
    let [assignment, direct, used, rounds, degree, named, first_lane, uncovered] = setup.direct_profile();
    let key = setup.verifier_key();
    if let Some((dir, counts)) = export {
        let terms: Vec<_> = key.summary().terms().iter().map(|t| (t.coeff.get(), &t.mats)).collect();
        let file = std::fs::File::create_new(dir.join(format!("{name}.json"))).unwrap();
        serde_json::to_writer(file, &serde_json::json!({
            "pp": key.pp().words().map(|f| f.get()), "direct_cols": direct, "used_rows": used,
            "rounds": rounds, "lanes": setup.direct_lanes(), "terms": terms, "counts": counts,
        })).unwrap();
    }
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

    source = project / "crates/pgl-starstream/src/bin/w24-profile.rs"
    source.parent.mkdir(exist_ok=True)
    source.write_text(r"""
use pgl_starstream::{Fq, Form, MemoryGeometry, R1csRow, Segment, Statement};
use std::path::Path;

struct Template<'a>(&'a [u8]);

impl<'a> Template<'a> {
    fn bytes(&mut self, n: usize) -> &'a [u8] {
        let (value, tail) = self.0.split_at(n);
        self.0 = tail;
        value
    }
    fn word(&mut self) -> usize {
        u32::from_le_bytes(self.bytes(4).try_into().unwrap()) as usize
    }
    fn fq(&mut self) -> Fq {
        Fq::from_canonical(u64::from_le_bytes(self.bytes(8).try_into().unwrap())).unwrap()
    }
    fn form(&mut self) -> Form {
        let constant = self.fq();
        let terms = (0..self.word()).map(|_| (self.word() as u32, self.fq())).collect();
        Form::new(terms, constant)
    }
    fn range(&mut self) -> std::ops::Range<u32> {
        self.word() as u32..self.word() as u32
    }
    fn read(mut self) -> Segment {
        assert_eq!(self.bytes(9), b"PGL-W24-1");
        let geometry = MemoryGeometry {
            r: self.word(), mu: self.word(), w_ts: self.word(), b_ops: self.word(),
            b_scan: self.word(), n: self.word(), s_max: self.word(),
        };
        let op_words = self.word();
        let op_fields = std::array::from_fn(|_| self.word());
        let app_in = self.range();
        let app_out = self.range();
        let app_aux = self.range();
        let op_slots = self.range();
        let state = (0..self.word()).map(|_| {
            let n = self.word();
            std::str::from_utf8(self.bytes(n)).unwrap().to_owned()
        }).collect();
        let variables = self.word();
        let declared_boolean = self.bytes(variables).iter().map(|b| *b == 1).collect();
        let circuit_rows = self.word();
        let rows = (0..circuit_rows).map(|_| R1csRow {
            a: self.form(), b: self.form(), c: self.form(),
        }).collect();
        assert!(self.0.is_empty());
        Segment {
            geometry, variables, circuit_rows, rows, declared_boolean, state,
            app_in, app_out, app_aux, op_slots, op_words, op_fields,
            name: String::new(), index: 0, segments: 0, carry_in: vec![], carry_out: vec![],
            state_in: [Fq::ZERO; 4], state_out: [Fq::ZERO; 4],
            steps: vec![], trace: vec![], rom: vec![], ram: vec![],
            statement: Statement { steps: 0, segments: 0, final_ts: 0, final_root: [Fq::ZERO; 4] },
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    let t = Template(&std::fs::read(&args[1]).unwrap()).read();
    let matrices = args.get(6).map(Path::new);
    for path in &args[4..6] {
        pgl_starstream::live::registration(Path::new(path), Path::new(&args[2]), args[3].to_str().unwrap(), &t, matrices);
    }
}
""")
    subprocess.run(
        ["cargo", "+1.99.1", "build", "--release", "--frozen", "-j", "5", "--bin", "w24-profile"],
        cwd=project, check=True,
        env={**os.environ, "CARGO_TARGET_DIR": str(project / "target"),
             "CARGO_PROFILE_RELEASE_OPT_LEVEL": "1", "CARGO_PROFILE_RELEASE_LTO": "false"},
    )
    return project / "target/release/w24-profile"


def capture(program, templates):
    for name in NAMES:
        path = templates / f"{name}.w24"
        with path.open("xb") as dest:
            subprocess.run([program, name], stdout=dest, check=True)
        verify_template(path, name)


def stage_inputs(source, scratch):
    for name in NAMES:
        path = source / f"{name}.w24"
        if path.stat().st_size != TEMPLATES[name][0]:
            raise ValueError(f"Unexpected template size at {path}")
        target = scratch / path.name
        shutil.copyfile(path, target)
        verify_template(target, name)


def observe(program, templates, memory, matrix_dir):
    packages = [ROOT / "vectors" / name for name in ("lane_package_v2", "lane_package")]
    for name in NAMES:
        template = templates / f"{name}.w24"
        command = [program, template, memory / name, name, *packages]
        if matrix_dir and name in REGISTRATIONS["w24_registration.json"]:
            command.append(matrix_dir)
        output = subprocess.check_output(command, text=True)
        rows = [json.loads(line) for line in output.splitlines()]
        if [(row["name"], row["protocol"]) for row in rows] != [(name, "CompactV2"), (name, "V1")]:
            raise ValueError(f"Unexpected setup observations for {name}")
        yield from rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--templates", type=Path, help="Directory of pinned .w24 files")
    source.add_argument("--starstream", type=Path, help="Optional producer checkout for fresh capture")
    parser.add_argument("--capture", type=Path, help="New directory for --starstream template output")
    parser.add_argument("--memory", type=Path, help=f"Directory with subdirectories {', '.join(NAMES)}")
    parser.add_argument(
        "--matrix-dir", type=Path, metavar="DIR",
        help="New directory for CompactV2 small and interleaving JSON metadata and matrix-major "
             "nonzero cells (little-endian u32 row, u32 column, u64 value)",
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.capture and not args.starstream:
        parser.error("--capture requires --starstream")
    if not args.memory and (not args.capture or args.write or args.matrix_dir):
        parser.error("--memory is required to reproduce or write observations")
    if args.matrix_dir:
        try:
            args.matrix_dir.mkdir()
        except FileExistsError:
            parser.error(f"--matrix-dir must not exist: {args.matrix_dir}")
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        templates = directory / "templates"
        templates.mkdir()
        if args.templates:
            stage_inputs(args.templates, templates)
        else:
            capture(capture_program(directory, args.starstream), templates)
            if args.capture:
                shutil.copytree(templates, args.capture)
            if not args.memory:
                return
        verify_memory(args.memory)
        observations = list(observe(prepare(directory), templates, args.memory, args.matrix_dir))
    for filename, names in REGISTRATIONS.items():
        rows = [row for row in observations if row["name"] in names]
        target = FIXTURES / filename
        encoded = (json.dumps(rows, indent=2, sort_keys=True) + "\n").encode()
        if args.write:
            target.write_bytes(encoded)
        if target.read_bytes() != encoded:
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
