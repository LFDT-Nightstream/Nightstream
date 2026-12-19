"""Reproduce both DR-034 create submissions and verify them in separate ledger processes."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from emit_w24_profile import ROOT, stage_producer, verify_memory


def insert_after(path, anchor, addition):
    source = path.read_text()
    if source.count(anchor) != 1:
        raise ValueError(f"Unexpected W24 adapter at {path}")
    path.write_text(source.replace(anchor, anchor + addition))


def instrument(app):
    insert_after(
        app / "starstream-ledger/tests/proving/live_create.rs",
        "let mut prover = PglTransactionProver::with_commitment_key_budget(linked_packages()?, budget)?;",
        "\n    prover.set_wasm_profile(WasmProfile::Medium)?;",
    )
    insert_after(
        app / "starstream-proving-runtime/src/prove/pgl.rs",
        """let interleaving = run_start(
            self.interleaving.geometry(),
            &program,
            self.interleaving.initial_words(),
        )?;""",
        """
        for start in wasm.iter().map(|(_, x)| x).chain(std::iter::once(&interleaving)) {
            let g = start.plan.geometry();
            eprintln!("PGL_AUTH_START [{:?}, {:?}, {:?}]",
                start.initial.iter().map(|v| v.get()).collect::<Vec<_>>(),
                start.plan.start_words().map(|v| v.get()),
                [g.r, g.mu, g.w_ts, g.b_ops, g.b_scan, g.n, g.s_max]);
        }""",
    )


def capture(app, memory, output, medium):
    profile = "medium" if medium else "small"
    directory = output / profile
    wire = directory / "artifact"
    wire.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PGL_")}
    env.update({
        "CARGO_TARGET_DIR": str(app / "target"),
        "PGL_LIVE_FPRIME": str(ROOT / "vectors/lane_package_v2"),
        "PGL_LIVE_INTERLEAVING": str(memory / "interleaving"),
        f"PGL_LIVE_{profile.upper()}": str(memory / profile),
        "PGL_PROFILE_REPEATS": "2",
        "PGL_TEST_KEY_BUDGET_BYTES": "939515472",
        "PGL_TEST_EXPORT_WIRE": str(wire),
        "PGL_TEST_TRANSACTION": str(wire / "create-transaction.cbor"),
    })
    if not medium:
        env["PGL_LIVE_WASM_PROFILE"] = "small"

    def run(name, log):
        command = [
            "cargo", "+1.99.1", "test", "--locked", "--offline", "--release",
            "-p", "starstream-ledger", "--features", "proving", "--test", "proving",
            "--", f"live_create::{name}", "--exact", "--ignored", "--nocapture",
        ]
        with (directory / log).open("xb") as stream:
            subprocess.run(command, cwd=app, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        if "test result: ok. 1 passed;" not in (directory / log).read_text():
            raise ValueError(f"Test {name} did not run")

    if medium:
        run("piecewise_live_create_rejects_changed_boundaries_and_pieces", "prove.log")
        run("verify_exported_linked_create", "check.log")
    else:
        run("benchmark_live_pgl_create", "prove.log")
        run("verify_exported_joint_create", "start-check.log")
    emitter = Path(__file__).with_name("emit_w24_submission.py")
    subprocess.run([sys.executable, emitter, "--check", directory, *(["--medium"] if medium else [])], check=True)
    print(f"Reproduced {profile} and checked the exported transaction", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starstream", type=Path, required=True)
    parser.add_argument("--frontend", type=Path, default=ROOT)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("output", type=Path, help="New directory for both wire captures and logs")
    args = parser.parse_args()
    verify_memory(args.memory)
    args.output.mkdir()
    with tempfile.TemporaryDirectory() as scratch:
        app = stage_producer(Path(scratch), args.starstream, args.frontend)
        instrument(app)
        for medium in (False, True):
            capture(app, args.memory.resolve(), args.output.resolve(), medium)


if __name__ == "__main__":
    main()
