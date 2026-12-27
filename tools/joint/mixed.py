"""Generate and compare a mixed-length history proof using two disposable Rust builds."""

import argparse
import filecmp
import os
from pathlib import Path
import subprocess
import tempfile

from compare import ROOT, append_probe, sandbox


def proof(source, output):
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp)
        sandbox(source, tree)
        append_probe(tree / "crates/protogalattice/src/tests/lane_ivc/ivc_joint_memory.rs", "mixed.rs")
        subprocess.run(
            ["cargo", "test", "--locked", "--release", "-p", "protogalattice",
             "--lib", "mixed_history_proof"],
            cwd=tree, check=True,
            env=dict(os.environ, JOINT_MIXED=str(output),
                     CARGO_TARGET_DIR=str(ROOT / "target/joint-opening")),
        )
        if output.stat().st_size == 0:
            raise ValueError("empty mixed proof")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="clean original checkout")
    parser.add_argument("output", type=Path, help="new local directory")
    args = parser.parse_args()
    base = args.baseline.resolve()
    if base == ROOT or subprocess.check_output(["git", "status", "--porcelain"], cwd=base):
        parser.error("supply a clean separate checkout for the original Rust implementation")
    out = args.output.resolve()
    out.mkdir()
    proof(base, out / "original.bin")
    proof(ROOT, out / "generated.bin")
    for suffix, mode in (("bin", "--mixed"), ("ram", "--committed")):
        generated = out / f"generated.{suffix}"
        if not filecmp.cmp(out / f"original.{suffix}", generated, shallow=False):
            raise ValueError(f"{mode} proof bytes differ")
        subprocess.run(["lake", "exe", "pgl-verify-create-file", "--test", mode, generated],
                       cwd=ROOT / "formal", check=True)


if __name__ == "__main__":
    main()
