"""Emit the native joint memory builder with the repository's pinned toolchains."""

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
FORMAL = ROOT / "formal"
MODULE = ROOT / "crates/protogalattice/src/circuit/memory/joint/generated.rs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    subprocess.run(["lake", "build", "--wfail", "+scripts.Create.JointProgram"],
                   cwd=FORMAL, check=True)
    source = subprocess.check_output(
        ["lake", "env", "lean", "-DwarningAsError=true", "-DautoImplicit=false",
         "-DrelaxedAutoImplicit=false", "--run", "scripts/joint_rust.lean"], cwd=FORMAL)
    generated = subprocess.check_output(
        ["rustfmt", "--edition", "2024", "--emit", "stdout"], cwd=ROOT, input=source)
    if args.check:
        if MODULE.read_bytes() != generated:
            raise SystemExit(f"Regenerate {MODULE} with {Path(__file__)}")
    else:
        MODULE.write_bytes(generated)


if __name__ == "__main__":
    main()
