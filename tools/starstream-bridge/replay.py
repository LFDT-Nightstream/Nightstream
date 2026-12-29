"""Reconstruct the Starstream create registrations and check the selected proof files."""

import argparse
import lzma
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = ROOT / "vectors/starstream/ordered_create"


def replay(out, modes):
    out.mkdir()
    for name in ("input.json", "rows.json"):
        with lzma.open(FIXTURE / (name + ".xz")) as source, (out / name).open("wb") as target:
            shutil.copyfileobj(source, target)
    shutil.copyfile(FIXTURE / "authorized-amount.wasm", out / "authorized-amount.wasm")
    subprocess.run([HERE / "build.sh", out], check=True)
    proofs = {"direct": FIXTURE / "direct.bin", "history": FIXTURE / "joint.bin"}
    for mode in modes:
        subprocess.run([ROOT / "formal/.lake/build/bin/bridge-replay",
                        out, mode, proofs[mode]], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new scratch directory")
    parser.add_argument("--mode", action="append", choices=["direct", "history"])
    args = parser.parse_args()
    replay(args.output.resolve(), args.mode or ["direct", "history"])
