"""Replay the public create files locally with the Lean verifiers."""

import argparse
from pathlib import Path
import subprocess
import sys

from compare import FIXTURE, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path, help="public registration directory")
    parser.add_argument("--capture", type=Path, help="prepare registrations from compare.py's lean/ directory")
    args = parser.parse_args()
    public = args.registration.resolve()
    direct, folded = public / "direct", public / "folded"
    fields = FIXTURE.parent / "registration.json"

    def run(name, *args):
        subprocess.run(["lake", "exe", f"pgl-{name}", *args], cwd=ROOT / "formal", check=True)

    if args.capture:
        sys.path.insert(0, str(ROOT / "vectors"))
        from starstream_check import joint_proof

        public.mkdir()
        run("export-create-registration", args.capture.resolve(), fields, public)
        (public / "joint.bin").write_bytes(joint_proof()[0])
    run("verify-create-file", "--test", "--reference", ROOT / "vectors/compressed/final_v1.bin")
    run("verify-create-file", "--test", folded, FIXTURE / "joint.bin")
    run("check-direct-terminal", "--test", direct, fields, public / "joint.bin")


if __name__ == "__main__":
    main()
