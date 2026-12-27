"""Replay the public create files locally. The direct opening uses the pinned Rust verifier."""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from compare import FIXTURE, ROOT, append_probe, sandbox


def direct_opening(request):
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp)
        data = json.loads(request.read_text())
        for key in ("session", "commitment", "opening"):
            (tree / f"{key}.bin").write_bytes(bytes(data[key]))
        coords = [*data["point"], data["value"]]
        (tree / "coordinates.bin").write_bytes(b"".join(struct.pack("<QQ", *pair) for pair in coords))
        sandbox(ROOT, tree)
        append_probe(tree / "crates/protogalattice/src/tests/compress.rs", "direct.rs")
        result = subprocess.run(
            ["cargo", "test", "--locked", "--release", "-p", "protogalattice",
             "--lib", "verify_lean_fresh_opening"],
            cwd=tree, check=True, text=True, stdout=subprocess.PIPE,
            env=dict(os.environ, JOINT_REQUEST=str(tree),
                     CARGO_TARGET_DIR=str(ROOT / "target/joint-opening")),
        )
        print(result.stdout, end="")
        if "1 passed;" not in result.stdout:
            raise RuntimeError("fresh Akita check did not run")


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
    with tempfile.TemporaryDirectory() as tmp:
        request = Path(tmp) / "request.json"
        run("check-direct-terminal", "--test", direct, fields, public / "joint.bin", request)
        direct_opening(request)


if __name__ == "__main__":
    main()
