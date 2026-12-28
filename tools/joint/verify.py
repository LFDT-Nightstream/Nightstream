"""Replay the public create files locally with the Lean verifiers."""

import argparse
import json
import lzma
from pathlib import Path
import subprocess

from compare import FIXTURE, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path, help="public registration directory")
    parser.add_argument("--capture", type=Path, help="prepare registrations from compare.py's lean/ directory")
    args = parser.parse_args()
    public = args.registration.resolve()
    fields = public / "registration.json"

    def run(name, *args):
        subprocess.run(["lake", "exe", f"pgl-{name}", *args], cwd=ROOT / "formal", check=True)

    if args.capture:
        public.mkdir()
        run("export-create-registration", args.capture.resolve(), public)
        params = json.loads((FIXTURE / "parameters.json").read_bytes())
        with lzma.open(FIXTURE / "history.json.xz") as source:
            histories = [lane["history"] for lane in json.load(source)["lanes"]]
        fields.write_text(json.dumps(dict(pp=params["pp"], endpoints=[[[0] * 4, h[0]] for h in histories])))
        (public / "endpoints.json").write_text(json.dumps([h[2] for h in histories]))
    run("verify-create-file", "--test", "--reference", ROOT / "vectors/compressed/final_v1.bin")
    run("check-direct-terminal", "--test", public, fields, FIXTURE / "direct.bin")
    run("verify-create-file", "--test", public, FIXTURE / "joint.bin")


if __name__ == "__main__":
    main()
