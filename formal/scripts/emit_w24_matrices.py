"""Regenerate the Small and Medium create matrix evaluations from the public DR-034 sparse matrices."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "akita296/fixtures"
SMALL = "97ff66bcd13a02534bd87a512eaf0b43c5e8d0fbe0c23b794c4de20ca72763e5"
MEDIUM = "b006461a2860c5b0159f60515953b76a3fa520e6b55112f70c68d8c202515c23"
SOURCES = {
    "medium.bin": "db993f7785297b317ca1b057d60e635810c6712a291375222a630b72c68f652d",
    "medium.json": "fcb1f308f62da22f39dd892d068a83203137473bd3a18710b64589bfeb7514e7",
    "interleaving.bin": "7d6c2b1d4b8a7a35336c1bab53760c199449def7f8ab61e20b55f26a688c1f3f",
    "interleaving.json": "a4f75a8c94f4e8a688b58ac4b08ca1251aa93db08d6d60ab3b943e226309cbfc",
    "small.bin": "1bf63b911b3af862ea7006268a730b5ea9ba92a879b4fb923ef4f878393bf483",
    "small.json": "7eac508ae6f664608ff2b56da5f015ad8138e2d6b36774aa1dc58424babc3613",
}


def verify_sources(directory):
    for name, expected in SOURCES.items():
        digest = sha256()
        with (directory / name).open("rb") as source:
            for block in iter(lambda: source.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"{name} differs from the registered circuit")
    subprocess.run(["lake", "build", "--wfail", "w24-matrices", "+W24MediumMatrixRows:olean",
                    "+W24CreateTargets:olean", "+W24CreateLedgers:olean", "+W24RegisteredSchedule:olean"], cwd=ROOT, check=True)


def matrix_evaluations(directory, option, cases):
    data = {}
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                        "scripts/check_w24_submission.lean", option, work], cwd=ROOT, check=True)
        for case in cases:
            points = Path(work) / f"{case}.json"
            rows = subprocess.check_output([ROOT / ".lake/build/bin/w24-matrices", directory, points])
            data[case] = dict(points=json.loads(points.read_text()), rows=json.loads(rows))
    return (json.dumps(data, sort_keys=True) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="output of emit_w24_profile.py --matrix-dir")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check and args.directory is None:
        parser.error("provide a matrix directory or --check")
    if args.directory:
        verify_sources(args.directory)
    for filename, digest, option, cases in [
        ("w24_matrices.json", SMALL, "--points", ("create", "rebound")),
        ("w24_medium_matrices.json", MEDIUM, "--medium-points", ("create", "coordinator", "utxo")),
    ]:
        output = FIXTURES / filename
        data = matrix_evaluations(args.directory, option, cases) if args.directory else output.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise SystemExit(f"unexpected matrix evaluations for {filename}")
        if args.check:
            if output.read_bytes() != data:
                raise SystemExit(f"{filename} differs from circuit evaluations")
        else:
            output.write_bytes(data)


if __name__ == "__main__":
    main()
