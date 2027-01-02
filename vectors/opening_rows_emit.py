#!/usr/bin/env python3
"""Regenerate vectors/opening_rows/ from the planner's schedule files and Akita's verifier.

Each vector holds one planner schedule file, verbatim, and what Akita d50f700 derives and logs
on it: the grinding plan, the size model, and the context records of its verifier while it
accepts one opening. It also holds the 215 bytes before the coefficients of that opening's two
commitments.

Usage, from the repository root:

    python3 vectors/opening_rows_emit.py --binary <test binary> --measurement <directory>
    python3 vectors/opening_rows_emit.py --trace <directory of saved dumps> --measurement <directory>

`--binary` is the release test binary of the crate `protogalattice` on the branch
`nico/opening-differential`, whose test `tests::opening_differential::opening_differential`
writes a dump in the mode `row`. `--measurement` holds `schedules/<name>/fp64_dense_recursive.aks`
and `artefacts/<map>-s1/`, as the measurement of DR-052, section 9, wrote them. Add `--check` to
compare with the committed files.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VECTOR = ROOT / "vectors/opening_rows"
AKITA = "d50f700"
ROWS = {"one_block": ("block26", "f29_p26"), "two_tables": ("tables25", "f29_p25x2"), "one_accumulator": ("one25", "f29_p25")}
RECORD = ["kind", "family", "invocation", "level", "stage", "round", "group", "limb", "detail", "atoms", "bytes", "challenge_bytes"]
HEADER = 215
TEST = "tests::opening_differential::opening_differential"


def pairs(line):
    return dict(pair.split("=", 1) for pair in line.split())


def dump(binary, schedule, artefact):
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "row.txt"
        mode = f"row {schedule} {artefact} {out}"
        subprocess.run([binary, TEST, "--exact", "--ignored"], check=True, cwd=scratch, env={**os.environ, "PGL_OPENING_DIFFERENTIAL": mode}, stdout=subprocess.DEVNULL)
        return out.read_text()


def render(schedule, text, headers):
    lines = text.splitlines()
    summary = pairs(lines[0].removeprefix("row "))
    runs = []
    for line in (line for line in lines if line.startswith("run ")):
        head, site = line.removeprefix("run ").split(" site=", 1)
        run = pairs(head)
        runs.append({"site": site, "kind": run["kind"], "loss": int(run["loss"]), "grind_bits": int(run["grind_bits"]), "nonce_bits": int(run["nonce_bits"]), "multiplicity": int(run["multiplicity"]), "set_bits": int(run["set_bits"])})
    records = [[int(pairs(line.removeprefix("record "))[name]) for name in RECORD] for line in lines if line.startswith("record ")]
    vector = {
        "akita": AKITA,
        "row_digest": summary["digest"],
        "bound": int(summary["bound"]),
        "fixed": int(summary["fixed"]),
        "payload_cap": int(summary["payload_cap"]),
        "nonce_cap": int(summary["nonce_cap"]),
        "extension_degree": int(summary["extension_degree"]),
        "order_bits": int(summary["order_bits"]),
        "commitment_headers": headers,
        "record_fields": RECORD,
    }
    body = json.dumps(vector, indent=1)[:-2]
    runs_text = ",\n".join("  " + json.dumps(run) for run in runs)
    records_text = ",\n".join("  " + json.dumps(record, separators=(",", ":")) for record in records)
    schedule_text = json.dumps(json.loads(schedule), separators=(",", ":"))
    return f'{body},\n "runs": [\n{runs_text}\n ],\n "records": [\n{records_text}\n ],\n "schedule": {schedule_text}\n}}\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--binary")
    source.add_argument("--trace")
    parser.add_argument("--measurement", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    measurement = Path(args.measurement).resolve()
    stale = []
    for name, (artefact, schedule) in ROWS.items():
        schedule_file = measurement / "schedules" / schedule / "fp64_dense_recursive.aks"
        text = (Path(args.trace) / f"{artefact}.txt").read_text() if args.trace else dump(str(Path(args.binary).resolve()), schedule_file, measurement / "artefacts" / f"{artefact}-s1")
        directory = measurement / "artefacts" / f"{artefact}-s1"
        headers = [(directory / f"commitment{group}.bin").read_bytes()[:HEADER].hex() for group in range(2)]
        rendered = render(schedule_file.read_text(), text, headers)
        json.loads(rendered)
        target = VECTOR / f"{name}.json"
        if args.check:
            if not target.exists() or target.read_text() != rendered:
                stale.append(name)
        else:
            VECTOR.mkdir(exist_ok=True)
            target.write_text(rendered)
    if stale:
        sys.exit(f"vectors/opening_rows differs for {', '.join(stale)}; regenerate with vectors/opening_rows_emit.py")


if __name__ == "__main__":
    main()
