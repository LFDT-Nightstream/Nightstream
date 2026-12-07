#!/usr/bin/env python3
"""Check vectors/golden/poseidon2/ with implementations independent of Lean's.

Usage:  python3 vectors/golden_check.py

From the records alone (DR-008, DR-009, DR-010, DR-011, DR-014 and DR-030), on the golden run of
lane_golden/poseidon2/run.json, which lane_golden_check.py checks:

- setup.json: every sample key element is recomputed with common_check's key_element (Python's
  hashlib.shake_128), and the public-parameter digest with its pp_digest, DR-008's sponge
  (poseidon2_params) over the seed, kappa, m, the circuit's encoding at its own sizes, which ends
  with the state width, and the golden run's layout words, under DR-015's parameter words at the
  run's shape, which DR-027 and DR-030 keep and the file's pp_params must be. The layout words,
  pp_layout, are the span layout's with every column a field value: the head m and no span
  (DR-030's unit H7b2, DR-033's item 4).
- circuit.json: the circuit is the golden run's application with its rows unpadded; the layout of
  the columns, matrix 1's output rows (each output column minus its output form, on the rows after
  the S-boxes, where matrix 0 has no cell), and the output forms, evaluated at every step's
  assignment of the golden run, are poseidon2_params' permutation of the step's input state, which
  the assignment holds with its output state; the example's outputs are its permutation, and its
  inputs the run's first input state.

It exits 1 on any mismatch.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_check as cc  # noqa: E402

ROOT = HERE / "golden" / "poseidon2"
RUN = HERE / "lane_golden" / "poseidon2" / "run.json"
Q = cc.Q


def load(name):
    return json.loads((ROOT / name).read_text())


def eval_form(form, z):
    return sum(int(v) * z[col] for col, v in form) % Q


def check_setup(errors, app, words):
    f = load("setup.json")
    cc.check_header(f, "pgl-vectors/golden/poseidon2/setup/v2", 7, errors)
    for case in f["cases"]:
        where = f"setup.json ({case['i']}, {case['j']})"
        seed = bytes.fromhex(case["seed"])
        if case["setup_id"].encode() != cc.SETUP_ID:
            errors.append(f"{where}: setup id differs")
        if cc.key_element(seed, case["i"], case["j"]) != cc.ints(case["element"]):
            errors.append(f"{where}: key element differs from SHAKE128")
        if cc.ints(case["pp_params"]) != words:
            errors.append(f"{where}: pp_params are not DR-015's words at this shape")
        if case["pp_layout"] != cc.span_words(case["m"], []):
            errors.append(f"{where}: pp_layout is not the span layout's words of a field value a column")
        tag, pp = cc.pp_digest(seed, case["kappa"], case["m"], app, case["pp_params"], case["pp_layout"])
        if tag != cc.ints(case["pp_tag"]) or pp != cc.ints(case["pp"]):
            errors.append(f"{where}: public-parameter digest or its tag differs")
    return len(f["cases"])


def check_circuit(errors, run):
    f = load("circuit.json")
    cc.check_header(f, "pgl-vectors/golden/poseidon2/circuit/v1", 1, errors)
    c = f["cases"][0]
    app = c["app"]
    w, n_sbox = cc.state_width(app), c["sboxes"]
    if dict(run["app"], rows=app["rows"]) != app:
        errors.append("circuit.json: the circuit is not the golden run's application, its rows unpadded")
    if (c["width"], c["inputs_from"], c["outputs_from"], c["sboxes_from"]) != (w, 1, 1 + w, 1 + 2 * w):
        errors.append("circuit.json: the columns are not DR-014's layout")
    for i, form in enumerate(c["outputs"]):
        want = sorted([(1 + w + i, 1)] + [(col, -int(v) % Q) for col, v in form])
        got = sorted((cell["col"], int(cell["val"])) for cell in app["matrices"][1]
                     if cell["row"] == n_sbox + i)
        if got != want:
            errors.append(f"circuit.json: output row {i} is not its column minus its form")
    if len(c["outputs"]) != w or any(cell["row"] >= n_sbox for cell in app["matrices"][0]):
        errors.append("circuit.json: matrix 0 reaches an output row")
    perm = cc.p2.perm
    if perm(cc.ints(c["example_inputs"])) != cc.ints(c["example_outputs"]) or \
            c["example_inputs"] != run["steps"][0]["inputs"]:
        errors.append("circuit.json: the example is not the first input state and its permutation")
    for k, step in enumerate(run["steps"]):
        z = cc.ints(step["fresh_z"])
        x, y = cc.ints(step["inputs"]), cc.ints(step["outputs"])
        if z[1:1 + w] != x or z[1 + w:1 + 2 * w] != y:
            errors.append(f"circuit.json step {k}: the assignment does not hold the states")
        outs = [eval_form(form, z) for form in c["outputs"]]
        if outs != perm(x) or y != perm(x):
            errors.append(f"circuit.json step {k}: the outputs are not the permutation")
    return len(c["outputs"])


def main():
    errors = []
    run = json.loads(RUN.read_text())["cases"][0]
    words = cc.param_words(run["kappa"], run["m"], run["s"])
    circuit = load("circuit.json")["cases"][0]["app"]
    n_setup = check_setup(errors, circuit, words)
    n_out = check_circuit(errors, run)
    for e in errors:
        print(e, file=sys.stderr)
    if errors:
        return 1
    print(f"golden: {n_setup} key elements and the digest match SHAKE128 and DR-008's sponge; "
          f"{n_out} output forms give the permutation at the run's {len(run['steps'])} steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
