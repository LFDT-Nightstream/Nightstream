#!/usr/bin/env python3
"""Check vectors/lane_golden/poseidon2/ with implementations independent of Lean's.

Usage:  python3 vectors/lane_golden_check.py               check the files
        python3 vectors/lane_golden_check.py --mutate NAME check them under one planted mutation
        python3 vectors/lane_golden_check.py --self-test   each mutation in turn, each must fail

DR-030's step on the lane cube on DR-009's golden vector, from the records alone (DR-008, DR-009,
DR-011, DR-014, DR-027 and DR-030):

- run.json: the sizes the README derives (ℓ₁ = 8, so m = 256 elements and 2^14 lanes, 14 rounds of
  k = 8 elements of E, s + 2 = 4 readings, ℓ₂ = 2, t = 1, a proof of 4480 bytes, the bound
  3 T (b − 1) = 384); the layout puts each of the 255 field values in 41 lanes, in column order;
  the application is golden/poseidon2/circuit.json's with its rows padded to the lane cube; the
  seed, the parameter words and pp are setup.json's, pp is DR-011's digest of the seed, the
  unpadded circuit and the layout's words, the span layout's of a field value a column (DR-030's
  unit H7b2, DR-033's item 4), and the start is circuit.json's example; then lane_run_check's checks of a run,
  with lane_fs_check's verifier on the lane cube, and common_check's check of its chain with
  poseidon2_params' permutation as the step, the whole key derived from the seed.
- decide_reject.json: lane_run_check's checks, with the run's key: each case fails on exactly the
  clauses its change makes fail, and each clause fails alone in some case.

The flags plant lane_fs_check's mutations. It exits 1 on any mismatch.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_check as cc  # noqa: E402
import lane_fs_check as lf  # noqa: E402
import lane_run_check as lrc  # noqa: E402

ROOT = HERE / "lane_golden" / "poseidon2"
GOLDEN = HERE / "golden" / "poseidon2"
SIZES = {"ell1": 8, "ellz": 8, "k": 8, "s": 2, "deg": 7, "kappa": 17, "m": 256, "reads": 4,
         "ell2": 2, "t": 1, "bound": 384}
PROOF_LEN = 4480


def check_sizes(errors, run, where):
    """The README's sizes for the golden run on the lane cube."""
    for key, v in SIZES.items():
        if run.get(key) != v:
            errors.append(f"{where}: {key} is {run.get(key)}, the README says {v}")
    if lf.proof_len(lf.Sizes.of_case(run)) != PROOF_LEN:
        errors.append(f"{where}: the proof does not have the README's length")


def check_golden(errors, run, where):
    """The run is on golden/poseidon2/'s circuit, its rows padded to the 2^14 lanes, and setup: the
    seed, the parameter words, pp, DR-011's digest of the unpadded circuit, and the start."""
    def first(name):
        return json.loads((GOLDEN / name).read_text())["cases"][0]
    circuit, setup = first("circuit.json"), first("setup.json")
    if run["app"]["rows"] != 2 ** (lf.L0 + run["ell1"]) or \
            dict(run["app"], rows=circuit["app"]["rows"]) != circuit["app"]:
        errors.append(f"{where}: the application is not golden/poseidon2/circuit.json's padded")
    if (run["seed"], run["params"], run["pp"]) != (setup["seed"], setup["pp_params"], setup["pp"]):
        errors.append(f"{where}: the seed, the parameter words or pp are not golden/poseidon2/'s")
    pp = cc.pp_digest(bytes.fromhex(run["seed"]), run["kappa"], run["m"], circuit["app"],
                      run["params"], cc.span_words(run["m"], []))[1]
    if cc.ints(run["pp"]) != pp:
        errors.append(f"{where}: pp is not DR-011's digest of the seed, the circuit and the layout")
    if run["steps"][0]["inputs"] != circuit["example_inputs"]:
        errors.append(f"{where}: the start is not golden/poseidon2/circuit.json's example")


def check():
    errors = []
    run = lrc.load(ROOT, "run", errors)["cases"][0]
    where = f"run.json {run['label']}"
    check_sizes(errors, run, where)
    check_golden(errors, run, where)
    seed = bytes.fromhex(run["seed"])
    key = [[cc.key_element(seed, i, j) for j in range(run["m"])] for i in range(run["kappa"])]
    lrc.check_run(run, key, errors, where, False)
    cc.check_chain(errors, run, cc.p2.perm, where)
    n_rej = lrc.check_decide_rejects(errors, ROOT, {run["label"]: run}, {run["label"]: key})
    return errors, (f"lane_golden: {len(run['steps'])} steps on the lane cube on the golden "
                    f"circuit chain and pass the final check; {n_rej} final checks reject on the "
                    f"expected clauses")


if __name__ == "__main__":
    sys.exit(lf.run_cli(check, sys.argv[1:]))
