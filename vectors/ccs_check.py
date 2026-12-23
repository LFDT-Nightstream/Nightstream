#!/usr/bin/env python3
"""Replay the sparse CCS fixtures with the independent DR-010/011/014 arithmetic."""

import hashlib
import json
from pathlib import Path

from common_check import (N, NR, Q, balanced_digits, ccs_rows, ccs_words, is_public,
                          public_term, state_width, theta)

ROOT = Path(__file__).resolve().parent
REL = "ccs/ccs.json"
THEOREMS = ["ProtogaLattice.Tests.ExecCCS." + name
            for name in ("satCIff", "encodeDecode", "publicStateIsSpec")]
SHAPES = {"bits": (2, 2, 0, 2), "cubic": (4, 4, 1, 3),
          "nightstream": (8, 8, 2, 7), "mixed": (4, 8, 1, 3)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def field(value):
    n = int(value)
    require(0 <= n < Q and str(n) == value, f"noncanonical field element {value!r}")
    return n


def check_case(case):
    name, app = case["name"], case["app"]
    rows, cols, w, degree = SHAPES[name]
    matrices, terms = app["matrices"], app["terms"]
    require((app["rows"], app["cols"], state_width(app), case["degree"]) == SHAPES[name],
            f"{name}: shape")
    require(max(len(t["mats"]) for t in terms) == degree, f"{name}: degree")
    for term in terms:
        field(term["coeff"])
        require(term["mats"] and all(0 <= i < len(matrices) for i in term["mats"]),
                f"{name}: invalid term")
    for cells in matrices:
        for c in cells:
            field(c["val"])
            require(0 <= c["row"] < rows and 0 <= c["col"] < cols, f"{name}: invalid cell")
    if name == "cubic":
        positions = [(c["row"], c["col"]) for c in matrices[0]]
        require(positions != sorted(positions) and len(set(positions)) < len(positions),
                "cubic: missing unsorted duplicate cells")
    require(case["ccs_words"] == list(map(str, ccs_words(app))), f"{name}: setup words")
    private = [[c for c in cells if not is_public(app, c["col"])] for cells in matrices]
    require(case["priv_ccs"] == dict(app, matrices=private), f"{name}: private CCS")

    z = list(map(field, case["z"]))
    require(len(z) == cols and z[0] == 1 and case["sat"] is True and not any(ccs_rows(app, z)),
            f"{name}: satisfying assignment")
    encoded = [list(map(field, ring)) for ring in case["encoded"]]
    require(encoded == [[0] * N] + [balanced_digits(v, N) for v in z[1:]], f"{name}: digits")
    require(case["round_trip"] is True and [1] + list(map(theta, encoded[1:])) == z,
            f"{name}: decode")
    point = [tuple(map(field, pair)) for pair in case["u"]]
    require(1 << len(point) == rows and all(len(p) == 2 and p[1] for p in point),
            f"{name}: extension point")
    state = z[1:1 + 2 * w]
    ctx = {"app": app, "statement": {"state": state}}
    public = [public_term(ctx, point, i) for i in range(len(matrices))]
    require(case["pub_val"] == [[str(a), str(b)] for a, b in public], f"{name}: public values")
    if w:
        require(all(state) and all(b for _, b in public), f"{name}: missing public contribution")

    require(len(case["rejects"]) == cols, f"{name}: expected one mutation per column")
    for col, reject in enumerate(case["rejects"]):
        changed = z.copy()
        changed[col] = (z[col] + 1) % Q
        residuals = ccs_rows(app, changed)
        require(reject["column"] == col and reject["z"] == list(map(str, changed))
                and reject["sat"] is False and any(residuals)
                and reject["rows"] == list(map(str, residuals)), f"{name}: mutation {col}")


def check(data):
    require(data["schema"] == "pgl-vectors/ccs/v1" and data["theorems"] == THEOREMS,
            "CCS schema or theorem list")
    require((data["q"], data["N"], data["nonresidue"]) == (str(Q), N, NR), "CCS field")
    require([c["name"] for c in data["cases"]] == list(SHAPES), "CCS case coverage")
    for case in data["cases"]:
        check_case(case)


def main():
    raw = (ROOT / REL).read_bytes()
    check(json.loads(raw))
    pins = [line for line in (ROOT / "MANIFEST.sha256").read_text().splitlines()
            if line.endswith("  " + REL)]
    require(pins == [f"{hashlib.sha256(raw).hexdigest()}  {REL}"], f"{REL}: manifest mismatch")
    print(f"{REL}: {len(SHAPES)} cases and all single-column mutations match")


if __name__ == "__main__":
    main()
