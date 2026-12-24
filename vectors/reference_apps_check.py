#!/usr/bin/env python3
"""Replay the built-in applications' fixtures: the counter, the inverse application and the
Poseidon2 chain.

Each application's CCS is rebuilt here from the rows `StepBuilder` writes
(`crates/protogalattice/src/circuit/ccs/builder.rs`) and compared word for word with Lean's
`ccsWords`. Each step's assignment is refilled from its inputs, with the chain's S-boxes from
`poseidon2_params`, and checked against that CCS. Each rejected assignment is refilled or mutated
the same way and must miss a row, with Lean's row values.
"""

import hashlib
import json
from pathlib import Path

from common_check import Q, ccs_rows, ccs_words
import package_common_check as pc
import poseidon2_params as p2

ROOT = Path(__file__).resolve().parent
REL = "reference_apps/apps.json"
THEOREMS = ["ProtogaLattice.Tests.ExecReferenceApps." + name
            for name in ("blockCCS", "referenceAppsTransition")]
W = 4
TERMS = [{"coeff": "1", "mats": [0, 1]}, {"coeff": str(Q - 1), "mats": [2]},
         {"coeff": "1", "mats": [3] * 7}]
STEPS = 3
STARTS = {"counter": [0, 1, Q - 1, 1 << 63], "inverse": [3, 5, 7, 11], "chain": [1, 2, 3, 4]}
SHAPES = {"counter": (16, 4, 9, 0), "inverse": (16, 7, 13, 4), "chain": (256, 154, 159, 150)}
COLUMNS = {"counter": list(range(9)), "inverse": list(range(13)),
           "chain": [0, 1, 4, 5, 6, 7, 8, 9, 158]}
REFUSED = {"counter": [], "inverse": [[0, 0], [0, 1], [2, 3]], "chain": []}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def field(value):
    n = int(value)
    require(0 <= n < Q and str(n) == value, f"noncanonical field element {value!r}")
    return n


def fields(values):
    return list(map(field, values))


def plus(x, y, k=1):
    """The form x + k·y, forms being {column: coefficient} with the constant on column 0."""
    out = dict(x)
    for col, v in y.items():
        out[col] = (out.get(col, 0) + k * v) % Q
    return out


class Rows:
    """Rows a·b + s^7 = c in `StepBuilder`'s layout: column 0 the constant, then the input state,
    the output state, the private inputs and one column per gate; each form's cells by increasing
    column, zeros left out."""

    def __init__(self, private):
        self.mats, self.rows, self.cols = [[], [], [], []], 0, 1 + 2 * W + private

    def row(self, a=None, b=None, c=None, s=None):
        for cells, form in zip(self.mats, (a, b, c, s)):
            cells += [{"row": self.rows, "col": col, "val": str(v)}
                      for col, v in sorted((form or {}).items()) if v]
        self.rows += 1

    def gate(self, a=None, b=None, s=None):
        v = {self.cols: 1}
        self.cols += 1
        self.row(a, b, v, s)
        return v

    def app(self, outputs):
        for i, out in enumerate(outputs):
            self.row(c=plus({1 + W + i: 1}, out, -1))
        size = max(2, 1 << (max(self.rows, self.cols) - 1).bit_length())
        return {"rows": size, "cols": size, "matrices": self.mats, "terms": TERMS, "w": W}


def counter_rows():
    b = Rows(0)
    return b, b.app([{1 + i: 1, 0: 1} for i in range(W)])


def inverse_rows():
    b = Rows(2)
    one = b.gate(a={9: 1}, b={10: 1})
    b.row(c=plus(one, {0: 1}, -1))
    za = b.gate(a={2: 1}, b={9: 1})
    return b, b.app([{1: 1, 9: 1}, za, {3: 1, 4: 1}, {4: 1, 0: 1}])


def chain_rows():
    """Poseidon2 v1 on forms, as `poseidon2_params.permute` runs it on values: every S-box a gate
    on its input with the round constant on column 0."""
    b = Rows(0)
    me = p2.external_matrix(p2.WIDTH)

    def total(forms, coeffs):
        out = {}
        for m, form in zip(coeffs, forms):
            out = plus(out, form, m)
        return out

    def ext(forms):
        return [total(forms, row) for row in me]

    st = ext([{1 + i: 1} for i in range(W)] + [{}] * (p2.WIDTH - W))
    for r, consts in enumerate(p2.RC):
        if r < p2.R_F // 2 or r >= p2.R_F // 2 + p2.R_P:
            st = ext([b.gate(s=plus(v, {0: c})) for v, c in zip(st, consts)])
        else:
            st[0] = b.gate(s=plus(st[0], {0: consts[0]}))
            everything = total(st, [1] * p2.WIDTH)
            st = [plus(everything, v, d) for d, v in zip(p2.DIAG, st)]
    return b, b.app(st[:W])


def counter_fill(z, secret):
    require(not secret, "counter: private inputs")
    out = [(v + 1) % Q for v in z]
    return out, list(out)


def inverse_fill(z, secret):
    require(len(secret) == 2, "inverse: private inputs")
    a, b = secret
    out = [(z[0] + a) % Q, z[1] * a % Q, (z[2] + z[3]) % Q, (z[3] + 1) % Q]
    return out, out + [a, b, a * b % Q, z[1] * a % Q]


def chain_fill(z, secret):
    require(not secret, "chain: private inputs")
    state = z + [0] * (p2.WIDTH - W)
    inputs, st = pc.run_perm(state)
    require(st == p2.perm(state), "chain: the traced permutation is not Poseidon2 v1")
    return st[:W], st[:W] + [pow(x, p2.ALPHA, Q) for x in inputs]


BUILD = {"counter": (counter_rows, counter_fill), "inverse": (inverse_rows, inverse_fill),
         "chain": (chain_rows, chain_fill)}


def check_app(case):
    name = case["name"]
    rows, fill = BUILD[name]
    built, app = rows()
    size = app["rows"]
    require((size, built.rows, built.cols, built.cols - 1 - 2 * W) == SHAPES[name]
            and (case["size"], case["rows"], case["columns"], case["own_columns"]) == SHAPES[name],
            f"{name}: shape")
    require(case["ccs_words"] == list(map(str, ccs_words(app))), f"{name}: CCS words")

    def assignment(z, secret):
        out, own = fill(z, secret)
        return out, [1] + z + own + [0] * (size - built.cols)

    require(len(case["steps"]) == STEPS, f"{name}: step count")
    state, filled = STARTS[name], []
    for i, step in enumerate(case["steps"]):
        z, secret = fields(step["inputs"]), fields(step["private_inputs"])
        require(z == state, f"{name}: step {i} does not start from the state before it")
        if name == "inverse":
            require(secret[0] * secret[1] % Q == 1, f"{name}: step {i}'s private inputs")
        state, values = assignment(z, secret)
        require(fields(step["outputs"]) == state and fields(step["assignment"]) == values
                and not any(ccs_rows(app, values)), f"{name}: step {i}")
        filled.append(values)

    def refused(reject, values, where):
        residuals = ccs_rows(app, values)
        require(fields(reject["assignment"]) == values and reject["sat"] is False
                and any(residuals) and fields(reject["rows"]) == residuals, f"{name}: {where}")

    rejects = case["rejects"]
    mutations = [r for r in rejects if "column" in r]
    require(rejects[:len(mutations)] == mutations
            and [r["column"] for r in mutations] == COLUMNS[name], f"{name}: mutated columns")
    for reject in mutations:
        changed = filled[0].copy()
        changed[reject["column"]] = (changed[reject["column"]] + 1) % Q
        refused(reject, changed, f"column {reject['column']}")
    others = rejects[len(mutations):]
    require([fields(r["private_inputs"]) for r in others] == REFUSED[name],
            f"{name}: refused private inputs")
    for reject in others:
        z, secret = fields(reject["inputs"]), fields(reject["private_inputs"])
        require(z == STARTS[name] and secret[0] * secret[1] % Q != 1,
                f"{name}: refused private inputs {secret}")
        refused(reject, assignment(z, secret)[1], f"private inputs {secret}")
    return len(rejects)


def check(data):
    require(data["schema"] == "pgl-vectors/reference_apps/v1" and data["theorems"] == THEOREMS,
            "reference applications' schema or theorem list")
    require((data["q"], data["state_width"]) == (str(Q), W), "reference applications' field")
    require([c["name"] for c in data["apps"]] == list(BUILD), "reference applications' coverage")
    return sum(check_app(case) for case in data["apps"])


def main():
    raw = (ROOT / REL).read_bytes()
    rejects = check(json.loads(raw))
    pins = [line for line in (ROOT / "MANIFEST.sha256").read_text().splitlines()
            if line.endswith("  " + REL)]
    require(pins == [f"{hashlib.sha256(raw).hexdigest()}  {REL}"], f"{REL}: manifest mismatch")
    print(f"{REL}: {len(BUILD)} applications, {STEPS * len(BUILD)} steps and {rejects} "
          "rejected assignments match")


if __name__ == "__main__":
    main()
