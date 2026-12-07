#!/usr/bin/env python3
"""Check vectors/circuit/ against DR-018's gadgets, with an implementation independent of Lean's.

Usage:  python3 vectors/circuit_check.py

Every case of every file holds one gadget's rows `a · b + s^7 = c` over four linear forms (DR-032,
SuperNeo's gate), the prover's
assignment `z` (column 0 holds 1, the inputs follow from column 1), its output forms and the values
Lean's executable functions give them. A form is its constant and one entry per column, as in a row
of one of the CCS's four matrices. A case with `rows_of` has the rows of the case it names. For each case this
script checks:

* every row on `z` mod q: all hold, or, for a case marked `holds: false`, exactly the rows listed
  as failing;
* every output form on `z` against its expected value;
* the expected values, recomputed from the inputs in `z` with common_check.py's arithmetic in E
  and R_q and poseidon2_params.py's duplex: the bit, the zero test, the selection `y + b·(x − y)`, the canonical bits,
  the challenge of C from five elements (DR-023), the product in E, the sponge hash, Horner's rule, the round chain, eq, the
  eq table and the product in R_q, and the conditional equality's verdict, `b = 0` or `x = y`;
* the canonical test at q's boundary, on the canonical case's rows with x in column 1, the 64 bits
  in columns 2 to 65, the product p in 66 and the hint in 67: the honest decomposition of every x
  below 59 and every x from q - 64 holds, and the bits of x + q, below 2^64 for every x below 59,
  fail some row whatever the hint.

It exits 1 on any mismatch.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "paper" / "checks"))
import common_check as cc  # noqa: E402
import poseidon2_params as p2  # noqa: E402

ROOT = HERE / "circuit"
Q, N = cc.Q, cc.N


def lin(f, z):
    c, terms = f
    return (int(c) + sum(int(a) * z[col] for col, a in terms)) % Q


def failing_rows(rows, z):
    return [i for i, (a, b, c, s) in enumerate(rows)
            if (lin(a, z) * lin(b, z) + pow(lin(s, z), 7, Q)) % Q != lin(c, z)]


def pairs(xs):
    return [(xs[2 * i], xs[2 * i + 1]) for i in range(len(xs) // 2)]


def flat(es):
    return [c for e in es for c in e]


def round_claims(msgs, rhos, c0):
    """Each round's polynomial from its message (c0, c2, c3, ...) and the claim c:
    c1 = c - 2 c0 - (c2 + c3 + ...), then evaluated at the round's challenge."""
    c = c0
    for m, rho in zip(msgs, rhos):
        rest = m[1:]
        s = cc.ZERO
        for x in rest:
            s = cc.e_add(s, x)
        c1 = cc.e_sub(cc.e_sub(c, cc.e_add(m[0], m[0])), s)
        c = cc.horner([m[0], c1] + rest, rho)
    return c


def eq_table(alpha):
    """x ↦ ∏_j (α_j if x_j, else 1 − α_j), x read low bit first."""
    out = []
    for x in range(2 ** len(alpha)):
        v = cc.ONE
        for j, a in enumerate(alpha):
            v = cc.e_mul(v, a if x >> j & 1 else cc.e_sub(cc.ONE, a))
        out.append(v)
    return out


def expected(name, z, start):
    """The values recomputed from the inputs, columns 1 to start - 1, or None for cases whose
    values are the verifier's."""
    x = z[1:start]
    if name == "bit":
        return [] if x[0] in (0, 1) else "not a bit"
    if name.startswith("is_zero"):
        return [1 if x[0] == 0 else 0]
    if name == "select":
        b, u, v = x
        return [(v + b * (u - v)) % Q]
    if name == "canonical":
        return [x[0] >> i & 1 for i in range(64)]
    if name == "draw":
        return [c % Q for c in cc.challenge_c(x)]
    if name.startswith("cond_eq"):
        return []
    if name == "e_mul":
        a, b = pairs(x)
        return list(cc.e_mul(a, b))
    if name == "sponge_hash":
        d = p2.Duplex((11, 12))
        d.absorb(x)
        return d.squeeze(2)
    if name == "horner":
        es = pairs(x)
        return list(cc.horner(es[1:], es[0]))
    if name == "round_chain":
        es = pairs(x)
        msgs, rhos, c0 = [es[0:4], es[4:8]], es[8:10], es[10]
        return list(round_claims(msgs, rhos, c0))
    if name == "eq":
        es = pairs(x)
        return list(cc.eq_e(es[:3], es[3:]))
    if name == "eq_table":
        return flat(eq_table(pairs(x)))
    if name == "ring_mul":
        return cc.mul(x[:N], x[N:2 * N])
    return None


def canonical_z(x, v, hint):
    """The canonical test's assignment for x whose bits spell v: p = (b0 + b1) b2, and the hint
    (b3 + b4 + b5 + p) / d for d = top - (2^58 - 1), the top 58 bits, when d is not 0."""
    b = [v >> i & 1 for i in range(64)]
    p = (b[0] + b[1]) * b[2]
    d = (v >> 6) - (2**58 - 1)
    if hint is None:
        hint = (b[3] + b[4] + b[5] + p) * pow(d, Q - 2, Q) % Q if d else 0
    return [1, x] + b + [p, hint]


def check_canonical_boundary(rows, errors):
    """q = 64 (2^58 - 1) + 5, so a 64-bit v is at least q exactly when its top 58 bits are ones
    and its low six bits spell at least 5. Those v are x + q for x below 59."""
    for x in list(range(59)) + list(range(Q - 64, Q)):
        if failing_rows(rows, canonical_z(x, x, None)):
            errors.append(f"field.json canonical: the honest decomposition of {x} fails")
    for x in range(59):
        for hint in (None, 0, 1, 12345):
            if not failing_rows(rows, canonical_z(x, x + Q, hint)):
                errors.append(f"field.json canonical: the bits of {x} + q pass with hint {hint}")


def check_case(case, rows, errors, where):
    name, start = case["name"], case["start"]
    z = [int(v) for v in case["z"]]
    for r in rows:
        for f in r:
            cols = [col for col, _ in f[1]]
            if len(set(cols)) != len(cols) or any(int(a) % Q == 0 for _, a in f[1]):
                errors.append(f"{where}: a form repeats a column or has a zero entry")
                return
    fails = failing_rows(rows, z)
    if fails != case["failing"]:
        errors.append(f"{where}: failing rows {fails[:5]}, recorded {case['failing'][:5]}")
    if case["holds"] != (not fails):
        errors.append(f"{where}: rows {'fail' if fails else 'hold'} against `holds`")
    outs = [lin(f, z) for f in case["out"]]
    expect = [int(v) for v in case["expect"]]
    if outs != expect:
        errors.append(f"{where}: the outputs differ from the expected values")
    mine = expected(name, z, start)
    if name.startswith("cond_eq") and case["holds"] != (z[1] == 0 or z[2] == z[3]):
        errors.append(f"{where}: the rows' verdict is not b = 0 or x = y")
    if isinstance(mine, str):
        errors.append(f"{where}: {mine}")
    elif mine is not None and mine != expect:
        errors.append(f"{where}: the recomputed values differ from the expected values")


def main():
    errors = []
    names = set()
    for path in sorted(ROOT.glob("*.json")):
        data = json.loads(path.read_text())
        if (data["schema"] != f"pgl-vectors/circuit/{path.stem}/v2" or int(data["q"]) != Q
                or data["N"] != N or data["nonresidue"] != cc.NR or data["count"] != len(data["cases"])):
            errors.append(f"{path.name}: the header is not v1's")
        by_name = {c["name"]: c for c in data["cases"]}
        for case in data["cases"]:
            names.add(case["name"])
            other = by_name.get(case.get("rows_of"), case)
            if "rows" not in other:
                errors.append(f"{path.name} {case['name']}: no rows")
                continue
            check_case(case, other["rows"], errors, f"{path.name} {case['name']}")
            if case["name"] == "canonical":
                check_canonical_boundary(other["rows"], errors)
    want = {"bit", "is_zero_0", "is_zero_1", "select", "canonical", "draw", "cond_eq_off",
            "cond_eq_on", "cond_eq_fail", "e_mul", "sponge_hash",
            "horner", "round_chain", "eq", "eq_table", "ring_mul"}
    if names != want:
        errors.append(f"cases {sorted(want - names)} missing, {sorted(names - want)} unexpected")
    for e in errors:
        print(e)
    print(f"circuit_check: {len(names)} cases, {'FAIL' if errors else 'ok'}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
