# -*- coding: utf-8 -*-
"""DR-009 and DR-010: F_q circuits as v1 relations, and the size of a Poseidon2 circuit.

1. The paper's naive embedding (line 314, one F_q value per R_q element) is complete but not
   sound in general: at v1's ring R_q = F_q[X]/(X^64 + 1) (DR-022), x^2 = 2 has no solution in
   F_q, 2 being a non-square since q = 5 mod 8, but y = X^16 - X^48 solves it in R_q, with
   coefficients in [-1, 1], so the norm bound does not exclude it. X^16 is a primitive 8th root of
   unity and y = zeta_8 + zeta_8^-1 = sqrt(2). R_q is F_{q^32} x F_{q^32}, and 32 is even, so every
   element of F_q is a square in R_q. Every element of F_q is already a seventh power in F_q,
   since gcd(7, q - 1) = 1.
2. v1's Poseidon2 permutation (paper/checks/poseidon2_params.py) as a CCS over F_q: one row per
   S-box, Y = (L + rc)^7 (DR-026), with the constant in column 0. The script builds the affine forms
   symbolically and checks them against the permutation on random inputs.
3. DR-010's encoding (Cyclo, Section 7): value b is theta(w_b), with theta(p) = p(3), one ring
   element whose coefficients are the 41 balanced-ternary digits of its centred representative,
   the other 23 zero. The script checks the encoding on 205 values, including 0, 1, -1 and both
   sides of q/2, and prints the sizes of a step under DR-009's naive
   encoding and under DR-010's with v1's step (DR-030's step on the lane cube), for Poseidon2 and
   for v1's CCS at its size.

Plain Python; nothing here is checked in Lean."""
import random
import sys
from functools import reduce
from math import ceil, log2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poseidon2_params as p2  # noqa: E402

Q, N = p2.Q, 64
DIGITS = next(k for k in range(1, 64) if (3 ** k - 1) // 2 >= Q // 2)
assert DIGITS == 41 and (3 ** 40 - 1) // 2 < Q // 2


def centred(c):
    return c - Q if c > Q // 2 else c


def ternary(z, k=DIGITS):
    """Balanced-ternary digits of an integer, least significant first."""
    out = []
    for _ in range(k):
        r = z % 3
        d = r - 3 if r == 2 else r
        out.append(d)
        z = (z - d) // 3
    assert z == 0
    return out


def mul(x, y):
    """The product modulo X^64 + 1: X^k = -X^(k-64) for k >= 64."""
    out = [0] * (2 * N - 1)
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                out[i + j] += a * b
    return [(out[k] - (out[k + N] if k + N < 2 * N - 1 else 0)) % Q for k in range(N)]


def mono(k, c=1):
    out = [0] * N
    out[k] = c % Q
    return out


def add(x, y):
    return [(a + b) % Q for a, b in zip(x, y)]


# 1. x^2 = 2 in R_q --------------------------------------------------------------------------

assert Q % 8 == 5 and pow(2, (Q - 1) // 2, Q) == Q - 1, "2 is a non-square in F_q"
assert ((Q**32 - 1) // (Q - 1)) % 2 == 0, "every element of F_q is a square in F_{q^32}"
assert (Q - 1) % 7 != 0, "every element of F_q is a seventh power in F_q"
assert mul(mono(16), mul(mono(16), mul(mono(16), mono(16)))) == mono(0, -1), "X^16 has order 8"
SQRT2 = add(mono(16), mono(48, -1))
assert mul(SQRT2, SQRT2) == mono(0, 2), "y^2 = 2 in R_q"
assert all(centred(c) in (-1, 0, 1) for c in SQRT2) and any(SQRT2[1:]), "y is short and not a constant"


# 2. The Poseidon2 circuit ----------------------------------------------------------------------
#
# Values: the 16 inputs, then the S-box outputs in round order. An affine form is a dict from
# value index to coefficient, with the constant at key None; the constant is u's coefficient.

def lin_add(a, b, s=1):
    out = dict(a)
    for k, v in b.items():
        out[k] = (out.get(k, 0) + s * v) % Q
    return {k: v for k, v in out.items() if v}


def lin_scale(a, s):
    return {k: v * s % Q for k, v in a.items() if v * s % Q}


def ext(xs):
    return [reduce(lambda acc, mv: lin_add(acc, lin_scale(mv[1], mv[0])), zip(row, xs), {})
            for row in p2.external_matrix(p2.WIDTH)]


def circuit():
    """The rows (Y index, affine S-box input) and the output's affine forms."""
    t = p2.WIDTH
    x = ext([{i: 1} for i in range(t)])
    rows, nxt = [], t
    for r, consts in enumerate(p2.RC):
        full = r < p2.R_F // 2 or r >= p2.R_F // 2 + p2.R_P
        lanes = range(t) if full else range(1)
        for i in lanes:
            rows.append((nxt, lin_add(x[i], {None: consts[i]})))
            x[i] = {nxt: 1}
            nxt += 1
        if full:
            x = ext(x)
        else:
            total = reduce(lin_add, x, {})
            x = [lin_add(total, lin_scale(v, d)) for d, v in zip(p2.DIAG, x)]
    return rows, x, nxt


ROWS, OUT, VALUES = circuit()
assert len(ROWS) == p2.R_F * p2.WIDTH + p2.R_P == 150 and VALUES == 16 + 150


def evaluate(form, vals):
    return sum(c * (1 if k is None else vals[k]) for k, c in form.items()) % Q


rng = random.Random(9)
for _ in range(3):
    inp = [rng.randrange(Q) for _ in range(p2.WIDTH)]
    vals = inp + [0] * len(ROWS)
    for y, form in ROWS:
        vals[y] = pow(evaluate(form, vals), p2.ALPHA, Q)
    assert [evaluate(f, vals) for f in OUT] == \
        p2.permute(inp, Q, p2.ALPHA, p2.R_F, p2.R_P, p2.RC, p2.DIAG)
    for y, form in ROWS:
        digits = ternary(centred(vals[y]))
        assert sum(3 ** j * d for j, d in enumerate(digits)) % Q == vals[y]

RING_BYTES, E_BYTES, KAPPA = N * 8, 16, p2.KAPPA
L0 = (N - 1).bit_length()                        # the coefficient rounds: 64 = 2^6
NC_ROUND_BYTES = 4 * E_BYTES                     # Pi_NC at b = 2: coefficients 0, 2, 3, 4


def theta(p):
    """Cyclo's theta_3: R_q -> F_q, p(X) -> p(3), linear over F_q."""
    return sum(c * pow(3, t, Q) for t, c in enumerate(p)) % Q


def encode(v):
    """DR-010: the ring element of an F_q value, the balanced-ternary digits of its centred
    representative, zero past the 41st."""
    return ternary(centred(v)) + [0] * (N - DIGITS)


for v in [0, 1, Q - 1, Q // 2, Q // 2 + 1] + [rng.randrange(Q) for _ in range(200)]:
    w = encode(v)
    assert len(w) == N and all(abs(d) <= 1 for d in w) and not any(w[DIGITS:])
    assert theta([d % Q for d in w]) == v
assert pow(theta(SQRT2), 2, Q) != 2, "theta sends the ring's square root of 2 to an F_q value"


def ceil_log2(x):
    return max(0, ceil(log2(x)))


def naive_step(values, rows, degree):
    """DR-009's encoding: 41 constant digits per value, the rows folded directly."""
    ell1 = ceil_log2(values * DIGITS)
    t, d = ceil_log2(rows + 2), max(degree, ell1 + 1)
    return {"m": 2 ** ell1, "t": t, "d": d,
            "proof": (L0 + ell1) * NC_ROUND_BYTES + (2 + t + d - 1) * RING_BYTES}


def step(values, rows, degree, s):
    """v1's step on the lane cube (DR-030) on DR-010's encoding: one ring element per value, the
    CCS's rows on the 2^(L0 + ell1) lanes of m = 2^ell1 ring elements, ell1 the smallest that holds
    both, one sum-check of L0 + ell1 rounds of max(4, degree + 1) elements of E, the s + 2
    readings of each instance over E, one stacked claim of nu = 2 ring elements for each instance,
    then the fold of the nu rows at degree 1, which sends t = 1 ring element."""
    ell1 = max(ceil_log2(values), ceil_log2(rows) - L0)
    nu = 2
    t = ceil_log2(nu)
    rounds = (L0 + ell1) * max(4, degree + 1) * E_BYTES
    values_bytes = 2 * (s + 2) * E_BYTES
    return {"m": 2 ** ell1, "t": t, "rounds": rounds,
            "proof": rounds + values_bytes + (2 * nu + t) * RING_BYTES}


P2_VALUES = 1 + VALUES                           # column 0 is the constant 1
P2_NAIVE = naive_step(VALUES, len(ROWS), p2.ALPHA)
P2_STEP = step(P2_VALUES, len(ROWS), p2.ALPHA, 2)
P2_CELLS = len(ROWS) + sum(len(form) for _, form in ROWS)
# The step before DR-010: Pi_NC on m = 2^24, then a fold of all 2^24 rows (t = 25, d = 25).
V1_BEFORE = (L0 + 24) * NC_ROUND_BYTES + (2 + 25 + 25 - 1) * RING_BYTES
V1_STEP = step(2 ** p2.HI, 2 ** (L0 + p2.HI), p2.DEG, p2.S)
assert P2_NAIVE["m"] == 8192 and P2_NAIVE["proof"] == 12992
# The Poseidon2 step is the golden run's shape, whose proof Lean's vectors/lane_golden/ records.
assert P2_STEP["m"] == 256 and P2_STEP["proof"] == 4480
assert V1_STEP["proof"] == p2.PROOF * 8 == 5952 and V1_BEFORE == 28032


if __name__ == "__main__":
    print("x^2 = 2: no solution in F_q; y = X^16 - X^48 in R_q has y^2 = 2 and norm 1")
    print(f"Poseidon2 (t = {p2.WIDTH}, R_F = {p2.R_F}, R_P = {p2.R_P}): {len(ROWS)} rows Y = (L + rc)^7"
          f" over F_q, {P2_VALUES} values with the constant, {P2_CELLS} matrix cells")
    n = P2_NAIVE
    print(f"  DR-009 naive: m = {n['m']}, t = {n['t']}, d = {n['d']}, proof {n['proof']} bytes,"
          f" key {KAPPA * n['m']} ring elements")
    c = P2_STEP
    print(f"  DR-010 with DR-030's step: m = {c['m']}, t = {c['t']}, proof {c['proof']} bytes"
          f" ({c['rounds']} of rounds), key {KAPPA * c['m']} ring elements"
          f" ({KAPPA * c['m'] * RING_BYTES / 2**20:.2f} MiB)")
    r = V1_STEP
    print(f"v1's CCS with 2^{p2.HI} values on 2^{L0 + p2.HI} lanes, m = 2^{p2.HI}: proof {r['proof']} bytes"
          f" ({r['rounds']} of rounds, t = {r['t']}); the step before DR-010, on m = 2^24, {V1_BEFORE} bytes")
