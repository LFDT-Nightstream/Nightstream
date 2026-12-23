#!/usr/bin/env python3
"""Reconstruct the compression claims and dense weights over Fq[u]/(u² − 2)."""
import hashlib
import json
from functools import reduce

import common_check as cc
import lane_fs_check as lane
from common_check import N, ONE, Q, ZERO, bits, e_add, e_mul, e_scale, e_sub, eq_e, horner
from manifest import MANIFEST, ROOT, parse

PATH = "compress_claims/claims.json"
EXEC = "ProtogaLattice.Exec."
CHECKS = EXEC + "IVC.Lane.Key28Checks."
LANE = EXEC + "Compress.Lane."
ALG = "ProtogaLattice.Compression.Algebra."
VER = "ProtogaLattice.Compression.Verifier."
THEOREMS = [
    CHECKS + "claimCheck_iff", CHECKS + "freshCheckFor_iff", CHECKS + "colWeightZero_eq",
    LANE + "claimCheck_honestBase", LANE + "freshCheck_honestBase", LANE + "toLaneAcc_G_zero",
    EXEC + "toRq_laneValCBase", EXEC + "mulCoordC_eq", ALG + "rowPoint_spec",
    ALG + "lanes_eq_split", ALG + "weightAt_spec", ALG + "key_sum", ALG + "claim_difference",
    VER + "sum_sub_claimed", CHECKS + "evalKTerm_eq", VER + "equations_split",
    VER + "mle_weightTable", VER + "matrixPass_spec",
]
PROFILES = [(17, 3, 41), (16, 7, 23)]
ASSIGNMENT = [1, 2, 3, 5, 7, 11, 13, 0]


def check(ok, label):
    if not ok:
        raise ValueError(f"compress_claims: {label}")


def match(actual, expected, path="root"):
    if isinstance(expected, dict):
        check(type(actual) is dict and actual.keys() == expected.keys(), f"{path} fields")
        for name, value in expected.items():
            match(actual[name], value, f"{path}.{name}")
    elif isinstance(expected, (list, tuple)):
        check(type(actual) is list and len(actual) == len(expected), f"{path} length")
        for i, value in enumerate(expected):
            match(actual[i], value, f"{path}[{i}]")
    else:
        check(type(actual) is type(expected) and actual == expected, f"{path} expected {expected}")


def words(x):
    return str(x) if isinstance(x, int) else [words(y) for y in x]


def seed(i):
    return (i + 2, 3*i + 1)


def point(i, n=8):
    return [seed(j) for j in range(i, i+n)]


def total(xs):
    return reduce(e_add, xs, ZERO)


def dot(x, y):
    return total(e_mul(a, b) for a, b in zip(x, y, strict=True))


def powers(x, n):
    out = [ONE]
    for _ in range(1, n):
        out.append(e_mul(out[-1], x))
    return out


def equality(r):
    return [eq_e(bits(i, len(r)), r) for i in range(1 << len(r))]


def row_case(n, omega):
    p, scale = [], ONE
    for k in range(n):
        t = powers(omega, (1 << k) + 1)[-1]
        a, b = denom = e_add(ONE, t)
        norm = (a*a - 2*b*b) % Q
        inv = e_scale(pow(norm, Q-2, Q), (a, -b))
        p.append(e_mul(t, inv))
        scale = e_mul(scale, denom)
    scaled = [e_mul(scale, v) for v in equality(p)]
    check(scaled == (powers(omega, 1 << n) if scale != ZERO else [ZERO] * (1 << n)), "row powers")
    return dict(row_vars=n, omega=words(omega), point=words(p), scale=words(scale),
                accept=scale != ZERO, scaled=words(scaled))


def application():
    def cell(y, c, v):
        return dict(row=y, col=c, val=str(v % Q))
    cols = [[(0, 2), (1, 1), (3, 1)], [(0, 1), (2, 1), (4, 1)],
            [(0, 89), (5, 1)], [(0, -12), (6, 1)]]
    mats = [[cell(y, c, v) for y in range(4) for c, v in row] for row in cols]
    mats[0].extend(cell(7 + 9*i, 0, i+1) for i in range(18))
    mats[0].extend([cell(193, 4, -1), cell(193, 5, 17)])
    terms = [dict(coeff="1", mats=[0, 1]), dict(coeff=str(Q-1), mats=[2]), dict(coeff="1", mats=[3]*7)]
    return dict(rows=256, cols=8, matrices=mats, terms=terms, w=1)


def columns(app, r):
    eq = equality(r)
    return [[total(e_scale(int(c["val"]), eq[c["row"]]) for c in matrix if c["col"] == col)
             for col in range(8)] for matrix in app["matrices"]]


def encode(lanes, radix):
    result = [cc.zero() for _ in range(4)]
    for value, span in zip(ASSIGNMENT[1:], lanes[1:], strict=True):
        for k, h in span:
            value, d = divmod(value + radix//2, radix)
            result[k][h] = (d - radix//2) % Q
        check(value == 0, "digit width")
    return result


def evaluations(app, lanes, r, w, radix):
    x = lane.lane_claims(app, lanes, r, cc.zero(), w, radix)
    key = lane.mul_coord(lane.e_hat(r[:6]), *x[:2])
    coords = [*key, *x[2:]]
    return x, [list(zip(*coords[i:i+2], strict=True)) for i in range(0, 10, 2)]


def equation(acc, multipliers, x):
    a, b = lane.stack_claim(multipliers, x)
    return cc.add(cc.sub(a, acc["Y"][0]), lane.rmul(acc["beta"][0], cc.sub(b, acc["Y"][1])))


def results(outcomes):
    for label, accept in outcomes.items():
        check(accept == (label == "honest"), label)
    return [dict(mutation=k, accept=v) for k, v in outcomes.items()]


def running_case(app, lanes, radix, key, w):
    def ring(i):
        return [i + 7*h for h in range(N)]
    acc = dict(cm=lane.mat_vec(key, w), r=point(4), lam=point(15, 3), mu0=seed(20),
               K=[point(31 + N*m, N) for m in range(4)], Y=[ring(11), ring(12)],
               beta=[ring(23)], u=ring(29))
    r = acc["r"]
    const = [m[0] for m in columns(app, r)]
    carried = lane.lane_claims(app, lanes, r, acc["u"], w, radix)
    x, named = evaluations(app, lanes, r, w, radix)
    mult = lane.acc_multipliers(acc, 4)
    acc["e"] = equation(acc, mult, carried)
    lam = equality(acc["lam"])
    scale = e_add(lam[0], e_mul(lam[5], acc["mu0"]))
    mult[0] = [scale] + [ZERO]*(N-1)

    def passes(label):
        v = [row.copy() for row in named]
        u, target = acc["u"].copy(), acc["e"].copy()
        if label == "eval_k":
            v[0][0] = e_add(v[0][0], ONE)
        elif label == "eval_a":
            v[2][47] = e_add(v[2][47], ONE)
        elif label == "x0":
            v[0] = list(zip(*x[:2]))
        elif label == "e":
            target[0] = (target[0] + 1) % Q
        elif label == "u":
            u[0] += 1
        for m, weight in enumerate(const):
            v[m+1] = [e_add(y, e_scale(c, weight)) for y, c in zip(v[m+1], u, strict=True)]
        coords = [list(axis) for row in v for axis in zip(*row)]
        return equation(acc, mult, coords) == target

    checks = results({k: passes(k) for k in ("honest", "eval_k", "eval_a", "x0", "e", "u")})
    return dict(kappa=len(key), acc={k: words(v) for k, v in acc.items()}, scale=words(scale),
                constant=words(const), witness=words(w), carried=words(carried), at_zero=words(x),
                named=words(named), checks=checks)


def fresh_case(app, lanes, radix, rank, w):
    r, alpha, gamma = point(51), point(63), seed(83)
    cols = columns(app, r)
    state = ASSIGNMENT[1:3]
    x, named = evaluations(app, lanes, r, w, radix)
    carried = lane.lane_claims(app, lanes, r, cc.const(1), w, radix)

    def value(v, st):
        a, b, c, s = [total([v[m+1], row[0], e_scale(st[0], row[1]), e_scale(st[1], row[2])])
                      for m, row in enumerate(cols)]
        combined = e_add(e_sub(e_mul(a, b), c), powers(s, 8)[7])
        return e_mul(eq_e(alpha, r), e_add(cc.nc(v[0], (radix+1)//2), e_mul(gamma, combined)))

    v = [row[0] for row in named]
    y = value(v, state)
    outcomes = {"honest": y == value(v, state), "value": e_add(y, ONE) == value(v, state)}
    for name, i in (("eval_k", 0), ("eval_a", 3)):
        changed = v.copy()
        changed[i] = e_add(v[i], ONE)
        outcomes[name] = y == value(changed, state)
    outcomes["state"] = y == value(v, [state[0]+1, state[1]])
    return dict(kappa=rank, state=words(state), alpha=words(alpha), gamma=words(gamma), rho=words(r),
                constant=words([m[0] for m in cols]), witness=words(w), carried=words(carried),
                at_zero=words(x), named=words(named), value=words(y), checks=results(outcomes))


def conjugate(poly):
    return [poly[0]] + [e_sub(ZERO, x) for x in poly[:0:-1]]


def lane_form(poly, delta):
    """Evaluate each reduced monomial shift by Horner's rule."""
    return [horner([e_sub(ZERO, x) for x in poly[N-h:]] + poly[:N-h], delta) for h in range(N)]


def key_case(app, rank, radix, lanes, key, witnesses):
    mu, omega, delta = seed(127), seed(131), seed(137)
    taus, psi = [1009, 1013, 1019, 1021], point(139, 4)
    xi, lam, beta = point(149, 3), point(157, 3), point(167)
    rho, zeta = point(181, 11), point(199, 9)
    points = [point(i) for i in (4, 51, 97)]
    op = powers(omega, rank+5)
    mp = powers(mu, 3)
    form = lane_form(equality(rho[:6]), delta)
    folded = [total(e_scale(row[j][h], op[i]) for i, row in enumerate(key))
              for j in range(4) for h in range(N)]

    def uses_case(uses):
        weights = [total(e_mul(c, equality(p)[j]) for c, p, n in uses if j < n) for j in range(4)]
        table = [e_mul(b, f) for b in weights for f in form]
        weight = dot(table, equality(zeta)[:256])
        terms = []
        for (c, p, n), r in zip(uses, points, strict=True):
            low = dot(form, conjugate(equality(r[:6])))
            high = dot(equality(p)[:n], equality(r[6:])[:n])
            terms.append(e_mul(e_mul(c, op[rank]), e_mul(low, high)))
        return dict(uses=[dict(coefficient=words(c), point=words(p), blocks=n) for c, p, n in uses],
                    block_weights=words(weights), key_weight=words(weight), eval_k_terms=words(terms)), table, terms

    distinct, _, _ = uses_case([(seed(211+i), point(223+2*i, 2), 4-i) for i in range(3)])
    selectors = equality(rho[8:])
    batch, table, terms = uses_case([(e_mul(mp[i], selectors[i]), rho[6:8], 4) for i in range(3)])
    key_part = dot(table, folded)
    eq = equality(rho)
    g = [ZERO]*len(eq)
    matrix_pass = ZERO
    targets = []
    for i, (r, w) in enumerate(zip(points, witnesses, strict=True)):
        _, named = evaluations(app, lanes, r, w, radix)
        rows = [[(x, 0) for x in row] for row in lane.mat_vec(key, w)] + named
        targets.append(horner([horner(row, delta) for row in rows], omega))
        cols = columns(app, r)
        digits = [[ZERO]*N for _ in range(4)]
        for col in range(3, 7):
            weight = dot(op[rank+1:], [m[col] for m in cols])
            for d, (j, h) in enumerate(lanes[col]):
                digits[j][h] = e_scale(pow(radix, d, Q), weight)
        k = lane_form(conjugate(equality(r[:6])), delta)
        for j, high in enumerate(equality(r[6:])):
            a = lane_form(conjugate(digits[j]), delta)
            f = lane_form(folded[N*j:N*(j+1)], delta)
            for h in range(N):
                idx = 256*i + N*j + h
                matrix_pass = e_add(matrix_pass, e_mul(eq[idx], e_mul(mp[i], a[h])))
                g[idx] = e_mul(mp[i], total([f[h], a[h], e_mul(op[rank], e_mul(high, k[h]))]))
    bound = 128 * (radix//2)
    for i, x in enumerate(range(-bound, bound+1)):
        inv = total(e_scale(pow(t-x, -1, Q), s) for t, s in zip(taus, psi, strict=True))
        g[1024+i] = e_sub(ZERO, e_mul(lam[0], inv))
    claimed = e_add(horner(targets, mu), e_mul(total(psi), xi[0]))
    closed = e_add(total(terms), dot(eq[1024:], g[1024:]))
    check(dot(eq, g) == total([key_part, matrix_pass, closed]), "G decomposition")
    return dict(kappa=rank, row_vars=(rank-1).bit_length(), key=words(sum(key, [])), bound=bound,
                omega=words(omega), delta=words(delta), mu=words(mu), taus=words(taus),
                psi=words(psi), xi=words(xi), **{"lambda": words(lam)}, beta=words(beta),
                rho=words(rho), zeta=words(zeta), points=words(points), lane_form=words(form),
                distinct=distinct, batch=batch, folded=words(folded), key_part=words(key_part),
                matrix_pass=words(matrix_pass), closed_part=words(closed), claimed_sum=words(claimed),
                g=words(g), g_at_rho=words(dot(eq, g)))


def expected():
    app = application()
    for y in range(app["rows"]):
        a, b, c, s = [sum(int(t["val"])*ASSIGNMENT[t["col"]] for t in mat if t["row"] == y)
                      for mat in app["matrices"]]
        check((a*b - c + s**7) % Q == 0, f"fresh row {y}")
    omegas = [ZERO, ONE, seed(3), seed(19), (Q-1, 0), (pow(2, (Q-1)//4, Q), 0), (0, 17298733141679259386)]
    rows = [row_case(n, omega) for n in (4, 5) for omega in omegas]
    check(sum(row["accept"] for row in rows) == 8, "singular coverage")
    running, fresh, weights = [], [], []
    for rank, radix, width in PROFILES:
        lanes = [[]] + [[divmod(j*width + d, N) for d in range(width)] for j in range(6)] + [[]]
        key = [[[5 + 17*i + 31*j + h*h + i*h for h in range(N)] for j in range(4)] for i in range(rank)]
        w = [[((h + 3*j) % 5 - 2) % Q for h in range(N)] for j in range(4)]
        w1 = encode(lanes, radix)
        running.append(running_case(app, lanes, radix, key, w))
        fresh.append(fresh_case(app, lanes, radix, rank, w1))
        weights.append(key_case(app, rank, radix, lanes, key, [w, w1, w1]))
    return dict(schema="pgl-vectors/compress_claims/v1", theorems=THEOREMS, app=app,
                assignment=words(ASSIGNMENT), row_point_cases=rows, claim_check_cases=running,
                fresh_check_cases=fresh, key_weight_cases=weights)


def main():
    raw = (ROOT / PATH).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == parse(MANIFEST.read_text()).get(PATH), "manifest pin")
    match(json.loads(raw), expected())
    print("compress_claims: 14 row cases, 22 named checks and both three-claim batches match")


if __name__ == "__main__":
    main()
