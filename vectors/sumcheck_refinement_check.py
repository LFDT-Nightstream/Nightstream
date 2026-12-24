#!/usr/bin/env python3
"""Check the fixed-challenge traces by dense folding over Fq[u]/(u² − 2)."""
import hashlib
import json
from functools import reduce

from common_check import ONE, Q, ZERO, bits, e_add, e_mul, e_scale, e_sub, eq_e, horner, nc
from kernels_check import fold
from manifest import MANIFEST, ROOT, parse

PATH = "sumcheck_refinement/vectors.json"
INPUTS = "ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs."
DIRECT = "ProtogaLattice.Exec.IVC.DirectFresh."
THEOREMS = [
    "ProtogaLattice.Exec.RoundMachine.run_eq_prover",
    "ProtogaLattice.Exec.Refinement.prefix_correct",
    INPUTS + "separableKey_file",
    INPUTS + "structuredMain_file",
    "ProtogaLattice.Compression.Verifier.trackerInitDeferred_eq",
    "ProtogaLattice.Compression.Verifier.trackerBindDeferred_eq",
    "ProtogaLattice.Compression.Verifier.trackerBindDeferredBinned_eq",
    "ProtogaLattice.Compression.Verifier.trackerBindDeferredDispatch_eq",
    INPUTS + "structuredDeferred_file",
    INPUTS + "structuredDeferred_checked",
    "ProtogaLattice.Compression.Verifier.MainRounds.onlineAll_toSpec",
    INPUTS + "multiSlice_optimized_file",
    DIRECT + "directFreshPhase_agrees",
    DIRECT + "Joint.Registered.phase_file",
]
COMMON = "n challenges claim final_value "


def check(ok, label):
    if not ok:
        raise ValueError(f"sumcheck_refinement: {label}")


def keys(obj, names):
    check(type(obj) is dict and obj.keys() == set(names.split()), f"expected fields {names}")


def array(xs, length):
    check(type(xs) is list and len(xs) == length, f"expected {length} entries")
    return xs


def words(xs, length):
    check(all(type(x) is int and 0 <= x < Q for x in array(xs, length)), "noncanonical field word")
    return xs


def pair(x):
    return tuple(words(x, 2))


def pairs(xs, length):
    return [pair(x) for x in array(xs, length)]


def total(xs):
    return reduce(e_add, xs, ZERO)


def equality(beta):
    return [eq_e(beta, bits(i, len(beta))) for i in range(1 << len(beta))]


def replay(v, n, width, columns, gate):
    check(type(v["n"]) is int and v["n"] == n, "round count")
    challenges = pairs(v["challenges"], n)
    direct = "quotient_tails" in v
    rounds = array(v["full_rounds" if direct else "rounds"], n)
    claim = pair(v["claim"])
    if direct:
        check(claim == ZERO, "DirectFresh starts at zero")
        tails = array(v["quotient_tails"], n)
    for i, r in enumerate(challenges):
        p = pairs(rounds[i], width)
        check(e_add(p[0], horner(p, ONE)) == claim, f"round {i} sum")
        if direct:
            a = v["alpha"][i]
            tail = pairs(tails[i], 7)
            quotient = [e_sub(claim, e_mul(a, total(tail))), *tail]
            lo, hi = e_sub(ONE, a), e_sub(e_add(a, a), ONE)
            full = [e_add(e_mul(lo, x), e_mul(hi, y))
                    for x, y in zip(quotient + [ZERO], [ZERO] + quotient, strict=True)]
            check(full == p, f"round {i} quotient")
        for x in range(width):
            rows = zip(*(fold(c, (x, 0)) for c in columns), strict=True)
            expected = total(gate(*row) for row in rows)
            check(horner(p, (x, 0)) == expected, f"round {i} at {x}")
        claim = horner(p, r)
        columns = [fold(c, r) for c in columns]
    terminal = [c[0] for c in columns]
    check(gate(*terminal) == claim == pair(v["final_value"]), "terminal evaluation")
    if not direct:
        check(terminal[0] == pair(v["witness_value"]), "terminal witness")
    return terminal


def check_key(v):
    keys(v, COMMON + "rounds witness_value l b values lanes form blocks")
    check(words([v["l"], v["b"]], 2) == [6, 2], "lane and block dimensions")
    values = pairs(v["values"], 256)
    blocks, form = pairs(v["blocks"], 4), pairs(v["form"], 64)
    lanes = [total(e_mul(values[64*j + h], b) for j, b in enumerate(blocks)) for h in range(64)]
    check(lanes == pairs(v["lanes"], 64), "weighted lanes")
    replay(v, 8, 3, [values, [e_mul(b, f) for b in blocks for f in form]], e_mul)
    lane_point = v["challenges"][:6]
    lane_value = reduce(fold, lane_point, lanes)[0]
    weight = reduce(fold, lane_point, form)[0]
    check(e_mul(lane_value, weight) == horner(v["rounds"][5], lane_point[-1]), "lane-to-block claim")


def check_main(v, block_vars, widths):
    deferred = block_vars == 4
    n = 8 if deferred else 11
    size = 1 << n
    keys(v, COMMON + "rounds witness_value deferred block_vars bound slices beta tau psi "
         "inverse scaled codes witness weights" + (" split" if deferred else ""))
    check(v["deferred"] is deferred, "main path")
    check(words([v["block_vars"], v["bound"]], 2) == [block_vars, 3], "window and bound")
    if deferred:
        check(words([v["split"]], 1) == [1], "split")
    w = words(v["witness"], size)
    g = pairs(array(v["weights"], 1)[0], size)
    tau, psi = words(v["tau"], 4), pairs(v["psi"], 4)
    inverse, scaled = [], []
    for x in range(-3, 4):
        terms = [e_scale(pow(t - x, -1, Q), weight) for t, weight in zip(tau, psi, strict=True)]
        inverse.append(total(terms))
        scaled.append(total(e_scale(t, term) for t, term in zip(tau, terms, strict=True)))
    check(inverse == pairs(v["inverse"], 7) and scaled == pairs(v["scaled"], 7), "lookup dictionaries")
    codes = words(v["codes"], 64 if deferred else sum(1 << width for width in widths))
    check(all(code < 7 and w[i] == (code - 3) % Q for i, code in enumerate(codes)), "lookup codes")
    beta = pairs(v["beta"], max(widths))
    checks, constants = [ZERO]*size, [ZERO]*size
    for j, s in enumerate(array(v["slices"], 2)):
        keys(s, "offset vars lookup xi lambda" + (" first count" if deferred else ""))
        start = j << widths[0]
        length = 1 << widths[j]
        check(words([s["offset"], s["vars"]], 2) == [start, widths[j]], "aligned slices")
        check(s["lookup"] is (j == 0 or not deferred), "slice kind")
        xi, lam = pair(s["xi"]), pair(s["lambda"])
        if s["lookup"]:
            checks[start:start+length] = [e_mul(xi, b) for b in equality(beta[:widths[j]])]
            constants[start:start+length] = [lam]*length
        if deferred:
            check(words([s["first"], s["count"]], 2) == [2, 2], "selected chunks")
            check(any(w[start+16:start+32]) and not any(w[start+32:start+64]), "zero suffix")
    if not deferred:
        check(all((x + 3) % Q < 7 for x in w), "signed witness")
        if len(codes) < size:
            check(all(w[len(codes):]) and all(weight != ZERO for weight in g[len(codes):]), "outside pairs")

    def gate(x, weight, e, a, b, lam):
        return e_add(e_mul(x, weight), e_add(e_mul(e, e_sub(b, e_mul(x, a))), e_mul(lam, a)))

    def lookup(table):
        return [table[c] for c in codes] + [ZERO]*(size - len(codes))

    replay(v, n, 4, [[(x, 0) for x in w], g, checks, lookup(inverse), lookup(scaled), constants], gate)


def check_direct(v):
    keys(v, COMMON + "full_rounds quotient_tails m degree state_width lane matrices assignments T "
         "alpha gamma beta final_values")
    check(words([v["m"], v["degree"], v["state_width"]], 3) == [2, 8, 1], "CCS dimensions")
    lane = array(v["lane"], 2)
    check(lane[0] is True and lane[1] is False, "lane flags")
    alpha, gamma, beta = pairs(v["alpha"], 4), pair(v["gamma"]), pair(v["beta"])
    columns = [equality(alpha)]
    for j, has_lane in enumerate(lane):
        z = words(array(v["assignments"], 2)[j], 16)
        check(z[0] == 1, "constant column")
        mask = [0]*3 + [int(has_lane)]*13
        digit = [x*m for x, m in zip(z, mask, strict=True)]
        check(all(x in (0, 1, Q - 1) for x in digit), "ternary lane")
        matrices = array(array(v["matrices"], 2)[j], 4)
        products = []
        for matrix in matrices:
            out = [0]*16
            for cell in matrix:
                row, col, val = words(cell, 3)
                check(row < 16 and col < 16 and val != 0, "sparse cell")
                out[row] = (out[row] + val*z[col]) % Q
            products.append(out)
        for a, b, c, s in zip(*products, strict=True):
            check((a*b + s**7 - c) % Q == 0, "CCS row")
        expected = [mask, digit, *products] if has_lane else [mask, *products, [0]*16]
        check(expected == [words(t, 16) for t in array(array(v["T"], 2)[j], 6)], "CCS columns")
        columns.extend([[(x, 0) for x in t] for t in [mask, digit, *products]])

    def instance(mask, digit, a, b, c, s):
        seventh = reduce(e_mul, [s]*7)
        relation = e_sub(e_add(e_mul(a, b), seventh), c)
        return e_add(e_mul(mask, nc(digit, 2)), e_mul(gamma, relation))

    def gate(weight, *row):
        return e_mul(weight, e_add(instance(*row[:6]), e_mul(beta, instance(*row[6:]))))

    end = replay(v, 4, 9, columns, gate)
    check([pairs(xs, 5) for xs in array(v["final_values"], 2)] == [end[2:7], end[8:13]], "named values")


def check_structured_deferred(v):
    n = 13
    size = 1 << n
    block_vars = 7
    block_len = 1 << block_vars
    offsets = (0, 4096, 6144)
    widths = (12, 11, 10)
    expected_splits = (6, 5, 5)
    expected_def = (list(range(24, 32)), list(range(8, 16)), list(range(0, 8)))
    keys(v, COMMON + "rounds witness_value deferred block_vars bound slices "
         "outside_deferred_chunks beta tau psi inverse scaled codes witness weights")
    check(v["deferred"] is True, "structured_deferred path")
    check(words([v["block_vars"], v["bound"]], 2) == [block_vars, 3], "deferred dims")
    w = words(v["witness"], size)
    g = pairs(array(v["weights"], 1)[0], size)
    tau, psi = words(v["tau"], 4), pairs(v["psi"], 4)
    inverse, scaled = [], []
    for x in range(-3, 4):
        terms = [e_scale(pow(t - x, -1, Q), weight) for t, weight in zip(tau, psi, strict=True)]
        inverse.append(total(terms))
        scaled.append(total(e_scale(t, term) for t, term in zip(tau, terms, strict=True)))
    check(inverse == pairs(v["inverse"], 7) and scaled == pairs(v["scaled"], 7), "deferred lookup dicts")
    codes = words(v["codes"], 7168)
    check(all(code < 7 and w[i] == (code - 3) % Q for i, code in enumerate(codes)), "deferred codes")
    beta = pairs(v["beta"], max(widths))
    checks, constants = [ZERO]*size, [ZERO]*size
    for j, s in enumerate(array(v["slices"], 3)):
        keys(s, "offset vars split lookup xi lambda deferred_chunks")
        start = offsets[j]
        length = 1 << widths[j]
        check(words([s["offset"], s["vars"], s["split"]], 3) == [start, widths[j], expected_splits[j]],
              "deferred slice align/split")
        check(s["split"] == min(widths[j] // 2, block_vars - 1), "deferred split formula")
        check(s["lookup"] is True, "deferred slice lookup")
        def_chunks = words(s["deferred_chunks"], len(expected_def[j]))
        check(def_chunks == expected_def[j], "deferred chunk list")
        for ck in def_chunks:
            c0 = start + ck * block_len
            check(all(x == 0 for x in w[c0:c0 + block_len]), "deferred slice chunk zero witness")
            check(all(code == 3 for code in codes[c0:c0 + block_len]), "deferred slice chunk zero code")
        xi, lam = pair(s["xi"]), pair(s["lambda"])
        checks[start:start+length] = [e_mul(xi, b) for b in equality(beta[:widths[j]])]
        constants[start:start+length] = [lam]*length
    outside_def = words(v["outside_deferred_chunks"], 4)
    check(outside_def == [60, 61, 62, 63], "outside deferred chunks")
    for ck in outside_def:
        check(all(x == 0 for x in w[ck * block_len:(ck + 1) * block_len]), "outside deferred chunk zero")
    check(any(x != 0 for x in w[56 * block_len:60 * block_len]), "outside active chunks nonzero")

    def gate(x, weight, e, a, b, lam):
        return e_add(e_mul(x, weight), e_add(e_mul(e, e_sub(b, e_mul(x, a))), e_mul(lam, a)))

    def lookup(table):
        return [table[c] for c in codes] + [ZERO]*(size - len(codes))

    replay(v, n, 4, [[(x, 0) for x in w], g, checks, lookup(inverse), lookup(scaled), constants], gate)


def main():
    raw = (ROOT / PATH).read_bytes()
    data = json.loads(raw)
    keys(data, "schema theorems separable_key_product structured_main structured_tiles structured_deferred multi_slice_deferred direct_fresh_phase")
    check(data["schema"] == "pgl-vectors/sumcheck_refinement/v1", "schema")
    check(data["theorems"] == THEOREMS, "Lean theorems")
    check_key(data["separable_key_product"])
    check_main(data["structured_main"], 9, (10, 9))
    check_main(data["structured_tiles"], 10, (10, 10))
    check_structured_deferred(data["structured_deferred"])
    check_main(data["multi_slice_deferred"], 4, (6, 6))
    check_direct(data["direct_fresh_phase"])
    check(parse(MANIFEST.read_text()).get(PATH) == hashlib.sha256(raw).hexdigest(), "manifest pin")
    print("sumcheck_refinement: 55 dense rounds, quotient tails, terminal values and manifest match")


if __name__ == "__main__":
    main()
