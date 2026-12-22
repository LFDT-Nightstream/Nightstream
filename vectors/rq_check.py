#!/usr/bin/env python3
"""Check vectors/rq/ against vectors/README.md with an implementation independent of Lean's.

Usage:  python3 vectors/rq_check.py

From the README alone (DR-008, DR-022), this script re-implements R_q = F_q[X]/(X^64 + 1)
over the prime q = 2^64 - 59, centred representatives, the norms, the byte codec, challenges
from field elements and Ajtai commitments. For every case it recomputes each
recorded output from the case's inputs and compares it with what Lean recorded:

* ring.json: add, sub, neg_a, and mul by the README's reduction (X^64 = -1, so coefficient k
  is c_k - c_{k+64} for the plain product c);
* norms.json: centred, inf_norm, one_norm (and that it is below 2^69), is_challenge;
* encode.json, encode_vec.json: bytes, its length, m, and that decoding gives the input back;
* decode_reject.json: that the decoder rejects each input, and why: a wrong length, or exactly
  one word in [q, 2^64) in an input of the right length; `m` is null for "ring" and 2 for "vec";
* challenge.json: challenge, centred and is_challenge (always true) from the five elements, by
  DR-023's decoder (coefficient h is digit h of x_0 + x_1 q + ... + x_4 q^4 in base 5, minus 2);
* ajtai.json: commitment = A w with A row-major, the shapes in the README's order, and w with
  centred coefficients in [-1, 1] in even cases;
* toom8x4.json: each prepared word before canonical reduction, dot = a_0 b_0 + ... + a_{n-1} b_{n-1}, mask_dot
  likewise from a and mask in a paired order, each schedule's fields for its kind with positive
  sizes that sum to n, and that the cases cover the four kinds and 1, 2, 3, 8 and 16 terms.

It also checks every header (schema, q, N, count and the README's case count, the challenge's
element count), that labels are unique, that every input ring element has 64 canonical
coefficients and that every draw has five canonical elements. It does not rerun SplitMix64 to check how the inputs were made, nor
check the theorem names (tests/Exec/ExecRq.lean and formal/scripts/doc_names.py do). It exits 1 on
any mismatch.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "rq"
Q = 2**64 - 59
N = 64
B_C = 2
DRAW = 5
WORD = 8
ELEM_BYTES = N * WORD
COUNTS = {"ring": 200, "norms": 153, "encode": 63, "encode_vec": 21,
          "decode_reject": 57, "challenge": 162, "ajtai": 20, "toom8x4": 22}
AJTAI_SHAPES = [(1, 1), (1, 3), (2, 3), (3, 2), (2, 4)]
TOOM_SCHEDULES = {"flat": {"kind"}, "contiguous": {"kind", "blocks"},
                  "pair_contiguous": {"kind", "blocks", "mask", "mask_dot"},
                  "merged": {"kind", "parts"}}
TOOM_TERMS = {1, 2, 3, 8, 16}


def load(name, errors):
    f = json.loads((ROOT / f"{name}.json").read_text())
    want = {"schema": f"pgl-vectors/rq/{name}/v1", "q": str(Q), "N": N, "count": COUNTS[name]}
    for key, v in want.items():
        if f.get(key) != v:
            errors.append(f"{name}.json: header {key} is {f.get(key)!r}, expected {v!r}")
    if len(f["cases"]) != f["count"]:
        errors.append(f"{name}.json: {len(f['cases'])} cases, the header says {f['count']}")
    labels = [c["label"] for c in f["cases"]]
    if len(set(labels)) != len(labels):
        errors.append(f"{name}.json: labels are not unique")
    return f


def elem(xs, errors, where):
    """An input ring element: 64 canonical residues as decimal strings."""
    if not isinstance(xs, list) or len(xs) != N or any(
            not isinstance(c, str) or not c.isdigit() or str(int(c)) != c
            or int(c) >= Q for c in xs):
        errors.append(f"{where}: an input is not 64 canonical residues")
        return [0] * N
    return [int(c) % Q for c in xs]


def strs(x):
    return [str(c) for c in x]


def centre(c):
    return c if c <= (Q - 1) // 2 else c - Q


# R_q --------------------------------------------------------------------------------------------

def add(x, y):
    return [(a + b) % Q for a, b in zip(x, y)]


def sub(x, y):
    return [(a - b) % Q for a, b in zip(x, y)]


def neg(x):
    return [-a % Q for a in x]


def mul(x, y):
    """The plain product c has degree below 2N. X^N = -1 moves c_{k+N} onto coefficient k with
    its sign flipped, so coefficient k is c_k - c_{k+N}."""
    c = [0] * (2 * N)
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                c[i + j] += a * b
    return [(c[k] - c[k + N]) % Q for k in range(N)]


def monomial(e):
    return [int(i == e) for i in range(N)]


assert mul(monomial(31), monomial(33)) == [Q - 1] + [0] * (N - 1)
assert mul(monomial(31), monomial(34)) == [0, Q - 1] + [0] * (N - 2)


def is_challenge(x):
    return all(-B_C <= centre(c) <= B_C for c in x)


# The codec --------------------------------------------------------------------------------------

def encode(x):
    return b"".join(c.to_bytes(WORD, "little") for c in x)


def words(bs):
    return [int.from_bytes(bs[i:i + WORD], "little") for i in range(0, len(bs), WORD)]


def decode_vec(bs, m):
    """m ring elements from exactly 512 m bytes whose words are all below q, else None."""
    if len(bs) != m * ELEM_BYTES:
        return None
    ws = words(bs)
    if any(w >= Q for w in ws):
        return None
    return [ws[i * N:(i + 1) * N] for i in range(m)]


def decode(bs):
    v = decode_vec(bs, 1)
    return None if v is None else v[0]


# The files --------------------------------------------------------------------------------------

def check_ring(errors):
    f = load("ring", errors)
    for case in f["cases"]:
        where = f"ring.json {case['label']}"
        a, b = elem(case["a"], errors, where), elem(case["b"], errors, where)
        for key, v in (("add", add(a, b)), ("sub", sub(a, b)), ("neg_a", neg(a)),
                       ("mul", mul(a, b))):
            if case[key] != strs(v):
                errors.append(f"{where}: {key} differs")
    return len(f["cases"])


def check_norms(errors):
    f = load("norms", errors)
    for case in f["cases"]:
        where = f"norms.json {case['label']}"
        x = elem(case["x"], errors, where)
        cs = [centre(c) for c in x]
        one = sum(abs(c) for c in cs)
        got = {"centred": cs, "inf_norm": str(max(abs(c) for c in cs)), "one_norm": str(one),
               "is_challenge": is_challenge(x)}
        for key, v in got.items():
            if case[key] != v:
                errors.append(f"{where}: {key} is {v}, the case says {case[key]}")
        if one >= 2**69:
            errors.append(f"{where}: one_norm is not below 2^69")
    return len(f["cases"])


def check_encode(errors):
    f = load("encode", errors)
    for case in f["cases"]:
        where = f"encode.json {case['label']}"
        x = elem(case["x"], errors, where)
        bs = encode(x)
        if case["bytes"] != bs.hex() or len(bs) != ELEM_BYTES:
            errors.append(f"{where}: bytes differ")
        if decode(bytes.fromhex(case["bytes"])) != x:
            errors.append(f"{where}: bytes do not decode to x")
    return len(f["cases"])


def check_encode_vec(errors):
    f = load("encode_vec", errors)
    for case in f["cases"]:
        where = f"encode_vec.json {case['label']}"
        v = [elem(x, errors, where) for x in case["v"]]
        if case["m"] != len(v):
            errors.append(f"{where}: m is {case['m']}, v has {len(v)} elements")
        bs = b"".join(encode(x) for x in v)
        if case["bytes"] != bs.hex() or len(bs) != ELEM_BYTES * len(v):
            errors.append(f"{where}: bytes differ")
        if decode_vec(bytes.fromhex(case["bytes"]), case["m"]) != v:
            errors.append(f"{where}: bytes do not decode to v")
    return len(f["cases"])


def reject_reason(bs, n):
    """Why an input for n ring elements is not an encoding: its length, or the one word >= q."""
    if len(bs) != n * ELEM_BYTES:
        return "length"
    bad = [i for i, w in enumerate(words(bs)) if w >= Q]
    if len(bad) == 1:
        return "word"
    return f"{len(bad)} words >= q"  # neither of the README's kinds; 0 means it decodes


def check_decode_reject(errors):
    f = load("decode_reject", errors)
    reasons = {}
    for case in f["cases"]:
        where = f"decode_reject.json {case['label']}"
        bs = bytes.fromhex(case["bytes"])
        if case["bytes"] != bs.hex():
            errors.append(f"{where}: bytes are not lowercase hexadecimal")
        target, m = case["target"], case["m"]
        if (target, m) not in (("ring", None), ("vec", 2)):
            errors.append(f"{where}: target {target!r} with m {m!r}")
            continue
        n = 1 if target == "ring" else m
        accepted = (decode(bs) if target == "ring" else decode_vec(bs, m)) is not None
        reason = reject_reason(bs, n)
        if accepted or reason not in ("length", "word"):
            errors.append(f"{where}: the decoder accepts it or the reason is {reason}")
        reasons[reason] = reasons.get(reason, 0) + 1
    return len(f["cases"]), reasons


def challenge_of_draw(xs):
    """DR-023: coefficient h is digit h of n = x_0 + x_1 q + ... + x_4 q^4 in base 5, minus 2."""
    n = sum(x * Q**k for k, x in enumerate(xs))
    return [(n // 5**h) % 5 - B_C for h in range(N)]


def check_challenge(errors):
    f = load("challenge", errors)
    if f.get("elements") != DRAW:
        errors.append(f"challenge.json: header elements is {f.get('elements')}, expected {DRAW}")
    for case in f["cases"]:
        where = f"challenge.json {case['label']}"
        xs = case["elements"]
        if len(xs) != DRAW or any(not isinstance(c, str) or not c.isdigit() or str(int(c)) != c
                                  or int(c) >= Q for c in xs):
            errors.append(f"{where}: the draw is not five canonical residues")
        cs = challenge_of_draw([int(c) for c in xs])
        c = [z % Q for z in cs]
        if case["challenge"] != strs(c) or case["centred"] != cs:
            errors.append(f"{where}: challenge or centred differs")
        if case["is_challenge"] is not True or not is_challenge(c):
            errors.append(f"{where}: is_challenge is {case['is_challenge']}, expected true")
    return len(f["cases"])


def check_ajtai(errors):
    f = load("ajtai", errors)
    shapes = [(c["kappa"], c["m"]) for c in f["cases"]]
    if shapes != [s for s in AJTAI_SHAPES for _ in range(4)]:
        errors.append(f"ajtai.json: the shapes are not four of each of {AJTAI_SHAPES}")
    for i, case in enumerate(f["cases"]):
        where = f"ajtai.json {case['label']}"
        kappa, m = case["kappa"], case["m"]
        A = [elem(x, errors, where) for x in case["A"]]
        w = [elem(x, errors, where) for x in case["w"]]
        if len(A) != kappa * m or len(w) != m:
            errors.append(f"{where}: A has {len(A)} entries and w {len(w)} for shape {kappa, m}")
            continue
        cm = []
        for row in range(kappa):
            acc = [0] * N
            for j in range(m):
                acc = add(acc, mul(A[row * m + j], w[j]))
            cm.append(strs(acc))
        if case["commitment"] != cm:
            errors.append(f"{where}: commitment differs")
        if i % 2 == 0 and any(abs(centre(c)) > 1 for x in w for c in x):
            errors.append(f"{where}: w is not in [-1, 1] in an even case")
    return len(f["cases"])


def dot(xs, ys):
    acc = [0] * N
    for x, y in zip(xs, ys, strict=True):
        acc = add(acc, mul(x, y))
    return acc


def prepare_words(operand):
    """Reproduce the two folds of residue_word, retaining representatives >= q."""
    def fold(x):
        hi, lo = divmod(x, 2**64)
        return lo + 59 * hi

    def evaluate(poly):
        def at(x, coeffs):
            bias = 1 + sum(abs(x)**i for i in range(1, len(coeffs), 2)) if x < 0 else 0
            return fold(fold(bias * Q + sum(c * x**i for i, c in enumerate(coeffs))))

        points = [1, -1, 2, -2]
        if len(poly) == 8:
            points += [4, -4, 8, -8]
        reciprocal = [2, -2, 4, -4, 8] if len(poly) == 8 else [2]
        return ([poly[0], poly[-1]] + [at(x, poly) for x in points]
                + [at(x, poly[::-1]) for x in reciprocal])

    high = [fold(2296021864060584341 * c) for c in operand[32:]]
    for sign in (1, -1):
        half = [fold(fold(lo + (hi if sign == 1 else 9 * Q - hi)))
                for lo, hi in zip(operand[:32], high, strict=True)]
        columns = [evaluate(half[k::4]) for k in range(4)]
        for row in zip(*columns, strict=True):
            yield from evaluate(row)


def check_preparations(cases, errors):
    mixed = [((1 if i % 2 == 0 else -1) * (i + 1 if i % 3 == 0 else Q // 2 - i)) % Q
             for i in range(N)]
    inputs = {"zero": [0] * N, "unit": [1] + [0] * (N - 1),
              "all_q_minus_1": [Q - 1] * N, "mixed": mixed}
    if [c["label"] for c in cases] != list(inputs):
        errors.append("toom8x4.json: preparation operands differ")
        return
    for case in cases:
        where = f"toom8x4.json prepare {case['label']}"
        operand = elem(case["operand"], errors, where)
        if set(case) != {"label", "operand", "raw_words"} or operand != inputs[case["label"]]:
            errors.append(f"{where}: fields or coefficients differ")
        words = list(prepare_words(operand))
        if len(words) != 210 or any(not 0 <= x < 2**64 for x in words) or case["raw_words"] != strs(words):
            errors.append(f"{where}: expected 210 exact u64 words")


def check_toom8x4(errors):
    f = load("toom8x4", errors)
    check_preparations(f["prepare_cases"], errors)
    kinds, terms = set(), set()
    for case in f["cases"]:
        where = f"toom8x4.json {case['label']}"
        if set(case) != {"label", "a", "b", "dot", "schedule"}:
            errors.append(f"{where}: its keys are {sorted(case)}")
            continue
        a = [elem(x, errors, where) for x in case["a"]]
        b = [elem(x, errors, where) for x in case["b"]]
        if not a or len(a) != len(b):
            errors.append(f"{where}: a has {len(a)} terms and b {len(b)}")
            continue
        if case["dot"] != strs(dot(a, b)):
            errors.append(f"{where}: dot differs")
        schedule = case["schedule"]
        if not isinstance(schedule, dict):
            errors.append(f"{where}: schedule is not an object")
            continue
        kind = schedule.get("kind")
        if set(schedule) != TOOM_SCHEDULES.get(kind):
            errors.append(f"{where}: schedule {kind!r} has the fields {sorted(schedule)}")
            continue
        if kind != "flat":
            size_key = "parts" if kind == "merged" else "blocks"
            sizes = schedule[size_key]
            if (not isinstance(sizes, list) or not sizes
                    or any(type(s) is not int or s <= 0 for s in sizes)
                    or sum(sizes) != len(a)):
                errors.append(f"{where}: {size_key} {sizes!r} are not positive integers summing to {len(a)}")
        if kind == "pair_contiguous":
            if not isinstance(schedule["mask"], list):
                errors.append(f"{where}: mask is not a list")
                continue
            mask = [elem(x, errors, where) for x in schedule["mask"]]
            if len(mask) != len(a):
                errors.append(f"{where}: mask has {len(mask)} terms and a {len(a)}")
            elif schedule["mask_dot"] != strs(dot(a, mask)):
                errors.append(f"{where}: mask_dot differs")
        kinds.add(kind)
        terms.add(len(a))
    if kinds != set(TOOM_SCHEDULES) or terms != TOOM_TERMS:
        errors.append(f"toom8x4.json: the cases cover the kinds {sorted(kinds)} and {sorted(terms)} terms")
    return len(f["cases"])


def main():
    errors = []
    counts = [check_ring(errors), check_norms(errors), check_encode(errors),
              check_encode_vec(errors)]
    n_rej, reasons = check_decode_reject(errors)
    counts += [check_challenge(errors), check_ajtai(errors), check_toom8x4(errors)]
    for e in errors:
        print(e, file=sys.stderr)
    if errors:
        return 1
    print(f"rq: {sum(counts)} ring, norm, codec, challenge, Ajtai and Toom dot-product cases "
          f"and 4 × 210 prepared words match the README; {n_rej} decoder inputs are rejected "
          f"({reasons.get('length', 0)} wrong lengths, {reasons.get('word', 0)} with one word >= q)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
