#!/usr/bin/env python3
"""Check kernels.json by dense evaluation and direct folding."""
import json
from functools import reduce
from pathlib import Path

from common_check import ZERO, balanced_digits, bits, duplex, e_add, e_mul, e_sub, eq_e, horner, nc
from rq_check import Q


def check(name, actual, expected):
    if actual != expected:
        raise ValueError(f"{name} differs from dense evaluation")


def bind(column, x):
    return [(a + (b - a) * x) % Q for a, b in zip(column[::2], column[1::2], strict=True)]


def equality(beta):
    weights = [1]
    for b in reversed(beta):
        weights = [w * factor % Q for w in weights for factor in (1 - b, b)]
    return weights


def evaluate(coefficients, x):
    return sum(c * x**j for j, c in enumerate(coefficients)) % Q


def check_direct(v):
    alpha, *rest = v["alpha"]
    check("direct weights", v["weights"], equality(rest))
    check("direct degree", len(v["message"]), 9)
    values = []
    for x in range(9):
        rows = zip(v["weights"], *(bind(v[k], x) for k in "abcs"), strict=True)
        values.append(sum(w * (a * b - c + s ** 7) for w, a, b, c, s in rows) % Q)
        factor = (1 - alpha) * (1 - x) + alpha * x
        check(f"direct message at {x}", evaluate(v["message"], x), factor * values[-1] % Q)
    check("direct", v["samples"], values[:8])
    check("direct tail width", len(v["tail"]), 7)
    claim = (1 - alpha) * values[0] + alpha * values[1]
    quotient = [(claim - alpha * sum(v["tail"])) % Q, *v["tail"]]
    for x in range(8):
        check(f"direct quotient at {x}", evaluate(quotient, x), values[x])


def check_scaled(v):
    column = v["column"]
    weights = [v["xi"] * w % Q for w in equality(v["beta"])]
    for r, expected in enumerate(v["rounds"]):
        def value(x):
            return sum(a * b for a, b in zip(bind(weights, x), bind(column, x), strict=True)) % Q
        check(f"scaled round {r}", expected, [value(0), value(2)])
        if r + 1 < len(v["point"]):
            weights = bind(weights, v["point"][r])
            column = bind(column, v["point"][r])
    check("scaled width", len(column), 2)


def check_main(v):
    codes, bound, tau = v["codes"], v["bound"], v["tau"]
    check("witness", v["witness"], [(i - bound) % Q for i in codes])
    inverse = [pow(tau - x, -1, Q) for x in range(-bound, bound + 1)]
    check("inverse", v["inverse"], inverse)
    check("scaled inverse", v["scaled"], [tau * x % Q for x in inverse])
    check("zero suffix", v["witness"][-16:], [0] * 16)
    columns = [v["witness"], v["weights"], [v["xi"] * e % Q for e in equality(v["beta"])],
               [v["inverse"][i] for i in codes], [v["scaled"][i] for i in codes],
               [v["lambda"]] * len(codes)]
    claim = v["claim"]
    for r, (message, draw) in enumerate(zip(v["messages"], v["point"], strict=True)):
        check(f"main degree {r}", len(message), 4)
        check(f"main claim {r}", (message[0] + sum(message)) % Q, claim)
        for x in range(4):
            pairs = zip(*(bind(c, x) for c in columns), strict=True)
            total = sum(w * (g - e * a) + e * b + s * a for w, g, e, a, b, s in pairs)
            check(f"main round {r} at {x}", evaluate(message, x), total % Q)
        claim = evaluate(message, draw)
        columns = [bind(c, draw) for c in columns]


def check_tail(v):
    lam, inverse, scaled = v["constants"]
    weights = equality(v["beta"])
    checks = [c * w % Q for c in v["checks"] for w in weights]
    for r, expected in enumerate(v["rounds"]):
        def value(x):
            return sum(e * scaled + lam * inverse for e in bind(checks, x)) % Q
        check(f"tail round {r}", expected, [value(0), value(2), 0])
        if r < len(v["point"]):
            checks = bind(checks, v["point"][r])
    check("restored columns", v["restored"], [[e, lam, inverse, scaled] for e in checks])


def fold(values, draw):
    return [e_add(a, e_mul(draw, e_sub(b, a)))
            for a, b in zip(values[::2], values[1::2], strict=True)]


def dot(a, b):
    return reduce(e_add, (e_mul(x, y) for x, y in zip(a, b, strict=True)), ZERO)


def check_key(v):
    values = v["values"]
    check("key lanes", len(v["form"]), 64)
    check("key blocks with weights", len(v["blocks"]), 3)
    check("key cells", len(values), 4 * 64)
    check("key rounds", len(v["point"]), 8)
    weights = [e_mul(w, b) for b in v["blocks"] + [ZERO] for w in v["form"]]
    claim = dot(values, weights)
    check("key claim", tuple(v["claim"]), claim)
    for r, (message, draw) in enumerate(zip(v["messages"], v["point"], strict=True)):
        check(f"key degree {r}", len(message), 3)
        check(f"key claim {r}", e_add(message[0], horner(message, (1, 0))), claim)
        for x in [(0, 0), (1, 0), (0, 1)]:
            check(f"key round {r} at {x}", horner(message, x), dot(fold(values, x), fold(weights, x)))
        claim = horner(message, draw)
        values, weights = fold(values, draw), fold(weights, draw)
    check("key opening", tuple(v["opening"]), values[0])
    check("key terminal claim", tuple(v["final"]), claim)
    check("key product", claim, e_mul(values[0], weights[0]))


def check_fresh(v):
    def gate(row):
        weight, digit, a, b, c, s = row
        s2 = e_mul(s, s)
        s7 = e_mul(e_mul(s2, s2), e_mul(s2, s))
        relation = e_add(e_sub(e_mul(a, b), c), s7)
        return e_mul(weight, e_add(nc(digit, 2), e_mul(v["gamma"], relation)))

    z, witness = v["assignment"], v["witness"]
    check("fresh constant", z[0], 1)
    check("fresh columns", len(z), 4)
    check("fresh width", len(witness), 128)
    check("fresh span padding", witness[123:], [0] * 5)
    check("fresh digits", all(d in (0, 1, Q - 1) for d in witness), True)
    for j in range(3):
        check(f"fresh column {j+1}", evaluate(witness[j * 41:(j + 1) * 41], 3), z[j+1])
    check("fresh dimension", len(v["alpha"]), 7)
    check("fresh rounds", len(v["point"]), 7)
    columns = [[eq_e(v["alpha"], bits(i, 7)) for i in range(128)], [(d, 0) for d in witness]]
    for name, j in zip("abcs", [1, 2, 0, 3], strict=True):
        column = [ZERO] * 128
        for i, coeff in zip(v["rows"], v[name], strict=True):
            column[i] = e_add(column[i], (coeff * z[j], 0))
        columns.append(column)
    check("fresh rows", [gate(row) for row in zip(*columns, strict=True)], [ZERO] * 128)
    claim = ZERO
    for r, (message, draw) in enumerate(zip(v["messages"], v["point"], strict=True)):
        check(f"fresh degree {r}", len(message), 9)
        check(f"fresh claim {r}", e_add(message[0], horner(message, (1, 0))), claim)
        for x in range(9):
            sample = (x, 0)
            total = ZERO
            for row in zip(*(fold(c, sample) for c in columns), strict=True):
                total = e_add(total, gate(row))
            check(f"fresh round {r} at {x}", horner(message, sample), total)
        columns = [fold(c, draw) for c in columns]
        claim = horner(message, draw)
    check("fresh final", tuple(v["final"]), claim)
    check("fresh terminal equation", claim, gate([c[0] for c in columns]))


def check_scalar(v):
    sponge = duplex(v["tag"])
    witness = [(x, 0) for x in v["witness"]]
    weights = [tuple(x) for x in v["weights"]] + [e_mul(v["mu"], x) for x in v["weights"]]
    claim = dot(witness, weights)
    check("scalar claim", tuple(v["claim"]), claim)
    for r, (wire, draw) in enumerate(zip(v["wire"], v["point"], strict=True)):
        a, c = map(tuple, wire)
        b = e_sub(e_sub(claim, e_add(a, a)), c)

        def polynomial(x):
            return e_add(a, e_mul(x, e_add(b, e_mul(x, c))))

        for x in [(0, 0), (1, 0), (2, 0)]:
            check(f"scalar round {r} at {x}", polynomial(x), dot(fold(witness, x), fold(weights, x)))
        sponge.absorb(a + b + c)
        check(f"scalar challenge {r}", draw, sponge.squeeze(2))
        claim = polynomial(draw)
        witness, weights = fold(witness, draw), fold(weights, draw)
    check("scalar opening", witness, [tuple(v["opening"])])
    check("scalar final value", tuple(v["value"]), claim)
    check("scalar product", dot(witness, weights), claim)


def check_folding(v):
    def gate(weight, digit, power):
        square = e_mul(power, power)
        seventh = e_mul(e_mul(square, square), e_mul(square, power))
        return e_mul(weight, e_add(nc(digit, 2), e_mul(v["gamma"], e_sub(seventh, power))))

    z, w = v["assignment"], v["witness"]
    check("folding assignment", z, [1, Q - 4886718345])
    check("folding digits", w, [0] * 64 + balanced_digits(z[1], 64))
    check("folding alpha", len(v["alpha"]), 7)
    check("folding challenges", len(v["point"]), 7)
    weights = [eq_e(v["alpha"], bits(i, 7)) for i in range(128)]
    lane = [1 if i == 0 else w[i] if i % 4 == 0 else 0 for i in range(128)]
    # The two-row merged circuit repeats each row over all 64 coefficient indices.
    for name, widths, power in [("lane", [8] * 7, lane),
                                ("merged", [4] * 6 + [8], [1] * 64 + [0] * 64),
                                ("range", [4] * 7, [0] * 128)]:
        columns = [weights, [(d, 0) for d in w], [(s, 0) for s in power]]
        claim = ZERO
        rounds = zip(v[name]["messages"], v["point"], widths, strict=True)
        for r, (wire, draw, degree) in enumerate(rounds):
            check(f"{name} compressed width {r}", len(wire), degree)
            # Recover the omitted linear coefficient using g(0) + g(1) = claim.
            linear = e_sub(claim, e_add(wire[0], horner(wire, (1, 0))))
            message = [wire[0], linear, *wire[1:]]
            for j in range(degree + 1):
                x = (j, 0)
                total = ZERO
                for row in zip(*(fold(c, x) for c in columns), strict=True):
                    total = e_add(total, gate(*row))
                check(f"{name} round {r} at {j}", horner(message, x), total)
            claim = horner(message, draw)
            columns = [fold(c, draw) for c in columns]
        check(f"{name} final", tuple(v[name]["final"]), claim)
        check(f"{name} terminal equation", claim, gate(*(c[0] for c in columns)))


def check_direct_batch(v):
    sponge = duplex(v["tag"])
    check("batch alpha", v["alpha"], [sponge.squeeze(2) for _ in range(3)])
    check("batch gamma", v["gamma"], sponge.squeeze(2))
    check("batch beta", v["beta"], sponge.squeeze(2))
    check("batch members", len(v["assignments"]), 3)
    check("batch rounds", len(v["point"]), 3)

    def columns(z):
        check("batch width", len(z), 8)
        check("batch constant", z[0], 1)
        check("batch public product", z[3], z[1] * z[2] % Q)
        check("batch digits", all(x in (0, 1, Q - 1) for x in z[5:]), True)
        mask = [0] * 5 + [1] * 3
        digits = [0] * 5 + z[5:]
        b = [1, z[2]] + [1] * 6
        s = [0] * 5 + [z[5], 0, z[7]]
        c = [(x * y + t**7) % Q for x, y, t in zip(z, b, s, strict=True)]
        return [[(x, 0) for x in col] for col in (mask, digits, z, b, c, s)]

    def gate(mask, digit, a, b, c, s):
        s2 = e_mul(s, s)
        s7 = e_mul(e_mul(s2, s2), e_mul(s2, s))
        relation = e_add(e_sub(e_mul(a, b), c), s7)
        return e_add(e_mul(mask, nc(digit, 2)), e_mul(v["gamma"], relation))

    def total(weights, members):
        terms = [dot(weights, (gate(*row) for row in zip(*cols, strict=True))) for cols in members]
        return horner(terms, v["beta"])

    members = [columns(z) for z in v["assignments"]]
    weights = [eq_e(v["alpha"], bits(i, 3)) for i in range(8)]
    claim = ZERO
    rounds = zip(v["alpha"], v["wire"], v["messages"], v["point"], strict=True)
    for r, (alpha, wire, message, draw) in enumerate(rounds):
        check(f"batch wire {r}", len(wire), 7)
        check(f"batch degree {r}", len(message), 9)
        constant = e_sub(claim, e_mul(alpha, reduce(e_add, wire, ZERO)))
        for i in range(9):
            x = (i, 0)
            bound = [[fold(c, x) for c in cols] for cols in members]
            expected = total(fold(weights, x), bound)
            check(f"batch message {r} at {i}", horner(message, x), expected)
            restored = e_mul(eq_e([alpha], [x]), horner([constant, *wire], x))
            check(f"batch wire {r} at {i}", restored, expected)
        sponge.absorb([word for coefficient in message for word in coefficient])
        check(f"batch challenge {r}", draw, sponge.squeeze(2))
        claim = horner(message, draw)
        weights = fold(weights, draw)
        members = [[fold(c, draw) for c in cols] for cols in members]
    terminal = [[list(c[0]) for c in cols[1:]] for cols in members]
    check("batch terminal readings", v["values"], terminal)
    check("batch final", tuple(v["final"]), claim)
    check("batch terminal equation", total(weights, members), claim)


def decode(value):
    if isinstance(value, list):
        return [decode(x) for x in value]
    if isinstance(value, dict):
        return {k: decode(x) for k, x in value.items()}
    word = int(value)
    if not 0 <= word < Q:
        raise ValueError(f"noncanonical word {word}")
    return word


if __name__ == "__main__":
    data = decode(json.loads(Path(__file__).with_name("kernels.json").read_text()))
    for name in ("scaled", "tail"):
        case = data[name]
        check(f"{name} rounds", len(case["rounds"]), len(case["beta"]))
        check(f"{name} challenges", len(case["point"]), len(case["beta"]) - int(name == "tail"))
    check("split", data["scaled"]["split"], len(data["scaled"]["beta"]) // 2)
    check_direct(data["direct"])
    check_direct_batch(data["direct_batch"])
    check_scaled(data["scaled"])
    check_main(data["scaled"])
    check_tail(data["tail"])
    check_folding(data["folding"])
    check_key(data["key"])
    check_fresh(data["fresh"])
    check_scalar(data["scalar"])
    print("kernels: all evaluations match")
