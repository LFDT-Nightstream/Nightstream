#!/usr/bin/env python3
"""Check vectors/shake/shake.json against hashlib's SHAKE128 and SHAKE256.

Lean's `shake128` and `shake256` wrote every output (formal/scripts/shake_vectors.lean). This
checker recomputes each one with Python's standard library and shares no code with Lean or Rust.
It also checks the cases that formal/tests/Exec/ExecHash.lean guards, the output lengths around
each rate, the prefix pairs, and that among the outputs of one input every shorter one is a prefix
of every longer one.
"""
import hashlib
import json
import re

from manifest import MANIFEST, ROOT, parse

PATH = "shake/shake.json"
EXEC = "ProtogaLattice.Exec."
THEOREMS = [EXEC + "length_shake128", EXEC + "length_shake256",
            EXEC + "take_shake128", EXEC + "take_shake256"]
# FIPS 202, section 6.2: SHAKE128 has capacity 256 bits and SHAKE256 has capacity 512 bits of the
# 1600-bit state, so their rates are 168 and 136 bytes.
XOF = {168: hashlib.shake_128, 136: hashlib.shake_256}
HEX = re.compile(r"(?:[0-9a-f]{2})*")
ABC = b"abc"


def test_bytes(n):
    return bytes(i % 251 for i in range(n))


GUARDED = {
    168: [(ABC, 32), (test_bytes(0), 32), (test_bytes(0), 200), (test_bytes(167), 32),
          (test_bytes(168), 32), (test_bytes(168), 169), (test_bytes(169), 64),
          (test_bytes(336), 200), (test_bytes(1000), 64)],
    136: [(ABC, 32), (ABC, 64), (test_bytes(0), 32), (test_bytes(0), 64), (test_bytes(0), 300),
          (test_bytes(135), 32), (test_bytes(135), 136), (test_bytes(136), 32),
          (test_bytes(136), 137), (test_bytes(137), 64), (test_bytes(137), 300),
          (test_bytes(272), 32), (test_bytes(272), 136), (test_bytes(1000), 64),
          (test_bytes(1000), 137), (test_bytes(1000), 300)],
}


def check(ok, label):
    if not ok:
        raise ValueError(f"shake: {label}")


def keys(obj, names):
    check(type(obj) is dict and obj.keys() == set(names.split()), f"expected fields {names}")


def length(x):
    check(type(x) is int and x >= 0, "a length is a non-negative integer")
    return x


def rate_of(obj):
    check(type(obj["rate"]) is int and obj["rate"] in XOF, "rate is 168 or 136")
    return obj["rate"]


def unhex(s):
    check(type(s) is str and HEX.fullmatch(s) is not None, "bytes are lowercase hex")
    return bytes.fromhex(s)


def check_cases(cases):
    outputs = {}
    for i, case in enumerate(cases):
        keys(case, "rate input_hex out_len output_hex")
        rate, message = rate_of(case), unhex(case["input_hex"])
        n, output = length(case["out_len"]), unhex(case["output_hex"])
        check(len(output) == n, f"case {i} has {len(output)} bytes for out_len {n}")
        check(XOF[rate](message).digest(n) == output, f"case {i} differs from hashlib")
        by_length = outputs.setdefault((rate, message), {})
        check(n not in by_length, f"case {i} repeats an earlier case")
        by_length[n] = output
    return outputs


def check_coverage(outputs):
    for rate, guarded in GUARDED.items():
        for message, n in guarded:
            check(n in outputs.get((rate, message), {}),
                  f"rate {rate} lacks ExecHash's case of {len(message)} bytes in, {n} out")
        lengths = {n for (r, _), by_length in outputs.items() if r == rate for n in by_length}
        check({0, 1, rate - 1, rate, rate + 1} <= lengths and max(lengths) > 2 * rate,
              f"rate {rate} lacks an output length at a block boundary")
        inputs = {len(message) for r, message in outputs if r == rate}
        check({0, rate - 1, rate, rate + 1} <= inputs and max(inputs) > 2 * rate,
              f"rate {rate} lacks an input length at a block boundary")


def check_prefixes(outputs):
    for (rate, message), by_length in outputs.items():
        ordered = [by_length[n] for n in sorted(by_length)]
        for short, long in zip(ordered, ordered[1:]):
            check(long.startswith(short),
                  f"rate {rate}, {len(message)} bytes in: {len(short)} is not a prefix of {len(long)}")


def no_dup_keys(pairs):
    obj = {}
    for k, v in pairs:
        check(k not in obj, f"duplicate JSON key {k!r}")
        obj[k] = v
    return obj


def check_pairs(pairs, outputs):
    check(type(pairs) is list, "prefix_pairs is a list")
    straddles = set()
    seen = set()
    for i, pair in enumerate(pairs):
        keys(pair, "rate input_hex short_len long_len")
        rate, message = rate_of(pair), unhex(pair["input_hex"])
        m, n = length(pair["short_len"]), length(pair["long_len"])
        key = (rate, message, m, n)
        check(key not in seen, f"prefix pair {i} repeats an earlier pair")
        seen.add(key)
        by_length = outputs.get((rate, message), {})
        check(m < n and m in by_length and n in by_length, f"prefix pair {i} names no two distinct cases")
        check(by_length[n][:m] == by_length[m], f"prefix pair {i} is not a prefix")
        straddles.add((rate, m - rate, n - rate))
    for rate in XOF:
        check({(rate, -1, 0), (rate, 0, 1)} <= straddles,
              f"rate {rate} lacks a prefix pair across the first block boundary")
    check(len(pairs) == 18, f"expected 18 prefix pairs, got {len(pairs)}")
    return len(pairs)


def main():
    raw = (ROOT / PATH).read_bytes()
    data = json.loads(raw, object_pairs_hook=no_dup_keys)
    keys(data, "schema theorems count prefix_pairs cases")
    check(data["schema"] == "pgl-vectors/shake/v1", "schema")
    check(data["theorems"] == THEOREMS, "Lean theorems")
    cases = data["cases"]
    check(type(cases) is list and length(data["count"]) == len(cases), "count")
    outputs = check_cases(cases)
    check_coverage(outputs)
    check_prefixes(outputs)
    pairs = check_pairs(data["prefix_pairs"], outputs)
    check(parse(MANIFEST.read_text()).get(PATH) == hashlib.sha256(raw).hexdigest(), "manifest pin")
    by_rate = [sum(case["rate"] == rate for case in cases) for rate in XOF]
    check(by_rate == [54, 58], f"expected [54, 58] cases by rate, got {by_rate}")
    print(f"shake: {by_rate[0]} SHAKE128 and {by_rate[1]} SHAKE256 outputs, "
          f"{pairs} prefix pairs and manifest match")


if __name__ == "__main__":
    main()
