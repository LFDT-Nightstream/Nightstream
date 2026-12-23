#!/usr/bin/env python3
"""Recompute the lookup codes, table inverses and pole refusals over Fq and Fq[u]/(u² − 2)."""
import hashlib
import json
from functools import reduce

from common_check import Q, ZERO, e_add, e_scale
from manifest import MANIFEST, ROOT, parse

PATH = "logup_lookup/lookup.json"
LOOKUP = "ProtogaLattice.Compression.Verifier.LookupTable."
THEOREMS = [LOOKUP + name for name in (
    "lookupCode_eq_some_iff", "batchInverse_eq", "tableInverses_isSome_iff",
    "inverseAt_eq_fromCode", "combineInverses_eq")]
CODE_BOUNDS = (3, 128, 384, 24576)
ACCEPT_BOUNDS = (3, 16, 128)
REJECT_BOUNDS = (3, 256, 24576)
LOOKUPS = 4
OUTSIDE = 2**16 - 1
LARGE = 0x9E3779B97F4A7C15


def check(ok, label):
    if not ok:
        raise ValueError(f"logup_lookup: {label}")


def keys(obj, names):
    check(type(obj) is dict and obj.keys() == set(names.split()), f"expected fields {names}")


def array(xs, length):
    check(type(xs) is list and len(xs) == length, f"expected {length} entries")
    return xs


def words(xs, length):
    check(all(type(x) is int and 0 <= x < Q for x in array(xs, length)), "noncanonical field word")
    return xs


def pairs(xs, length):
    return [tuple(words(x, 2)) for x in array(xs, length)]


def table_index(bound, x):
    """The index of the centred representative of `x` in [−bound, bound], or None."""
    centred = x - Q if 2 * x > Q else x
    return centred + bound if -bound <= centred <= bound else None


def code_inputs(bound):
    return [0, 1, bound - 1, bound, bound + 1, Q - bound - 1, Q - bound, Q - bound + 1, Q - 1, Q // 2]


def clear_taus(bound):
    return [bound + 1, Q - bound - 1, Q // 2, LARGE]


def check_code(case, bound, value):
    keys(case, "bound value code")
    check(words([case["bound"], case["value"]], 2) == [bound, value], "code input")
    code = case["code"]
    check(code is None or type(code) is int, "code type")
    check(code == table_index(bound, value), f"code of {value} at bound {bound}")
    check(code is None or code < OUTSIDE, "code reaches Rust's OUTSIDE")


def check_accept(case, bound):
    keys(case, "bound taus weights inverses outside combined")
    check(words([case["bound"]], 1) == [bound], "accept bound")
    size = 2 * bound + 1
    taus = words(case["taus"], LOOKUPS)
    check(taus == clear_taus(bound), "challenges next to the table")
    check(all(table_index(bound, tau) is None for tau in taus), "challenge in the table")
    weights = pairs(case["weights"], LOOKUPS)
    check(all(im != 0 for _, im in weights), "base-field weight")
    expected = [[pow((tau - (v - bound)) % Q, -1, Q) for v in range(size)] for tau in taus]
    inverses = [words(column, size) for column in array(case["inverses"], LOOKUPS)]
    check(inverses == expected, f"inverses at bound {bound}")
    check(words(case["outside"], LOOKUPS) == [0] * LOOKUPS, "inverse outside the table")
    columns = list(zip(expected, weights, strict=True))
    combined = [reduce(e_add, (e_scale(column[v], weight) for column, weight in columns), ZERO)
                for v in range(size)]
    check(pairs(case["combined"], size) == combined, f"combined inverses at bound {bound}")


def check_reject(case, bound, slot, pole):
    keys(case, "bound slot pole taus accepted")
    check(words([case["bound"], case["slot"], case["pole"]], 3) == [bound, slot, pole], "reject input")
    check(case["accepted"] is False, "pole accepted")
    taus = words(case["taus"], LOOKUPS)
    expected = clear_taus(bound)
    expected[slot] = pole
    check(taus == expected, "isolated pole")
    poles = [k for k, tau in enumerate(taus) if table_index(bound, tau) is not None]
    check(poles == [slot], f"pole of slot {slot} at bound {bound}")


def check_data(data):
    keys(data, "schema theorems code_cases accept_cases reject_cases")
    check(data["schema"] == "pgl-vectors/logup_lookup/v1", "schema")
    check(data["theorems"] == THEOREMS, "Lean theorems")
    code_cases = [(bound, value) for bound in CODE_BOUNDS for value in code_inputs(bound)]
    for case, inputs in zip(array(data["code_cases"], len(code_cases)), code_cases, strict=True):
        check_code(case, *inputs)
    for case, bound in zip(array(data["accept_cases"], len(ACCEPT_BOUNDS)), ACCEPT_BOUNDS, strict=True):
        check_accept(case, bound)
    reject_cases = [(bound, slot, pole) for bound in REJECT_BOUNDS for slot in range(LOOKUPS)
                    for pole in (Q - bound, 0, bound)]
    for case, inputs in zip(array(data["reject_cases"], len(reject_cases)), reject_cases, strict=True):
        check_reject(case, *inputs)
    return len(code_cases), len(ACCEPT_BOUNDS), len(reject_cases)


def main():
    raw = (ROOT / PATH).read_bytes()
    codes, tables, refusals = check_data(json.loads(raw))
    check(parse(MANIFEST.read_text()).get(PATH) == hashlib.sha256(raw).hexdigest(), "manifest pin")
    print(f"logup_lookup: {codes} codes, {tables} inverse tables, {refusals} pole refusals and manifest match")


if __name__ == "__main__":
    main()
