#!/usr/bin/env python3
"""Check key28 codec, transcript domains, NC evaluations and rejection fixtures."""

import json
from math import prod
from pathlib import Path

import lane_fs_check as lane
from common_check import Q
from sampler_v2_check import THRESHOLDS, draw, equal, evaluations, require


def encode(x):
    n = x if x <= Q // 2 else x - Q
    digits = []
    for _ in range(23):
        n, d = divmod(n + 3, 7)
        digits.append(d - 3)
    value = sum(d * 7**i for i, d in enumerate(digits)) % Q
    require(n == 0 and value == x, "radix-7 round trip")
    return {"value": x, "digits": digits, "decoded": value}


def nc(w):
    return {"w": w, "evaluation": prod(w - i for i in range(-3, 4)) % Q}


def profile(log_m=18, bound=3, rank=16, op=27):
    z = lane.Sizes(log_m, 17, 4, 7, bound + 1, rank, 4)
    z.words = [Q, 64, rank, 2**log_m, 8, 1, 1, 2, 64, bound, 2, op]
    return z


def tags(z):
    step, acc = lane.tags(z)
    return {"words": z.words, "log_m": z.ell1, "step_tag": step, "acc_tag": acc}


def check():
    values = [0, 1, Q - 1, Q // 2, Q - Q // 2, 3, Q - 3, 1234567890123456789]
    cases = [nc(w) for w in range(-4, 5)]
    equal([c["evaluation"] for c in cases], [Q - 5040] + [0] * 7 + [5040], "NC roots")
    profiles = {"key28": tags(profile()), "v1": tags(profile(19, 1, 17, 128)), "toy": tags(profile(2))}
    ternary = tags(profile(bound=1))
    for key in ("step_tag", "acc_tag"):
        require(len({tuple(p[key]) for p in [*profiles.values(), ternary]}) == 4, key)
    seed = [0] * 5
    squares = evaluations(draw(seed, 1)[1])[2]
    k = next(i for i, sq in enumerate(squares) if sq > THRESHOLDS["27"])
    expected = {
        "schema": "pgl-vectors/lane_fs_key28/radix7_step/v1",
        "radix7_encode_cases": [encode(v) for v in values],
        "nc_poly_cases": cases, "step_tags": profiles,
        "reject_cases": [
            {"name": "digit_plus4_rejected", **nc(4)},
            {"name": "digit_minus4_rejected", **nc(-4)},
            {"name": "bad_kappa_in_acc", "expected": 16, "actual": 17},
            {"name": "forged_q15_challenge", "seed": seed, "nonce": 1, "root": k, "square": squares[k]},
            {"name": "wrong_radix_profile", "profile": ternary},
        ],
    }
    file = Path(__file__).with_name("lane_fs_key28") / "radix7_step.json"
    equal(json.loads(file.read_text()), expected, file.name)
    print("key28 codec, NC roots, transcript tags and five rejection cases verified")


if __name__ == "__main__":
    check()
