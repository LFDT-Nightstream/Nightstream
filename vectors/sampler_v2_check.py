#!/usr/bin/env python3
"""Recompute the bounded-nonce sampler vectors and each spectral CCS row."""

import json
import math
from pathlib import Path

from common_check import KIND_F, Q, challenge_c, duplex, tag

FILE = Path(__file__).with_name("sampler_v2") / "sampler.json"
DOMAIN = b"ProtogaLattice/v2/sampler/bounded_nonce"
TAG = tag(DOMAIN, [2], [("absorb", b"", 6), ("squeeze", b"", KIND_F, 5)])
COS = [round(2**15 * math.cos(math.pi * m / 64)) for m in range(128)]
SIN = [round(2**15 * math.sin(math.pi * m / 64)) for m in range(128)]
THRESHOLDS = {str(t): (t * 2**15 - 91)**2 for t in (21, 26, 27)}
PROFILES = {(27, 8), (21, 9)}
THEOREMS = [
    "ProtogaLattice.Exec." + name for name in (
        "Circuit.cosQ15_table_accurate", "Circuit.q15_no_wraparound_of_zmod",
        "Circuit.q15_threshold_certified", "Circuit.q15_threshold_complete",
        "Circuit.spectral32Rows_sound", "Circuit.spectral32Rows_complete",
        "Circuit.spectralBatch_fill", "Circuit.bounded_nonce_q15_rows",
        "Circuit.boundedNonceSeed_eval", "Circuit.fprime_challenge_bind_sound",
        "Circuit.fprime_challenge_bind_complete", "Circuit.v2SamplerT27B8_transition",
        "Circuit.v2SamplerT21B9_transition", "uniform_t27_nonce8_honest_failure_lt",
        "uniform_t26_nonce11_honest_failure_lt", "bounded_nonce_grinding_bits",
    )
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, field):
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"{field} differs from its recomputed value")


def draw(seed, nonce):
    require(len(seed) == 5 and all(type(x) is int and 0 <= x < Q for x in seed),
            "seed must contain five canonical field words")
    require(type(nonce) is int and 0 <= nonce < Q, "noncanonical nonce")
    sponge = duplex(TAG)
    sponge.absorb(seed + [nonce])
    words = sponge.squeeze(5)
    return words, challenge_c(words)


def evaluations(coeffs):
    def project(table, k):
        return sum(x * table[(2 * k + 1) * j % 128] for j, x in enumerate(coeffs))

    re = [project(COS, k) for k in range(32)]
    im = [project(SIN, k) for k in range(32)]
    return re, im, [x*x + y*y for x, y in zip(re, im)]


def witness(squares, bound):
    return [[(bound - sq) // 3**i % 3 for i in range(25)] for sq in squares]


def failing_rows(re, im, digits, bound):
    residuals = []
    for x, y, ds in zip(re, im, digits, strict=True):
        require(len(ds) == 25, "wrong number of ternary digits")
        u = x**2 % Q
        slack = sum(d * 3**i for i, d in enumerate(ds))
        residuals.extend([x*x - u, y*y - (bound - u - slack)])
        residuals.extend((d - 1)**7 - (d - 1) for d in ds)
    require(len(residuals) == 864, "wrong spectral row count")
    return [i for i, r in enumerate(residuals) if r % Q]


def check_violation(case, squares, bound):
    failures = [k for k, value in enumerate(squares) if value > bound]
    require(failures, "expected a Q15 violation")
    equal(case["root_index"], failures[0], "root_index")
    equal(case["eval32_sq"], squares[failures[0]], "failed squared evaluation")


def check_case(case, name=None):
    seed, n, t, b = (case[k] for k in ("seed_words", "nonce", "T", "b"))
    require(type(t) is int and type(b) is int and (t, b) in PROFILES, "unknown profile")
    words, coeffs = draw(seed, n)
    equal(case["seed_bytes_hex"], b"".join(x.to_bytes(8, "little") for x in seed).hex(),
          "seed_bytes_hex")
    equal(case["squeezed_words"], words, "squeezed_words")
    equal(case["coeffs"], coeffs, "coeffs")
    re, im, sq = evaluations(coeffs)
    bound = THRESHOLDS[str(t)]
    if name == "nonce_out_of_range":
        require((t, b, n) == (27, 8, 256), "expected the first out-of-range nonce")
    else:
        require(n < 2**b, "nonce outside its range")
    if name in ("high_norm_nonce_t21", "high_norm_nonce_t27"):
        require(name == f"high_norm_nonce_t{t}", "incorrect threshold for negative case")
        check_violation(case, sq, bound)
        if t == 21:
            require(max(sq) <= THRESHOLDS["27"], "expected acceptance at T = 27")
        return

    require(max(sq) <= bound, "unexpected Q15 violation")
    digits = witness(sq, bound)
    equal(failing_rows(re, im, digits, bound), [], "honest row failures")
    if name == "nonce_out_of_range":
        bits = [(n >> i) & 1 for i in range(b)]
        equal(case["nonce_bits"], bits, "range witness")
        residuals = [bit * (bit - 1) for bit in bits]
        residuals.append(n - sum(bit << i for i, bit in enumerate(bits)))
        failed = [i for i, value in enumerate(residuals) if value % Q]
        equal(failed, [8], "only nonce recomposition fails")
        equal(case["failed_range_rows"], failed, "range rows")
        equal(case["failed_spectral_rows"], failing_rows(re, im, digits, bound), "spectral rows")
    elif name is None:
        for prior in range(n):
            require(max(evaluations(draw(seed, prior)[1])[2]) > bound,
                    f"earlier nonce {prior} passes")
        for key, value in (("eval32_re", re), ("eval32_im", im), ("eval32_sq", sq),
                           ("max_eval32_sq", max(sq)), ("slack_digits_32", digits),
                           ("rows_hold", True)):
            equal(case[key], value, key)
    elif name == "transcript_seed_mismatch":
        require((t, b) == (27, 8), "expected the T=27, 8-bit nonce profile")
        altered = case["altered_seed_words"]
        new_words, new_coeffs = draw(altered, n)
        require(sum((a ^ b).bit_count() for a, b in zip(seed, altered)) == 1,
                "expected a single flipped seed bit")
        equal(case["recomputed_squeezed_words"], new_words, "altered draw")
        equal(case["recomputed_coeffs"], new_coeffs, "altered coefficients")
        require(words != new_words and coeffs != new_coeffs, "seed change did not alter draw")
        check_violation(case, evaluations(new_coeffs)[2], bound)
    elif name == "forged_q15_slack_row":
        k, i = case["root_index"], case["digit_index"]
        require(type(k) is int and 0 <= k < 32 and type(i) is int and 0 <= i < 25,
                "invalid slack digit location")
        equal(case["original_digit"], digits[k][i], "original slack digit")
        digits[k][i] = (digits[k][i] + 1) % 3
        equal(case["forged_digit"], digits[k][i], "forged slack digit")
        equal(case["row_index"], 27*k + 1, "slack equation index")
        equal(failing_rows(re, im, digits, bound), [case["row_index"]], "forged row failures")


def check(data):
    for key, value in (("schema", "pgl-vectors/sampler_v2/sampler/v1"), ("theorems", THEOREMS),
                       ("bounded_nonce_tag", TAG), ("cos_q15", COS), ("thresholds", THRESHOLDS),
                       ("slack_digits", 25), ("rows", 864)):
        equal(data[key], value, key)
    seen = set()
    for i, case in enumerate(data["accept_cases"]):
        try:
            check_case(case)
        except ValueError as error:
            raise ValueError(f"accept_cases[{i}] {error}") from error
        seen.add((case["T"], case["b"], tuple(case["seed_words"])))
    require(len(seen) >= 4 and {(t, b) for t, b, _ in seen} == PROFILES,
            "expected four distinct accepted inputs covering both profiles")
    names = {"high_norm_nonce_t27", "high_norm_nonce_t21", "nonce_out_of_range",
             "transcript_seed_mismatch", "forged_q15_slack_row"}
    for case in data["reject_cases"]:
        name = case["name"]
        require(name in names, f"unknown or duplicate rejection {name}")
        names.remove(name)
        try:
            check_case(case, name)
        except ValueError as error:
            raise ValueError(f"{name} {error}") from error
    require(not names, f"missing rejections {sorted(names)}")


if __name__ == "__main__":
    vectors = json.loads(FILE.read_text())
    check(vectors)
    print(f"sampler_v2 verified {len(vectors['accept_cases'])} accepted draws, "
          f"{len(vectors['reject_cases'])} rejections and 864 rows per witness")
