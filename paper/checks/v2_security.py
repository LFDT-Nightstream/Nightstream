#!/usr/bin/env python3
"""Check the supplied key28 limits and interactive uniform-box round schedule."""

import json
from fractions import Fraction
from math import isqrt, prod
from pathlib import Path

from msis_cost import sis_l2

Q = 2**64 - 59
N, M, KAPPA, T, L = 64, 2**18, 16, 27, 64
# Largest 10^8-rounded L2 norm threshold clearing 128 bits ADPS16 quantum for (kappa=16, N=64, m=2^18, q=2^64-59).
CEILING = 83_800_000_000
CEILING_STEP = 100_000_000

# Coarse whole-witness L2 bound from V2Key28LaneBindKnowledge:
# coefficient L_inf bound 6 * 128 * 24576 = 18,874,368 multiplied by sqrt(64 * 2^18) = 4096.
BIND_L2_BOUND = 6 * 128 * 24576 * 4096

PINNED_ESTIMATES = {
    "radix7_key28": dict(beta=571, d=3832, adps16_quantum=151.31, adps16_classical=166.73, default=192.15),
    "ternary_key28": dict(beta=650, d=4018, adps16_quantum=172.25, adps16_classical=189.80, default=214.24),
}

PINNED_BIND_ESTIMATE = dict(beta=488, d=3623, adps16_quantum=129.32, adps16_classical=142.50, default=168.97)


def instance(bound):
    scale = isqrt(M * N)
    leaf = scale * L * N * 2 * bound
    fresh = scale * bound
    beta = 6 * T * (leaf + L * T * fresh)
    if scale**2 != M * N or beta >= CEILING:
        raise ValueError("whole-witness bound exceeds the supplied profile limit")
    return {k: str(v) for k, v in dict(kappa=KAPPA, m=M, N=N, q=Q, beta=beta).items()}


def expected():
    b = 4
    radix = 2 * b - 1
    digits = 0
    while radix**digits < Q:
        digits += 1
    gamma = L * N * 2 * (b - 1)
    table = 2 * gamma + 1
    lo, hi = N.bit_length() - 1, M.bit_length() - 1
    rounds = lo + hi
    degree, matrices, nu = 7, 4, 2
    reads = matrices + 2
    lam = (reads - 1).bit_length()
    fold = (nu - 1).bit_length()
    kh = max(2 * b, degree + 1)
    arities = [2] * (rounds + lo) + [3] + [kh + 1] * rounds + [2] * lam
    grid = [(a, Q**nu) for a in arities] + [(a, 5**N) for a in (nu, nu, fold + 1, 2)]
    error = 1 - prod(Fraction(d - a + 1, d) for a, d in grid)
    claims = 2 * L
    span = rounds + (claims - 1).bit_length()
    compression = claims * Fraction(N * M + table, Q)**4 + Fraction(
        claims - 1 + KAPPA + 1 + matrices + N - 1 + 2 + span + 3 + 2 + 2, Q**nu)
    if max(error, compression) >= Fraction(1, 2**120) or table >= 2**16:
        raise ValueError("error or lookup table exceeds the profile budget")
    proof = nu * (rounds * kh + 2 * reads) + (2 * nu + fold) * N
    acc = (KAPPA + nu + fold + 2) * N + nu * (rounds + lam + 1 + matrices * N)
    return {
        "schema": "pgl-vectors/params/v2_key28/v1",
        "words": list(map(str, [Q, N, KAPPA, M, matrices * nu, 1, 1, nu, L, b - 1, 2, T])),
        "radix": radix, "field_digits": digits, "nc_b": b, "gamma_inf": gamma,
        "T_op": T, "nonce_bits": 8, "adps16_ceiling": str(CEILING),
        "msis": {"radix7_key28": instance(b - 1), "ternary_key28": instance(1)},
        "knowledge_errors": {"step": str(error), "step_tree_size": str(prod(a for a, _ in grid))},
        "compress_error_128_ok": True,
        "sizes": {"proof_bytes": str(8 * proof), "acc_elems": str(acc)},
        "theorems": ["ProtogaLattice.Params.v2Key28_parameters",
                     "ProtogaLattice.Params.v2Key28_step_knowledgeError_lt",
                     "ProtogaLattice.Params.v2Key28_bounds_below_ceiling",
                     "ProtogaLattice.Exec.Compress.Lane.v2Key28_compress_error_128"],
    }


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[2] / "vectors/params/v2_key28.json"
    actual = json.loads(path.read_text())
    if json.dumps(actual, sort_keys=True) != json.dumps(expected(), sort_keys=True):
        raise ValueError(f"{path.name} differs from the independently computed profile")
    # Verify provenance of CEILING: largest 10^8-rounded L2 bound achieving >= 128 bits ADPS16 quantum.
    at_ceil = sis_l2(KAPPA * N, Q, M * N, CEILING)
    above_ceil = sis_l2(KAPPA * N, Q, M * N, CEILING + CEILING_STEP)
    assert at_ceil["applies"] and at_ceil["beta"] == 484 and float(at_ceil["bits"]["adps16_quantum"]) >= 128.0, at_ceil
    assert above_ceil["applies"] and above_ceil["beta"] == 483 and float(above_ceil["bits"]["adps16_quantum"]) < 128.0, above_ceil
    for name, inst in actual["msis"].items():
        n = int(inst["kappa"]) * int(inst["N"])
        m_cols = int(inst["m"]) * int(inst["N"])
        q = int(inst["q"])
        beta_2 = int(inst["beta"])
        est = sis_l2(n, q, m_cols, beta_2)
        assert est["applies"] and est["bits"] is not None, f"{name}: SIS estimate did not apply"
        q_bits = round(float(est["bits"]["adps16_quantum"]), 2)
        c_bits = round(float(est["bits"]["adps16_classical"]), 2)
        m_bits = round(float(est["bits"]["default"]), 2)
        assert q_bits >= 128.0, f"{name}: ADPS16 quantum {q_bits:.2f} < 128"
        pinned = PINNED_ESTIMATES[name]
        assert (est["beta"], est["d"], q_bits, c_bits, m_bits) == (
            pinned["beta"], pinned["d"], pinned["adps16_quantum"], pinned["adps16_classical"], pinned["default"]
        ), f"{name}: estimate changed from pinned {pinned}: {(est['beta'], est['d'], q_bits, c_bits, m_bits)}"
        print(f"{name}: beta_bkz={est['beta']}, d={est['d']}, "
              f"ADPS16 quantum={q_bits:.2f} bits, classical={c_bits:.2f} bits, MATZOV={m_bits:.2f} bits")
    bind_est = sis_l2(KAPPA * N, Q, M * N, BIND_L2_BOUND)
    assert bind_est["applies"] and BIND_L2_BOUND < CEILING, bind_est
    bq = round(float(bind_est["bits"]["adps16_quantum"]), 2)
    bc = round(float(bind_est["bits"]["adps16_classical"]), 2)
    bm = round(float(bind_est["bits"]["default"]), 2)
    assert (bind_est["beta"], bind_est["d"], bq, bc, bm) == (
        PINNED_BIND_ESTIMATE["beta"], PINNED_BIND_ESTIMATE["d"],
        PINNED_BIND_ESTIMATE["adps16_quantum"], PINNED_BIND_ESTIMATE["adps16_classical"],
        PINNED_BIND_ESTIMATE["default"],
    ), f"binding-route estimate changed: {(bind_est['beta'], bind_est['d'], bq, bc, bm)}"
    print(f"radix7_key28_bind_T128: beta_bkz={bind_est['beta']}, d={bind_est['d']}, "
          f"ADPS16 quantum={bq:.2f} bits, classical={bc:.2f} bits, MATZOV={bm:.2f} bits")
    print("key28 parameters, 128-bit ceiling threshold, sizes, uniform-box step, compression and pinned MSIS estimates verified")
