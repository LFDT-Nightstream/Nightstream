#!/usr/bin/env python3
"""refresh_certificate_costs.py -- the counts behind DR-041 (refresh certificate).

Every figure the record marks "computed" is asserted or printed here. The inputs are the measured
sizes of the two-slot step circuits at K = 9 (formal/ProtogaLattice/Claims/README.md, "Step
circuits at v1"), DR-026's Poseidon2 (width 16, rate 12, capacity 4, 150 S-boxes a call), v1's
step tree size and proof size (vectors/params/v1.json), the schedule of
formal/ProtogaLattice/Spec/Folding/TwoSlot/Schedule.lean, the Module-SIS model of msis_cost.py and
ePrint 2025/753: the query rule of Theorem 9.1, equation (13), t >= lambda / -log2(1 - delta), and
the verifier's operation count of Theorem 10.3.

The transcript and the proof follow the compiled step that Lean defines
(formal/ProtogaLattice/Spec/Accumulation/Hash/Compiled.lean): transcript_calls is
CompiledStep.transcriptCalls and verifier_calls is CompiledStep.verifyCalls
(Proofs/Accumulation/Hash/Compiled/QueryBound.lean). main() asserts the figures that
formal/tests/V1/AccumulationCompiledV1.lean and AccumulationStepError.lean prove at n = 2^25,
t = 132 and 17 public input elements. At any other row the same formulas are this script's
evaluation and no Lean theorem.

Two timings are inputs and not results: PERMUTATION_SECONDS and NTT_2_22_SECONDS. They come from a
single-thread C micro-benchmark that is not in this repository (three runs on an Apple M5 Max,
1.983 to 1.990 microseconds and 0.086 to 0.092 seconds). It timed a permutation of Poseidon2's
shape over q with random constants, and a radix-2 transform of 2^22 points over a 62-bit prime.
The prover section scales them. It measures no implementation of the certificate.

Run: python3 paper/checks/refresh_certificate_costs.py
"""
import json
import math
from fractions import Fraction
from pathlib import Path

from msis_cost import sis_l2, v1_instance

V1 = json.loads((Path(__file__).resolve().parents[2] / "vectors" / "params" / "v1.json").read_text())
Q = 2**64 - 59
RATE, DIGEST = 12, 4
ARITY = RATE // DIGEST
PER_CALL = 150
LIGHT, REFRESH = 118_864, 285_568
K = 9
CAP = 64
KEY_LOG2 = 19
LANES_PER_ELEMENT = 64
DIGITS = 41
INTERVAL = 65
PADDED_INSTANCES = 128
RATE_LOG2 = 4
EXTENSION_BYTES = 32
EXTENSION_DEGREE = 4
ARITHMETIC_GUESS = 90_000
COLUMNS_PER_PRODUCT = 4
PUBLIC_INPUT_ELEMENTS = 17
CCS_DEGREE = 7
ROWS_LOG2 = 25
CLAIMS_LOG2 = 7
OLD_ACCUMULATORS = 1
REFRESH_NODE_NORM = 18_465_792
PERMUTATION_SECONDS = 2.0e-6
NTT_2_22_SECONDS = 0.088
UNIQUE = (1 - 1 / 16) / 2
JOHNSON = 1 - 1 / 4 - 1 / 64


def factor(n):
    out, p = [], 2
    while p * p <= n and p < 10**6:
        while n % p == 0:
            out.append(p)
            n //= p
        p += 1
    return out + ([n] if n > 1 else [])


def sponge_calls(absorbed):
    """Calls of the duplex as a hash: one before each full block after the first, one to squeeze."""
    return max(0, (absorbed - 1) // RATE) + 1


def levels(leaves, arity=ARITY):
    return math.ceil(math.log(leaves, arity) - 1e-9)


def queries(bits, delta):
    return math.ceil(bits / -math.log2(1 - delta))


def columns_log2(columns):
    return math.ceil(math.log2(columns))


def code_log2(columns):
    return columns_log2(columns) + RATE_LOG2


def calls_per_query(code):
    """One opening of the interleaved tree of 65 witnesses and one of the old accumulator's."""
    return sponge_calls(INTERVAL) + sponge_calls(DIGEST) + 2 * levels(2**code)


def pair_calls(absorbed, squeezed):
    """Calls of one absorb followed by one squeeze (pairCalls)."""
    return (absorbed - 1) // RATE + (squeezed + RATE - 1) // RATE


def first_degree(code, rows_log2=ROWS_LOG2):
    """Degree of a round of the first sum-check (firstDegree)."""
    return 1 + max(code + 1, rows_log2 + CCS_DEGREE)


def evaluation_claims_log2(t):
    """rho, with 1 + s + t = 2^rho and s dummy claims."""
    return math.ceil(math.log2(1 + t))


def head_elements(rows_log2=ROWS_LOG2):
    """The first squeeze: 65 zero-check points of one coordinate a row variable, tau and omega."""
    return (INTERVAL * rows_log2 + CLAIMS_LOG2 + 1) * EXTENSION_DEGREE


def mid_elements(t):
    """The squeeze after the first sum-check: t positions and the rho coordinates of xi."""
    return t + evaluation_claims_log2(t) * EXTENSION_DEGREE


def transcript_calls(t, code, rows_log2=ROWS_LOG2, public=PUBLIC_INPUT_ELEMENTS):
    """CompiledStep.transcriptCalls: the head, the rounds of the first sum-check, the mid, and the
    rounds of the second sum-check, each an absorb and a squeeze."""
    claim = (code + 1 + rows_log2 + public + 1) * EXTENSION_DEGREE
    head_absorb = (INTERVAL * public + DIGEST + OLD_ACCUMULATORS * (DIGEST + claim)
                   + INTERVAL * EXTENSION_DEGREE)
    round_message = (first_degree(code, rows_log2) + 1) * EXTENSION_DEGREE
    return (pair_calls(head_absorb, head_elements(rows_log2))
            + CLAIMS_LOG2 * pair_calls(round_message, EXTENSION_DEGREE)
            + pair_calls(DIGEST + 2 * EXTENSION_DEGREE, mid_elements(t))
            + code * pair_calls(3 * EXTENSION_DEGREE, EXTENSION_DEGREE))


def verifier_calls(t, code, rows_log2=ROWS_LOG2):
    """CompiledStep.verifyCalls at one old accumulator."""
    return transcript_calls(t, code, rows_log2) + t * calls_per_query(code)


def certificate_points(cap, folds):
    """The folds at which each slot is refreshed, by Schedule.advance from base."""
    previous, depth, points = "light", {"light": 0, "refresh": 0}, {"light": [], "refresh": []}
    for fold in range(1, folds + 1):
        current = "light" if depth[previous] < cap else "refresh"
        if current == "refresh":
            points[previous].append(fold)
        depth[previous] = depth[previous] + 1 if current == "light" else 0
        previous = current
    return points


def proof_messages(code):
    """Elements of the challenge field in CompiledStep.Proof outside its openings, with eta and mu
    of the new accumulator: 65 targets, the rounds of both sum-checks, and nu_0."""
    return INTERVAL + CLAIMS_LOG2 * (first_degree(code) + 1) + 1 + 3 * code + 2


def verifier_products(instances, n_log2, rows_log2, t, s):
    """The verifier's field operations of 2025/753, Theorem 10.3, with the constant of its O() taken
    as 1 and kappa as the width of one public input."""
    return (instances * (n_log2 + rows_log2 + PUBLIC_INPUT_ELEMENTS + t)
            + math.log2(PADDED_INSTANCES) * CCS_DEGREE + (t + s) * n_log2)


def arithmetic_range(t, n_log2):
    """A low and a high count of the guessed arithmetic. Low: 66 instances and no dummy evaluation
    claims. High: 128 instances and 1 + s + t a power of two."""
    s_high = 2**evaluation_claims_log2(t) - 1 - t
    low = COLUMNS_PER_PRODUCT * verifier_products(INTERVAL + 1, n_log2, ROWS_LOG2, t, 0)
    high = COLUMNS_PER_PRODUCT * verifier_products(PADDED_INSTANCES, n_log2, ROWS_LOG2, t, s_high)
    return round(low), round(high)


def prover_calls(code):
    """Permutation calls to build the tree of the 65 fresh codewords and the tree of the new
    accumulator's codeword over the challenge field."""
    n = 2**code
    fresh = n * sponge_calls(INTERVAL) + n // 2
    accumulator = n * sponge_calls(DIGEST) + n // 2
    return fresh, accumulator


def proof_bytes(t, code):
    """The openings of one accumulation proof: 65 symbols and an old symbol a query, and two paths
    of two siblings a level."""
    return t * (INTERVAL * 8 + 2 * levels(2**code) * 2 * DIGEST * 8 + EXTENSION_BYTES)


def ntt_seconds(size_log2):
    return NTT_2_22_SECONDS * 2**(size_log2 - 22) * size_log2 / 22


def main():
    assert factor(Q - 1) == [2, 2, 11, 137, 547, 5594472617641]
    assert factor(Q + 1) == [2, 3, 7, 439208192231179799]
    print("2-adicity of q - 1: 2; of q^2 - 1: 3")

    assert sponge_calls(8) == 1 and sponge_calls(12) == 1 and sponge_calls(65) == 6
    column_room = 2**KEY_LOG2 * LANES_PER_ELEMENT // DIGITS
    assert column_room == 818_400
    print(f"field columns a key of 2^19 elements holds at 41 lanes a column: {column_room:,}")
    print(f"Poseidon2 calls that fit beside the refresh circuit: {(column_room - REFRESH) // PER_CALL:,}")

    print("\nA. hash the K children inside the circuit")
    assert 3**40 < Q < 3**41
    trits = K * 2**KEY_LOG2 * LANES_PER_ELEMENT
    packed = math.ceil(trits / 40)
    calls = math.ceil(packed / RATE)
    print(f"  {trits:,} digits, {packed:,} field elements at 40 digits each, "
          f"{calls:,} calls, {calls * PER_CALL:,} columns")
    assert calls * PER_CALL > 100 * column_room

    print("\nB. open every Ajtai witness of an interval by hash")
    digits = (INTERVAL - 1 + K) * 2**KEY_LOG2 * LANES_PER_ELEMENT
    elements = math.ceil(digits / 40)
    print(f"  {digits:,} ternary digits, {elements:,} field elements at 40 digits each, "
          f"{elements * 8 / 2**30:.2f} GiB; codeword {2 * elements * 8 / 2**30:.2f} GiB at rate 1/2, "
          f"{16 * elements * 8 / 2**30:.2f} GiB at rate 1/16")
    print(f"  at 8 bytes a digit and rate 1/2, as first priced: {2 * digits * 8 / 2**30:.1f} GiB")
    assert elements == 61_236_839

    print("\nRewinding")
    tree = math.log2(int(V1["knowledge_errors"]["step_tree_size"]))
    assert int(V1["knowledge_errors"]["step_tree_size"]) == 2**38 * 3 * 9**25
    print(f"  one step's tree (v1.json, /knowledge_errors/step_tree_size): 2^{tree:.2f} leaves")
    print(f"  two folds: 2^{2 * tree:.1f}; an interval of {INTERVAL} folds: 2^{INTERVAL * tree:,.0f}; "
          f"a cap of 8, 9 folds: 2^{9 * tree:,.0f}")
    assert 118.8 < tree < 118.9 and round(INTERVAL * tree) == 7_724

    print("\nSchedule (Schedule.advance at a cap of 64)")
    points = certificate_points(CAP, 2**20)
    light, refresh = points["light"], points["refresh"]
    assert light[0] == 65 and {b - a for a, b in zip(light, light[1:])} == {66, 67}
    assert refresh[0] == 4_290 and {b - a for a, b in zip(refresh, refresh[1:])} == {4_225}
    print(f"  light slot refreshed at fold {light[0]}, then every 66 or 67 folds; refresh slot at "
          f"fold {refresh[0]}, then every 4,225")
    certificates = {}
    for folds_log2 in (20, 30):
        n = 2**folds_log2
        count = n // 66 + n // 4_225 + 2
        certificates[folds_log2] = count
        print(f"  2^{folds_log2} folds: at most {count:,} certificates, 2^{math.log2(count):.2f}; "
              f"a certificate at 120 bits leaves {120 - math.log2(count):.1f} bits under the union")
    assert len(light) + len(refresh) + 2 <= certificates[20]
    assert (len(light), len(refresh)) == (15_883, 248)
    union = {}
    for folds_log2, count in certificates.items():
        bits = 120 + math.ceil(math.log2(count))
        union[folds_log2] = (bits, queries(bits, UNIQUE))
        print(f"  120 bits under the union at 2^{folds_log2} folds: lambda = {bits}, "
              f"t = {union[folds_log2][1]}")
    assert union == {20: (134, 147), 30: (144, 158)}

    print("\nThe compiled step as Lean defines it, at n = 2^25, t = 132, 17 public input elements")
    n, k = 2**25, 2**21
    distance = n - k + 1
    radius = (distance - 1) // 2
    miss = Fraction(n - radius - 1, n)
    assert radius == 15_728_640 and 2 * radius < distance <= 2 * (radius + 1)
    assert miss**132 <= Fraction(1, 2**120) < miss**131
    third = Fraction(n - (distance - 1) // 3 - 1, n)
    assert third**222 <= Fraction(1, 2**120) < third**221
    mid_density = miss**132 * (1 + Fraction(n, Q))**132 + Fraction(8, Q**4)
    assert Fraction(1, 2**121) < mid_density < Fraction(3, 4 * 2**120)
    t = queries(120, UNIQUE)
    rho = evaluation_claims_log2(t)
    assert (t, rho, 2**rho - 1 - t) == (132, 8, 123)
    assert levels(n) == 16 and 3**16 >= n > 3**15
    assert first_degree(25) == 33 and first_degree(25, 21) == 29
    head, mid = head_elements(), mid_elements(t)
    assert (head, math.ceil(head / RATE), mid, math.ceil(mid / RATE)) == (6_532, 545, 164, 14)
    assert all(transcript_calls(t, 25, public=kappa) + t * calls_per_query(25)
               == (69 * kappa + 475) // 12 + 5_816 for kappa in range(1, 200))
    assert transcript_calls(t, 25) == 805 and verifier_calls(t, 25) == 5_953
    print(f"  radius {radius:,}; t = {t} is the least t with ((n - e - 1) / n)^t <= 2^-120; "
          f"s = {2**rho - 1 - t} dummy claims, rho = {rho}")
    print(f"  trees of arity {ARITY} and height {levels(n)}; first sum-check rounds of degree "
          f"{first_degree(25)}")
    print(f"  first squeeze {head:,} field elements over {math.ceil(head / RATE)} blocks, mid squeeze "
          f"{mid} over {math.ceil(mid / RATE)}")
    print(f"  verifier: {transcript_calls(t, 25)} transcript calls and {t} * {calls_per_query(25)} "
          f"path calls, {verifier_calls(t, 25):,} together")
    print(f"  at 2^26 equations instead of 2^25: {verifier_calls(t, 25, 26):,} calls, rounds of "
          f"degree {first_degree(25, 26)}")

    print("\nWork over advantage: at most N * 2^-120 a certificate for N <= 2^80 queries "
          "(Lean, v1CountError_le_work)")
    for queries_log2 in (56, 64, 80):
        run = ", ".join(f"2^{queries_log2 - 120 + math.log2(count):.1f} over 2^{folds_log2} folds"
                        for folds_log2, count in certificates.items())
        print(f"  N = 2^{queries_log2}: 2^{queries_log2 - 120} a certificate; by the union, {run}")

    print("\nR. verify the accumulation in the refresh circuit (ePrint 2025/753)")
    rows = [("unique decoding, rate 1/16", 120, UNIQUE, 4),
            ("unique decoding, rate 1/16", 100, UNIQUE, 4),
            ("unique decoding, rate 1/4", 120, (1 - 1 / 4) / 2, 2),
            ("Johnson radius less 1/64, rate 1/16", 120, JOHNSON, 4),
            ("unique decoding, rate 1/16, union at 2^20 folds", 134, UNIQUE, 4),
            ("unique decoding, rate 1/16, union at 2^30 folds", 144, UNIQUE, 4)]
    totals = {}
    for name, bits, delta, rate_log2 in rows:
        t = queries(bits, delta)
        code = 24
        for _ in range(4):
            calls = verifier_calls(t, code)
            total = REFRESH + calls * PER_CALL + ARITHMETIC_GUESS
            code = columns_log2(total) + rate_log2
        assert calls == verifier_calls(t, code)
        totals[name, bits] = total
        fits = "fits 2^19 elements" if total <= column_room else "needs 2^20 elements"
        low_columns, high_columns = arithmetic_range(t, code)
        low = REFRESH + calls * PER_CALL + low_columns
        high = REFRESH + calls * PER_CALL + high_columns
        print(f"  {name}, {bits} bits: t = {t}, code 2^{code}, {calls_per_query(code)} calls a query, "
              f"{transcript_calls(t, code)} transcript calls, {calls:,} calls, "
              f"{calls * PER_CALL:,} columns, circuit about {total:,} columns, "
              f"exponent {columns_log2(total)}, {fits}")
        print(f"    arithmetic {low_columns:,} to {high_columns:,} columns at constant 1 against "
              f"the guess of {ARITHMETIC_GUESS:,}; circuit {low:,} to {high:,}; at constant 2, up "
              f"to {high + high_columns:,}")
    assert queries(120, JOHNSON) == 63
    assert queries(100, UNIQUE) == 110 and queries(120, (1 - 1 / 4) / 2) == 177
    johnson = totals["Johnson radius less 1/64, rate 1/16", 120]
    ceiling = column_room - REFRESH - verifier_calls(63, 24) * PER_CALL
    low_columns, _ = arithmetic_range(63, 24)
    print(f"  the Johnson row is {johnson - column_room:,} columns over the limit of {column_room:,}; "
          f"it fits only while the arithmetic stays under {ceiling:,} columns, against the low "
          f"count of {low_columns:,} at constant 1 and the guess of {ARITHMETIC_GUESS:,}")
    assert johnson - column_room == 45_418 and low_columns < ceiling < ARITHMETIC_GUESS
    assert evaluation_claims_log2(63) == 6

    print("\nCommitted codewords, trees and accumulated witnesses, by variant")
    proved = totals["unique decoding, rate 1/16", 120]
    slots = [("L and R, light slot", LIGHT),
             ("L, refresh slot", REFRESH),
             ("R at the Johnson row, refresh slot", johnson),
             ("R at 120 bits proved, refresh slot", proved)]
    sizes = {}
    for name, columns in slots:
        code = code_log2(columns)
        fresh, accumulator = prover_calls(code)
        sizes[name] = (code, fresh + accumulator)
        print(f"  {name}: {columns:,} columns pad to 2^{columns_log2(columns)}, {INTERVAL} codewords "
              f"of 2^{code}, {INTERVAL * 2**code * 8 / 2**30:.2f} GiB; tree of the fresh codewords "
              f"{fresh:,} calls, tree of the new accumulator {accumulator:,}, together "
              f"{fresh + accumulator:,}; accumulated witness over F_q^4 "
              f"{2**columns_log2(columns) * EXTENSION_BYTES / 2**20:.0f} MiB")
    assert [sizes[name][0] for name, _ in slots] == [21, 23, 24, 25]

    print("\nL. the accumulation proofs go to the final verifier")
    v1_proof = int(V1["sizes"]["proof_bytes"])
    assert v1_proof == 5_952
    for bits, t in [(120, 132), union[20], union[30]]:
        light_proof, refresh_proof = proof_bytes(t, 21), proof_bytes(t, 23)
        print(f"  lambda = {bits}, t = {t}: {light_proof:,} bytes a light-slot certificate, "
              f"{light_proof / INTERVAL / 1e3:.2f} kB a step, {light_proof / INTERVAL / v1_proof:.2f} "
              f"of v1's step proof of {v1_proof:,} bytes; {refresh_proof:,} bytes a refresh-slot "
              f"certificate")
    assert proof_bytes(132, 21) == 309_408 and proof_bytes(147, 21) == 344_568
    messages = proof_messages(21)
    print(f"  messages outside the openings, not counted above: {messages} elements of F_q^4 a "
          f"light-slot certificate, {messages * EXTENSION_BYTES / 1e3:.1f} kB")
    bits, t = union[20]
    run = len(light) * proof_bytes(t, 21) + len(refresh) * proof_bytes(t, 23)
    check = (len(light) * verifier_calls(t, 21) + len(refresh) * verifier_calls(t, 23))
    decider = sum(prover_calls(code)[1] for code in (21, 23))
    print(f"  a run of 2^20 folds at t = {t}: {len(light):,} and {len(refresh):,} certificates, "
          f"{run / 1e9:.2f} GB of openings; the final verifier makes {check:,} calls on them and "
          f"{decider:,} in the decider's two trees")

    print("\nField size (2025/753, equation (12), unique decoding): |F| >= 2^lambda * l * n / 2")
    assert 2**math.ceil(math.log2(INTERVAL + 1)) == PADDED_INSTANCES
    for name, field_bits in [("F_q^2", 128), ("F_q^4", 256)]:
        print(f"  {name}: lambda <= {field_bits - math.log2(PADDED_INSTANCES * 2**25 / 2):.0f} with "
              f"{INTERVAL + 1} instances padded to {PADDED_INSTANCES} and n = 2^25")

    print("\nModule-SIS at the refresh node's norm, rank 17 (msis_cost.sis_l2)")
    model_bits = {}
    for key_log2 in (19, 20):
        r = sis_l2(*v1_instance(17, REFRESH_NODE_NORM, 2**key_log2))
        assert r["applies"]
        model_bits[key_log2] = {model: float(b) for model, b in r["bits"].items()}
        print(f"  key 2^{key_log2}: " + ", ".join(f"{m} {b:.2f}" for m, b in model_bits[key_log2].items()))
    lost = {m: model_bits[19][m] - model_bits[20][m] for m in model_bits[19]}
    print("  lost by doubling the key: " + ", ".join(f"{m} {b:.2f}" for m, b in lost.items()))
    assert all(5.0 < b < 5.6 for b in lost.values()) and min(model_bits[20].values()) > 130

    print("\nProver, single thread, scaled from the micro-benchmark and not measured on an implementation")
    for name, _ in slots:
        code, calls = sizes[name]
        hashing = calls * PERMUTATION_SECONDS
        encoding = INTERVAL * 6 * ntt_seconds(code + 1)
        print(f"  {name}: hashing {hashing:,.0f} s, encoding {encoding:,.0f} s at six transforms of "
              f"2^{code + 1} a codeword, together {hashing + encoding:,.0f} s a certificate")
    code, calls = sizes["L and R, light slot"]
    amortized = (calls * PERMUTATION_SECONDS + INTERVAL * 6 * ntt_seconds(code + 1)) / 66
    print(f"  light slot, a fold: {amortized:.2f} s")
    print(f"  final verifier of L at 2^20 folds: {(check + decider) * PERMUTATION_SECONDS:,.0f} s of hashing")


if __name__ == "__main__":
    main()
