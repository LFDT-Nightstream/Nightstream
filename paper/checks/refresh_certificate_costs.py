#!/usr/bin/env python3
"""refresh_certificate_costs.py -- the counts behind DR-041 (refresh certificate).

Every figure the record marks "computed" is asserted or printed here. The inputs are the measured
sizes of the two-slot step circuits at K = 9 (formal/ProtogaLattice/Claims/README.md, "Step
circuits at v1"), DR-026's Poseidon2 (width 16, rate 12, capacity 4, 150 S-boxes a call) and the
query rule of ePrint 2025/753, Theorem 9.1, equation (13): t >= lambda / -log2(1 - delta).

Run: python3 paper/checks/refresh_certificate_costs.py
"""
import math

Q = 2**64 - 59
RATE, DIGEST = 12, 4
PER_CALL = 150
LIGHT, REFRESH = 118_864, 285_568
K = 9
LANES = 2**19 * 64
DIGITS = 41
INTERVAL = 65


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


def levels(leaves, arity):
    return math.ceil(math.log(leaves, arity) - 1e-9)


def queries(bits, delta):
    return math.ceil(bits / -math.log2(1 - delta))


def verifier_calls(t, code_log2, arity=RATE // DIGEST, transcript=170):
    """Permutation calls of one accumulation check: t openings of the interleaved commitment to
    65 witnesses and t openings of the old accumulator, plus the transcript (an estimate)."""
    path = levels(2**code_log2, arity)
    fresh = sponge_calls(INTERVAL) + path
    old = sponge_calls(DIGEST) + path
    return t * (fresh + old) + transcript, fresh + old


def main():
    assert factor(Q - 1) == [2, 2, 11, 137, 547, 5594472617641]
    assert factor(Q + 1) == [2, 3, 7, 439208192231179799]
    print("2-adicity of q - 1: 2; of q^2 - 1: 3")

    assert sponge_calls(8) == 1 and sponge_calls(12) == 1 and sponge_calls(65) == 6
    column_room = LANES // DIGITS
    assert column_room == 818_400
    print(f"field columns a key of 2^19 elements holds at 41 lanes a column: {column_room:,}")
    print(f"Poseidon2 calls that fit beside the refresh circuit: {(column_room - REFRESH) // PER_CALL:,}")

    print("\nA. hash the K children inside the circuit")
    trits = K * 2**19 * 64
    packed = math.ceil(trits / 40)
    calls = math.ceil(packed / RATE)
    print(f"  {trits:,} digits, {packed:,} field elements at 40 digits each, "
          f"{calls:,} calls, {calls * PER_CALL:,} columns")
    assert calls * PER_CALL > 100 * column_room

    print("\nB. open every Ajtai witness of an interval by hash")
    small = (INTERVAL - 1 + K) * 2**25
    print(f"  {small:,} coefficients; at rate 1/2 the codeword is {2 * small * 8 / 2**30:.1f} GiB")

    print("\nRewinding 65 folds between two certificates: 2^65 runs of the prover")

    print("\nC. accumulate the interval's step witnesses (ePrint 2025/753)")
    rows = [("unique decoding, rate 1/16", 120, (1 - 1 / 16) / 2, 24),
            ("unique decoding, rate 1/16", 100, (1 - 1 / 16) / 2, 24),
            ("unique decoding, rate 1/4", 120, (1 - 1 / 4) / 2, 22),
            ("Johnson radius less 1/64, rate 1/16", 120, 1 - 1 / 4 - 1 / 64, 24)]
    arithmetic = 90_000
    for name, bits, delta, code in rows:
        t = queries(bits, delta)
        calls, each = verifier_calls(t, code)
        total = REFRESH + calls * PER_CALL + arithmetic
        fits = "fits 2^19 elements" if total <= column_room else "needs 2^20 elements"
        print(f"  {name}, {bits} bits: t = {t}, {each} calls a query, {calls:,} calls, "
              f"{calls * PER_CALL:,} columns, circuit about {total:,} columns, "
              f"exponent {math.ceil(math.log2(total))}, {fits}")
    t = queries(120, (1 - 1 / 16) / 2)
    assert t == 132 and verifier_calls(t, 24)[0] == 5_318
    assert queries(120, 1 - 1 / 4 - 1 / 64) == 63

    print("\nProver, one certificate")
    for name, k_log2, rate_log2 in [("light slot", 17, 4), ("refresh slot", 20, 4)]:
        n = 2**(k_log2 + rate_log2)
        hashes = n * sponge_calls(INTERVAL) + n // 2
        print(f"  {name}: {INTERVAL} codewords of 2^{k_log2 + rate_log2}, "
              f"{INTERVAL * n * 8 / 2**30:.2f} GiB, {hashes:,} calls")

    path = levels(2**24, 3)
    proof = t * (INTERVAL * 8 + 2 * path * 2 * DIGEST * 8 + 4 * 8)
    print(f"\nOne accumulation proof outside the circuit: about {proof / 1e6:.2f} MB, "
          f"{proof / INTERVAL / 1e3:.1f} kB a step")
    print(f"Accumulated witness of the refresh slot at 2^20 columns over F_q^4: {2**20 * 32 / 2**20:.0f} MiB")

    print("\nField size (2025/753, equation (12), unique decoding): |F| >= 2^lambda * l * n / 2")
    for name, bits in [("F_q^2", 128), ("F_q^4", 256)]:
        print(f"  {name}: lambda <= {bits - math.log2(128 * 2**24 / 2):.0f}")


if __name__ == "__main__":
    main()
