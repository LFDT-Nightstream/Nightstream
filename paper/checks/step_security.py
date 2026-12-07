"""DR-019, DR-026, DR-030 and DR-033: the security numbers of v1's step on the lane cube at the row
a*b - c + s^7 = 0 (degree 7), at v1's key of 2^19 ring elements, the size Lean emits its package at.

DR-012's target is 120 bits: every knowledge error of the step at most 2^-120, and Module-SIS at
2^120 or more in DR-012's convention at the largest bound. The script chooses no parameter. It
prints v1's numbers and asserts each.

* The knowledge error `Er` comes from `v1_security.py`'s `step`, which derives the step's rounds
  as Lean's `laneRoundList` lists them. The binding route's threshold is Lean's
  `v1BindThreshold` at the step's units, `U/q^2 + 23/5^64 + 2^-121` (`Params.bindStepError`).
* The units are Lean's `laneUnits` (`formal/ProtogaLattice/Proofs/Folding/Lane/Count.lean`) and
  `l2 = 3` for lambda, the round's message `mergedKh` and the proof's length `stackProofLen` at
  `kl = kh` (`formal/ProtogaLattice/Implementation/Folding/Stack/Computation/Step.lean`, the proof of
  `formal/ProtogaLattice/Implementation/Folding/Lane/Computation/Step.lean`), transcribed. Lean's `V1LaneKnowledgeErrors`
  gives 236 units at 2^19, asserted below. A ring element of X^64 + 1 is 512 bytes, so the proof
  is 5,952 bytes at 2^19 (Lean `V1LaneProofLen`).
* Module-SIS is `msis_cost.py`'s cost at kappa = 17 (DR-030) and the largest bound, the light
  chain's 16,777,216 (`V1LaneFoldChain`), at v1's key width m = 2^19, where the lattice estimator
  ran too (`v1_security.py`).

Run: `python3 paper/checks/step_security.py`. It prints the table and exits 0 when every assertion
holds.
"""
from decimal import Decimal
from fractions import Fraction

from msis_cost import CHAIN, sis_l2
from v1_security import BIND_C, DEG, LZ, N, Q, S, bits, clog2, step

LO, B, NU, KAPPA = 6, 2, 2, 17
READS, LAM = S + 2, clog2(S + 2)        # the readings of each instance, and lambda's coordinates
T = clog2(NU)                           # the stacked rows, nu <= 2^t
CAP = 121 * 2**121                      # the binding route's search cap (Lean's Params.Binding)
KH = max(2 * B, DEG + 1)                # Lean's mergedKh B DEG, the elements of E in every round


def units(l1):
    """Lean's laneUnits LO l1 B DEG, and LAM for lambda: gamma's 2, alpha's LO + l1, beta_lo's LO,
    and KH a round over the LO + l1 rounds."""
    return 2 + (LO + l1) + LO + KH * (LO + l1) + LAM


def proof_len(l1):
    """Lean's stackProofLen (N / 2) LO l1 KH KH READS T, in bytes: 16 an element of E and 8 N a
    ring element. The rounds, each instance's READS values over E, one claim of NU ring elements
    per instance, and F's T ring elements."""
    ring = 8 * N
    return (LO + l1) * KH * 16 + 2 * READS * 16 + 2 * NU * ring + T * ring


def numbers(l1):
    _, _, er, rounds = step(l1, S, DEG, NU, -2, 2)
    assert sum(Fraction(arity - 1, size) for arity, size in rounds) == \
        Fraction(units(l1), Q**NU) + Fraction(2 * (NU - 1) + T + 1, 5**N)
    threshold = Fraction(units(l1), Q**NU) + Fraction(BIND_C, 5**N) + Fraction(1, 2**121)
    return units(l1), er, threshold, proof_len(l1)


def main():
    assert (READS, LAM, T, KH) == (6, 3, 1, 8)
    print("size   units   Er          threshold   kh   proof bytes   MSIS bits (kappa 17)")
    u, er, threshold, length = numbers(LZ)
    assert u <= 255 and bits(er) >= 120          # the binding route's budget, DR-012's target
    m = 2**LZ * N
    msis = float(sis_l2(KAPPA * N, Q, m, Decimal(CHAIN) * Decimal(m).sqrt())["bits"]["default"])
    assert msis >= 120
    print(f"2^{LZ}   {u:>5}   2^-{bits(er):.2f}   2^-{bits(threshold):.2f}   {KH:>2}   {length:>11}   {msis:.1f}")
    assert (LZ, u, length, round(bits(er), 2), round(msis, 2)) == (19, 236, 5952, 120.12, 177.4)
    # The binding route at 236 units: the threshold is between 2^-120 and 3/2^121, and the
    # extractor's expected calls, 2 + threshold * cap, are below 365 (Lean `V1LaneBindArithmetic`).
    calls = 2 + threshold * CAP
    assert Fraction(1, 2**120) < threshold < Fraction(3, 2**121) and 346 < calls < 347
    print(f"binding route at {u} units: threshold 2^-{bits(threshold):.2f} < 3/2^121, "
          f"expected calls {float(calls):.2f}")


if __name__ == "__main__":
    main()
