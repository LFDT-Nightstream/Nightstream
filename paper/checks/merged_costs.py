"""v1's step, DR-030's step on the lane cube on DR-015's merged sum-check: its costs and errors at
v1's ring X^64 + 1.

Plain Python, standard library only. The script prices v1's step and nothing else, at v1's CCS of
degree 7 with 4 matrices (DR-026) whose 2^25 rows are the lanes of a key of 2^19 ring elements
(DR-030, DR-033 item 5), so a figure that drifts exits nonzero.

The cost model is `recursion_costs.py`'s: DR-008's duplex counts the permutations of the step's
transcript pattern after the statement, the accumulator is hashed twice per step, a product of two
ring elements costs 2N - 1 R1CS constraints and a product in E costs 3. The knowledge error is
AFK22's Er, `v1_security.er`, over the step's rounds in transcript order, each an arity and a
challenge space: E = F_q[u]/(u^2 - 2), |E| = q^2, or C = [-B_C, B_C]^N. The binding route's error is
Lean's `bindStepError` at the step's units over E, U/|E| + 23/|C|, which bounds the step's count
(nu + t)/|C| + U/|E|, and its threshold adds 2^-121. MSIS is costed by `msis_cost.sis_l2`. v1's ring
is X^64 + 1 over q = 2^64 - 59 (DR-022: N = 64, C = [-2, 2]^64, T = 128; DR-030: kappa = 17).

v1's step is asserted equal to `recursion_costs.v1` (proof, accumulator, permutations, verifier
constraints), to `v1_security.step`'s rounds, and to Lean's `vectors/params/v1.json` (the step's
knowledge error and binding threshold as exact fractions, the proof's bytes and the accumulator's
elements, and the chain's MSIS bound).

Run: `python3 paper/checks/merged_costs.py`.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, log2, prod

import recursion_costs as rc
from msis_cost import LEAN, sis_l2, v1_instance
from v1_security import BIND_C, Q, er, lean_frac, step

FE = Q**2                              # |E|
E, E_MUL = rc.E, rc.E_MUL
LO, HI = 6, 19                         # coefficient variables, the key's variables
ELL = LO + HI
S, NU, DEG = 4, 2, 7                   # the CCS's matrices, E's degree, the CCS's degree
READS, LAM, T = S + 2, 3, 1            # readings per instance, lambda's coordinates, t = ceil(log2 nu)
KH = max(4, DEG + 1)                   # elements of E in every round, max(2b, deg + 1)
MERGED_E = ELL * KH                    # elements of E in the merged sum-check's messages
MERGED_ARITIES = [(KH + 1, FE)] * ELL
assert (LO, HI, S, NU, DEG, READS, LAM, T, KH) == (rc.LO, rc.HI, rc.S, rc.NU, rc.DEG, rc.READS,
                                                     rc.LAM, rc.T_BETA, rc.KH)


@dataclass(frozen=True)
class Ring:
    name: str
    N: int
    kappa: int
    box: int                           # |C| = box^N
    T: int
    L: int = 64
    B: int = 1

    @property
    def C(self):
        return self.box ** self.N


V1R = Ring("X^64 + 1", 64, 17, 5, 128)


def v1_rounds(R):
    """The step's tree in transcript order (Lean's `laneRoundList`), by challenge: alpha, beta_lo,
    gamma, the 27 rounds (degree max(2b, DEG + 1)), lambda (arity 2 per coordinate), then sigma and
    delta (one per stacked row), alpha_f (t + 1) and c (d + 1)."""
    return {"alpha": [(2, FE)] * ELL, "beta_lo": [(2, FE)] * LO, "gamma": [(3, FE)],
            "rounds": MERGED_ARITIES, "lambda": [(2, FE)] * LAM,
            "sigma": [(NU, R.C)], "delta": [(NU, R.C)], "alpha_f": [(T + 1, R.C)],
            "c": [(2, R.C)]}


def flat(groups):
    return [r for rs in groups.values() for r in rs]


def units(rounds, space):
    return sum(a - 1 for a, n in rounds if n == space)


def ack21(rounds):
    """ACK21's sum of (arity - 1)/|space| over the rounds, a bound on Er."""
    return sum(Fraction(a - 1, n) for a, n in rounds)


def bind_error(rounds, R):
    """Lean's `bindStepError` at the rounds' units over E: U/|E| + 23/|C|."""
    return Fraction(units(rounds, FE), FE) + Fraction(BIND_C, R.C)


def threshold(rounds, R):
    return bind_error(rounds, R) + Fraction(1, 2**121)


def bits(x):
    return -log2(x)


def price(R):
    """v1's step at ring R: `recursion_costs.scheme`'s counts, the proof's parts, the rounds and the
    errors."""
    N, KAPPA = R.N, R.kappa
    ring = lambda n: n * N             # noqa: E731
    ee = lambda n: n * E               # noqa: E731
    sq_c = ("squeeze", rc.DRAW)        # a challenge of C squeezes five elements (DR-023)
    statement = [("absorb", 4 + 1 + 4 + KAPPA * N)]
    # The merged sum-check: alpha, then beta_lo, then gamma (DR-015 section 2, item 1).
    front = ([("squeeze", ee(ELL)), ("squeeze", ee(LO)), ("squeeze", E)]
             + rc.sumcheck_pattern(ELL, ee(KH)))
    # The values, lambda and the stacked claims (DR-027 section 7); sigma follows the claims, and
    # the fold's input is (sigma-vector, 0): delta, F, alpha_f and c, with no g at degree 1.
    stack = [("absorb", ee(2 * READS)), ("squeeze", ee(LAM)), ("absorb", ring(2 * NU)), sq_c]
    fold = [sq_c, ("absorb", ring(T)), sq_c, sq_c]
    parts = {"merged rounds": ee(MERGED_E), "values": ee(2 * READS), "claims": ring(2 * NU),
             "fold F": ring(T)}
    ring_products, e_products = rc.step_items(N, LO, HI, S, LAM, T, KH)
    other = {"the fold at degree 1": rc.lane_fold_products(KAPPA, T) * (2 * N - 1),
             "ring products": sum(ring_products.values()) * (2 * N - 1),
             "products in E": sum(e_products.values()) * E_MUL}
    kerr = flat(v1_rounds(R))
    acc = (KAPPA + NU + T + 2) * N + ee(ELL) + ee(LAM + 1 + S * N)
    v = rc.scheme("v1 (DR-030)", statement + front + stack + fold, acc, sum(parts.values()), ELL,
                  0, sum(other.values()))
    v.update(parts=parts, kerr=kerr, er=er(kerr), er_bits=bits(er(kerr)),
             thresh=threshold(kerr, R), thresh_bits=bits(threshold(kerr, R)),
             units_E=units(kerr, FE), units_C=units(kerr, R.C), tree=prod(a for a, _ in kerr),
             total_r1cs=v["hash_r1cs"] + v["other_r1cs"], ring_products=ring_products,
             e_products=e_products, other_items=other)
    return v


# v1's row: proof bytes, rounds, accumulator field elements, permutations, verifier R1CS (DR-032's
# terms: the term a·b is one product in E less than a·b·b), Er bits,
# threshold bits.
V1_ROW = (5952, 25, 1978, 507, 87685, 120.12, 119.49)


def row(v):
    return (v["proof_bytes"], v["rounds"], v["acc"], v["perms"], v["total_r1cs"],
            round(v["er_bits"], 2), round(v["thresh_bits"], 2))


def check_anchor(v):
    """v1 equals recursion_costs.v1, v1_security's rounds and Lean's numbers."""
    for k in ("proof_bytes", "acc", "perms", "hash_r1cs", "other_r1cs", "squeezed", "hashed",
              "rounds"):
        assert v[k] == rc.v1[k], (k, v[k], rc.v1[k])
    assert v["kerr"] == step(HI, S, DEG, NU, -2, 2)[3], "v1's rounds are v1_security's"
    assert v["er"] == lean_frac(LEAN["knowledge_errors"]["step"]), "Lean's step error"
    assert v["thresh"] == lean_frac(LEAN["binding"]["threshold"]), "Lean's binding threshold"
    assert {k: int(n) for k, n in LEAN["sizes"].items()} == {"proof_bytes": v["proof_bytes"],
                                                              "acc_elems": v["acc"]}
    assert int(LEAN["msis"]["chain"]["beta"]) == 16 * V1R.L * V1R.T**2 * V1R.B
    print(f"{V1R.name}: v1 equals recursion_costs.py's v1 ({v['proof_bytes']} B, "
          f"{v['acc']} field elements, {v['perms']} permutations, {v['total_r1cs']} verifier R1CS) "
          f"and Lean's vectors/params/v1.json (Er 2^-{v['er_bits']:.2f}, threshold "
          f"2^-{v['thresh_bits']:.2f}, chain bound {LEAN['msis']['chain']['beta']})")


def check_v1(P):
    """v1's sizes, units, threshold and tree."""
    R = V1R
    assert P["acc"] == (R.kappa + NU + T + 2) * R.N + NU * ELL + NU * (LAM + 1 + S * R.N) == 1978, "digest"
    assert {k: 8 * n for k, n in P["parts"].items()} == {
        "merged rounds": 3200, "values": 192, "claims": 2048, "fold F": 512}
    groups = v1_rounds(R)
    by_challenge = {k: units(rs, FE) + units(rs, R.C) for k, rs in groups.items()}
    assert by_challenge == {"alpha": 25, "beta_lo": 6, "gamma": 2, "rounds": 200, "lambda": 3,
                            "sigma": 1, "delta": 1, "alpha_f": 1, "c": 1}
    assert (P["units_E"], P["units_C"]) == (236, 4)
    assert P["thresh"] == Fraction(236, FE) + Fraction(BIND_C, R.C) + Fraction(1, 2**121)
    assert P["er_bits"] >= 120, "the step keeps DR-012's 120 bits"
    # The step's tree, 2^38 3 9^25, is between 2^118 and 2^119 (Lean `V1LaneKnowledgeErrors`).
    assert P["tree"] == 2**38 * 3 * 9**25 and 2**118 < P["tree"] < 2**119
    assert round(log2(P["tree"]), 1) == 118.8, "AFK22's tree"
    assert sum(P["ring_products"].values()) == 31 and P["perms"] == 507
    assert rc.printed["proof_bytes"] == 8592 and round(P["proof_bytes"] / 8592, 2) == 0.69


def check_binding(v1):
    """The binding route at v1's 236 units, the 255-unit budget, and the extractor's expected
    calls `2 + tau M` with Lean's cap M = 121 2^121."""
    R = V1R
    U = v1["units_E"]
    assert ack21(v1["kerr"]) == Fraction(U, FE) + Fraction(4, R.C)
    # The step's count's fraction (Lean `lane_bindError_eq`) is within Lean's binding error.
    assert Fraction(NU + T, R.C) + Fraction(U, FE) <= bind_error(v1["kerr"], R)
    tau = lambda u: Fraction(u, FE) + Fraction(BIND_C, R.C) + Fraction(1, 2**121)   # noqa: E731
    assert tau(U) == v1["thresh"] < Fraction(3, 2**121) and round(bits(tau(U)), 2) == 119.49
    budget = max(u for u in range(1024) if Fraction(u, FE) <= Fraction(1, 2**120))
    assert budget == 255 and U <= budget and tau(budget) < Fraction(3, 2**121), "threshold < 3/2^121 for U <= 255"
    cap = int(LEAN["binding"]["cap"])
    assert cap == 121 * 2**121
    calls = {u: 2 + tau(u) * cap for u in (U, budget)}
    assert (ceil(calls[U]), ceil(calls[budget])) == (347, 365) and calls[U] < 347, calls
    print(f"binding route: {U} units over E, threshold 2^-{bits(tau(U)):.2f}; budget {budget} units; "
          f"expected calls {float(calls[U]):.2f} at {U} units, {float(calls[budget]):.2f} at {budget}")


def check_msis():
    """The chain's bounds (`V1LaneFoldChain`) and Module-SIS at v1's kappa."""
    R = V1R
    T_, L, B = R.T, R.L, R.B
    gamma_max = L * T_ * B
    node = 6 * T_ * (gamma_max + 63 * T_ * B)
    assert gamma_max == 8192 and node == 6 * T_**2 * B * (2 * L - 1) == 12484608
    chain, twelve = 16 * L * T_**2 * B, 12 * L * T_**2 * B
    assert (chain, twelve) == (16777216, 12582912) and node <= twelve <= chain
    assert (round(log2(node), 2), round(log2(chain), 2)) == (23.57, 24.0)
    m = sis_l2(*v1_instance(R.kappa, chain))["bits"]
    got = (round(float(m["default"]), 1), round(float(m["adps16_quantum"]), 1))
    assert got == (177.4, 137.3), got
    print(f"MSIS on v1's key of 2^19: largest node 6T(gamma_max + 63TB) = {node} = 2^{log2(node):.2f} <= 12LT^2B = "
          f"{twelve} <= 16LT^2B = {chain} = 2^{log2(chain):.2f}; kappa = {R.kappa}: {got[0]} bits "
          f"(Table 5's convention), {got[1]} (ADPS16 quantum core-SVP)")


def show(R, v):
    print(f"\n{R.name}: N {R.N}, kappa {R.kappa}, |C| = {R.box}^{R.N} = 2^{log2(R.C):.1f}, T {R.T}")
    print(f"{'step':14} {'proof B':>8} {'rounds':>6} {'acc F':>6} {'perms':>6} {'verif R1CS':>10} "
          f"{'units E':>7} {'units C':>7} {'Er bits':>8} {'thresh':>7}")
    print(f"{v['name']:14} {v['proof_bytes']:>8} {v['rounds']:>6} {v['acc']:>6} "
          f"{v['perms']:>6} {v['total_r1cs']:>10} {v['units_E']:>7} {v['units_C']:>7} "
          f"{v['er_bits']:>8.2f} {v['thresh_bits']:>7.2f}")


def main():
    P = price(V1R)
    check_anchor(P)
    assert row(P) == V1_ROW, (row(P), V1_ROW)
    show(V1R, P)
    check_v1(P)
    print(f"\n{V1R.name}, v1: " + ", ".join(f"{k} {8 * n} B" for k, n in P["parts"].items()))
    print("  verifier's other R1CS: " + ", ".join(f"{k} {n}" for k, n in P["other_items"].items()))
    print("  ring products: " + ", ".join(f"{k} {n}" for k, n in P["ring_products"].items()))
    print("  products in E: " + ", ".join(f"{k} {n}" for k, n in P["e_products"].items()))
    print(f"  {P['units_E']} units over E and {P['units_C']} over C, Er 2^-{P['er_bits']:.2f}, "
          f"threshold 2^-{P['thresh_bits']:.2f}, AFK22 tree 2^{log2(P['tree']):.1f}")
    check_binding(P)
    check_msis()
    print("v1's row and every figure above hold at v1's ring")


if __name__ == "__main__":
    main()
