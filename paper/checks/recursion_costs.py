"""Per-fold cost of a recursive verifier: ProtogaLattice as printed, v1, and SuperNeo. Plain
Python; estimates, not proofs. `paper/recursion-costs.md` explains each line.

One fold step folds one fresh instance (k = 1, SuperNeo's K = 1). For each scheme the model
lists the sum-check rounds, the prover's messages in field elements (64-bit), the accumulator in
field elements, the challenges, and the verifier's other work in R1CS constraints.
Hashing is counted with DR-008's duplex (Poseidon2 over q = 2^64 - 59, width 16, rate 12, x^7
with 8 + 22 rounds (DR-026), 150 S-boxes and one row of F' each, so 150 rows per permutation;
`poseidon2_params.py`'s PER_PERM), the same for every scheme so that only the data differs. As in DR-008, the
step absorbs the input accumulator's 4-element digest, and the circuit hashes the input and output
accumulators once each for its public input. SuperNeo is priced at two places to cut its
accumulator: after Pi_DEC (13 or 11 digit claims, Pi_DEC's messages are the output accumulator)
and after Pi_RLC (one claim of norm B; the next step starts with Pi_DEC, whose messages it
absorbs once). The second is the cheaper for SuperNeo.

v1 is DR-030's step on the lane cube over DR-022's ring (N = 64 field elements per ring element,
kappa = 17): DR-015's one sum-check over E for Pi_NC on m = 2^19 ring elements (DR-033, item 5),
Pi_CCS on a CCS of degree 7 with 4 matrices (DR-026) whose 2^25 rows are the lanes, and the
accumulator's claim at its carried point, 25 rounds of 8 elements of E; then each instance's 6 readings, stacked by lambda in
E^3 into one claim of 2 ring elements (DR-027); then DR-001's fold of the 2 stacked rows at degree
1, with t = 1. Its challenges of C take 5 squeezed elements each (DR-023); the printed scheme and
SuperNeo keep a packed challenge of 2 elements. v1's verifier besides the hash is the gadgets of
Lean's `laneValuesFC`, `laneCheckFC` and `laneFoldFC` (`Proofs/Circuits/Lane/Size.lean`), at 3 R1CS
constraints a product in E and 2N - 1 a product in R_q, as many as Lean's rows for each on DR-032's
row. The script asserts its count of them against Lean's `laneValuesSize`.

DR-018's augmented circuit F' is estimated at every key width from 2^16 to 2^19, v1's, on DR-032's
row a*b + s^7 = c, SuperNeo's gate: the step's verifier at that size, the state hashes,
DR-023's decoding of C's challenges from squeezed elements, and HyperNova's base case. The
application F gets the columns left over. This is Phase 0's estimate on v1's step. Lean's F' at v1
is the circuit (`vectors/lane_package/fprime_v1.json`), and the script prints it beside the
estimate.

Sources: the paper (docs/ProtogaLattice-...-1317.md): Table 4, Table 5's first row, Appendix C's
eq. (7). v1: Params.v1, DR-007/DR-008, DR-012, DR-015, DR-022 and DR-030. SuperNeo (docs/SuperNeo.pdf.md): Pi_CCS,
Pi_RLC and Pi_DEC (Section 7.3 to 7.5) at the Almost Goldilocks parameters of Section 8.1, with
R1CS (t = 3 matrices).
"""
import json
from math import ceil
from pathlib import Path

from poseidon2_params import (ACC, ACC_RUN, DEG, DRAW, ELEMENTS, ELL, FRESH, HI, KAPPA, KH, LAM, LO,
                              N, NU, PER_PERM, PROOF, READS, S, SAMPLE_C, STEP, T_BETA, Duplex,
                              step_pattern)
from v1_security import Q, bits, step as step_errors

E = 2                         # field elements per element of E = F_(q^2)
E_MUL = 3                     # R1CS constraints per product in E (Karatsuba)
PACKED_C = 2                  # field elements squeezed per packed challenge (printed, SuperNeo)
B_NC = 2                      # Pi_NC's bound b
# The CCS's terms, Lean's DR-032 row a*b - c + s^7 (`Circuit.Bridge`): a term of n factors is
# n - 1 products in E at a point.
CCS_TERMS = [[0, 1], [2], [3] * 7]


def scheme(name, pattern, acc, proof, rounds, ring_products, other):
    """pattern: ("absorb", n) and ("squeeze", n) in field elements, after the statement."""
    d = Duplex([0, 0], permutation=lambda s: s)
    squeezed = 0
    for kind, n in pattern:
        if kind == "absorb":
            d.absorb([0] * n)
        else:
            d.squeeze(n)
            squeezed += n
    acc_perms = ceil(acc / 12)
    perms = d.calls + 2 * acc_perms
    hashed = sum(n for k, n in pattern if k == "absorb") + 2 * acc
    return {
        "name": name, "rounds": rounds, "proof": proof, "proof_bytes": 8 * proof,
        "acc": acc, "squeezed": squeezed, "hashed": hashed, "perms": perms,
        "hash_r1cs": perms * PER_PERM, "other_r1cs": ring_products + other,
    }


def sumcheck_pattern(ell, msg):
    """Per round a message of `msg` field elements and a challenge in E."""
    out = []
    for _ in range(ell):
        out += [("absorb", msg), ("squeeze", E)]
    return out


def nc_pattern(ell, rounds_msg=4 * E):
    """Pi_NC (DR-007's order): alpha, gamma, then per round a message and its challenge."""
    return [("squeeze", E * ell), ("squeeze", E)] + sumcheck_pattern(ell, rounds_msg)


def fold_pattern(y, F, g, c):
    """DR-001's fold after Pi_NC: y-hat, delta, F, alpha, g, c; c field elements per challenge."""
    return [("absorb", y), ("squeeze", c), ("absorb", F), ("squeeze", c), ("absorb", g),
            ("squeeze", c)]


def statement(fresh):
    return [("absorb", 4 + 1 + 4 + fresh)]


def fold_other(ring, kappa, t, x_scalars, x_rings, g_len):
    """DR-001's verifier at k = 1 (Implementation/Folding/SlackFold/Computation/Basic.lean, execVerifier): c * cm, c * x
    (entries of x that are F_q scalars cost one product per coefficient), beta from delta^(2^l)
    and alpha, and e from alpha's powers times F and c's powers times g, which is empty at degree
    1. A product of two variable ring elements costs 2N - 1 constraints (evaluation at 2N - 1
    points); the reduction modulo the ring's modulus is linear."""
    rings = kappa + x_rings + (t - 1 + t) + (t - 1 + t) + max(2 * g_len - 1, 0)
    return rings * (2 * ring - 1) + x_scalars * ring


def nc_other(ring, ell):
    """Pi_NC's verifier: about 6 products in E per round (the round check and eq(alpha, r)),
    and the N-term y' at the end."""
    return (6 * ell + 2 * ring) * E_MUL


def step_items(ring, lo, hi, s, lam, t, kh, w=0, b=B_NC):
    """v1's verifier besides the transcript and the fold, in the gadgets of Lean's `laneValuesFC`
    and `laneCheckFC`, in their order: products in R_q and products in E. A public state of w
    elements is 2w public cells of the CCS's first matrix (DR-014)."""
    ell = lo + hi
    ring_products = {
        "pow_a(beta) beyond the t that beta gives (powTabFC)": 2**t - t - 1,
        "c_0 of the input's linear equation (laneVAccFC)": 1,
        "the input's weights omega (laneOmegaFC)": (s + 1) * E,
        "K~ at mu'_0's two weights (accWtFC)": 2 * E,
        "K(c) at the 2s weights of K' (laneWtKFC)": 2 * s * E}
    e_products = {
        "eq tables of rho_lo and beta_lo": 2 * (2**lo - 1),
        "gamma^2 and gamma^2 v_acc": 2,
        "v_acc = ct(e-hat(beta_lo) c_0)": ring,
        "the round chain": ell * kh,
        "NC's final check": 2 * b - 2,
        "the public values": ell * 2 * w,
        "the CCS's terms": sum(len(term) - 1 for term in CCS_TERMS),
        "gamma's and eq(alpha, rho)'s products": 2 * ell + 2,
        "the input's eq tables of its r_lo and lambda": (2**lo - 1) + (2**lam - 1),
        "the input's multipliers G (laneMultFC)": 1 + (s + 1) * ring,
        "K~'s readings at mu'_0's two weights": 2 * ring,
        "e~ over r'_hi and mu'_0's dot product": 2 * (2 * hi - 1) + 2,
        "e~ over the point and the sN dot products of K'": 2 * (2 * ell - 1) + 2 * s * ring,
        "eq table of lambda": 2**lam - 1,
        "the two checks of lambda (laneCheckFC)": 2 * (s + 2)}
    return ring_products, e_products


def lane_values_size(N_, l0, l1, s, l2, t, b, msgs, pub, terms):
    """Lean's `laneValuesSize`, transcribed: the rows of the verifier's values over E and R_q."""
    return (3 * (2**l0 - 1) + 3 * (2**l0 - 1) + (2 * N_ - 1) * (2**t - t - 1) + 3
            + ((2 * N_ - 1) + 3 * N_) + 3 + 3 * msgs
            + 3 * (2 * b - 2) + pub + terms + 3 + 3 * (2 * (l0 + l1) - 1) + 3 + 3
            + 3 * (2**l0 - 1) + 3 * (2**l2 - 1) + 3 + 3 * ((s + 1) * N_) + (2 * N_ - 1) * ((s + 1) * 2)
            + (0 + 1) * 2 * ((2 * N_ - 1) + (2 * N_ - 1) + 3 * N_) + 2 * (3 * (2 * l1 - 1))
            + (0 + 1) * 6
            + s * 2 * ((2 * N_ - 1) + (2 * N_ - 1)) + 2 * (3 * (2 * (l0 + l1) - 1)) + s * N_ * 6
            + 3 * (2**l2 - 1))


def lane_fold_products(kappa, t):
    """Lean's `laneFoldFC`: `foldFC`'s kappa + 2 + 5t - 3 products in R_q."""
    return kappa + 2 + 5 * t - 3


def step_other(ring, lo, hi, s, lam, t, kh, w=0):
    """v1's verifier besides the transcript and the fold (`step_items`), in R1CS constraints."""
    ring_products, e_products = step_items(ring, lo, hi, s, lam, t, kh, w)
    return sum(ring_products.values()) * (2 * ring - 1) + sum(e_products.values()) * E_MUL


# The items are Lean's gadgets: each product in E is 3 of Lean's rows and each in R_q 2N - 1, so
# they give `laneValuesSize` and the two checks of lambda at v1, with and without F''s public state.
for _w in (0, 4):
    _ring, _e = step_items(N, LO, HI, S, LAM, T_BETA, KH, _w)
    assert (3 * sum(_e.values()) + (2 * N - 1) * sum(_ring.values())
            == lane_values_size(N, LO, HI, S, LAM, T_BETA, B_NC, (LO + HI) * KH, 3 * (LO + HI) * 2 * _w,
                                3 * sum(len(term) - 1 for term in CCS_TERMS)) + 2 * 3 * (S + 2))


# ProtogaLattice as printed, reconstructed from Table 4 at d = deg f = 2 and Table 5's first row
# (m = 2^24.4, t = 25, kappa = 54, X^32 + 1), Appendix C's eq. (7) with step 3 as one element of
# E, and ell = ceil(log2(m N)) = 30. This gives 8592 bytes = 8.39 KiB; Table 5 prints 8.13.
P_RING, P_KAPPA, P_T = 32, 54, 25
ELL_PAPER = ceil(24.4 + 5)
PAPER_FRESH = P_KAPPA * P_RING
PAPER_FOLD = (P_T + 1) * P_RING
PAPER_NC = (4 * ELL_PAPER + 1) * E
PAPER_ACC = PAPER_FRESH + P_T * P_RING + P_RING + (ELL_PAPER + 1) * E
printed = scheme(
    "ProtogaLattice as printed", statement(PAPER_FRESH) + nc_pattern(ELL_PAPER)
    + fold_pattern(E, P_T * P_RING, P_RING, PACKED_C), PAPER_ACC, PAPER_FOLD + PAPER_NC,
    ELL_PAPER, fold_other(P_RING, P_KAPPA, P_T, 2 * (ELL_PAPER + 1), 0, 1),
    nc_other(P_RING, ELL_PAPER))

# v1 (DR-030, DR-022): DR-008's step pattern, sizes and proof length from poseidon2_params. The fold
# at degree 1 combines the 2 ring elements of the stacked claims and sends no g; the carried point
# and the multipliers are not folded.
v1 = scheme(
    "v1 (DR-030)",
    [("absorb", op[2]) if op[0] == "absorb" else ("squeeze", ELEMENTS[op[2]] * op[3])
     for op in step_pattern()],
    ACC, PROOF, ELL,
    lane_fold_products(KAPPA, T_BETA) * (2 * N - 1),
    step_other(N, LO, HI, S, LAM, T_BETA, KH))

# SuperNeo, Section 8.1: d = 64, kappa = 15, log m = 33, b = 2, T = 128, R1CS t = 3, K = 1.
# Definition 22 needs (K + k) T (b - 1) < B = b^k: k = 13 for K <= 50, k = 11 for K = 1.
SN_D, SN_KAPPA, SN_LOGM, SN_T, SN_TC = 64, 15, 33, 3, 128
assert (50 + 13) * SN_TC < 2**13 and (1 + 11) * SN_TC < 2**11 and not (1 + 10) * SN_TC < 2**10
SN_COMMIT = SN_KAPPA * SN_D
SN_EVALS = (1 + SN_T) * SN_D * E          # y and y_j of one claim, elements of R_K


def superneo(name, k, logm, cut):
    claims = 1 + k
    y_prime = claims * SN_EVALS
    dec = k * (SN_COMMIT + SN_EVALS)
    point = logm * E
    other = (claims * SN_KAPPA * (2 * SN_D - 1) + claims * (1 + SN_T) * E * (2 * SN_D - 1)
             + (6 * logm + claims * (1 + SN_T) * SN_D) * E_MUL)
    ccs = nc_pattern(logm) + [("absorb", y_prime), ("squeeze", claims * PACKED_C)]
    if cut == "DEC":
        pattern, acc = [("absorb", 9 + SN_COMMIT)] + ccs, dec + point
    else:
        pattern, acc = [("absorb", 9 + SN_COMMIT + dec)] + ccs, SN_COMMIT + SN_EVALS + point
    s = scheme(name, pattern, acc, logm * 4 * E + y_prime + dec, logm, other, 0)
    s["proof_bytes_no_dec_commitments"] = s["proof_bytes"] - 8 * k * SN_COMMIT
    return s


sn_paper = superneo("SuperNeo, k = 13, cut after Pi_DEC", 13, SN_LOGM, "DEC")
sn_dec = superneo("SuperNeo, k = 11, cut after Pi_DEC", 11, SN_LOGM, "DEC")
sn_rlc = superneo("SuperNeo, k = 11, cut after Pi_RLC", 11, SN_LOGM, "RLC")
sn_rlc_30 = superneo("SuperNeo, k = 11, Pi_RLC, log m = 30", 11, 30, "RLC")

ALL = [printed, v1, sn_paper, sn_dec, sn_rlc, sn_rlc_30]

# Pinned against DR-008's duplex (the step and the accumulator digest, Lean's
# `V1LaneSpongeCalls`), Lean's sizes (`V1LaneSizes`, through poseidon2_params), then the table.
assert v1["perms"] == STEP.calls + 2 * ACC_RUN.calls == 177 + 2 * 165
assert v1["proof_bytes"] == 5952 and v1["acc"] == 1978
assert v1["squeezed"] == 2 * 25 + 2 * LO + 2 + 2 * 25 + 2 * LAM + 4 * DRAW == 140
assert v1["hash_r1cs"] == 76050 and PER_PERM == 150
assert printed["proof_bytes"] == 8 * (26 * 32 + 121 * 2) == 8592 and ELL_PAPER == 30
assert sn_paper["acc"] == 19202 and sn_paper["proof_bytes"] == 212544
assert sn_paper["proof_bytes_no_dec_commitments"] == 112704
TABLE = {s["name"]: (s["rounds"], s["proof_bytes"], s["acc"], s["hashed"], s["perms"],
                     s["other_r1cs"]) for s in ALL}
assert TABLE == {
    "ProtogaLattice as printed": (30, 8592, 2622, 8055, 689, 12355),
    "v1 (DR-030)": (25, 5952, 1978, 5797, 507, 11635),
    "SuperNeo, k = 13, cut after Pi_DEC": (33, 212544, 19202, 46805, 3921, 52240),
    "SuperNeo, k = 11, cut after Pi_DEC": (33, 180800, 16258, 39893, 3342, 44862),
    "SuperNeo, k = 11, cut after Pi_RLC": (33, 180800, 1538, 26645, 2240, 44862),
    "SuperNeo, k = 11, Pi_RLC, log m = 30": (30, 180608, 1532, 26609, 2235, 44808),
}
assert sn_rlc["proof_bytes_no_dec_commitments"] == 96320
# At Table 5's own size (ell_hi = 25, fold degree 26) with ERR-PGL-014 and DR-003's y-hat: the fold
# sends t + 25 = 50 ring elements and Pi_NC 30 rounds plus 2 ring elements.
TABLE5_CORRECTED = 8 * ((P_T + 25) * P_RING + ELL_PAPER * 4 * E + 2 * P_RING)
assert TABLE5_CORRECTED == 15232 and round(TABLE5_CORRECTED / printed["proof_bytes"], 2) == 1.77


# DR-018's augmented circuit F' (its Phase 0): v1's step verifier inside a step of m = 2^hi ring
# elements on the lane cube, on DR-032's row a*b + s^7 = c (s = 4, degree 7), where a permutation
# takes PER_PERM rows.
W_STATE = 4                    # DR-014's state width in F': s_in = h_i and s_out = h_{i+1}
# One challenge of C from five squeezed elements (DR-023): each element's canonical 64-bit
# decomposition (67 rows), the quotient n // 5^64 in base-3 digits (two rows each, t (t - 1) = u
# and u (t - 2) = 0), three rows per coefficient to keep it in [-2, 2] (DR-032), and for each of
# SuperNeo's 7 moduli one row of the identity and 7 base-3 digits of its check quotient, two rows
# each. 5^64 3^d > q^5 first at d = 109. Lean's `drawFC_sized` is 850 rows.
QUOTIENT_DIGITS = next(d for d in range(200) if 5**N * 3**d > Q**DRAW)
assert QUOTIENT_DIGITS == 109
C_CHALLENGE = DRAW * 67 + 2 * QUOTIENT_DIGITS + 3 * N + 7 * (1 + 2 * 7)
assert C_CHALLENGE == 850


def step_shape(hi, w=0):
    """v1's step on the lane cube at m = 2^hi and state width w: its I/O pattern in field elements,
    the accumulator, the proof and t."""
    t = (NU - 1).bit_length()
    kr = [KH] * (LO + hi)                           # elements of E per round
    c = ELEMENTS[SAMPLE_C]
    pattern = [("absorb", 4), ("absorb", 1), ("absorb", 4), ("absorb", FRESH)]
    pattern += [("absorb", 2 * w)] if w else []
    pattern += [("squeeze", E * (LO + hi)), ("squeeze", E * LO), ("squeeze", E)]
    for k in kr:
        pattern += [("absorb", E * k), ("squeeze", E)]
    pattern += [("absorb", 2 * READS * E), ("squeeze", E * LAM), ("absorb", 2 * NU * N),
                ("squeeze", c), ("squeeze", c), ("absorb", t * N), ("squeeze", c), ("squeeze", c)]
    acc = (KAPPA + NU + t + 2) * N + E * (LO + hi) + E * (LAM + 1 + S * N)
    return pattern, acc, E * sum(kr) + 2 * READS * E + 2 * NU * N + t * N, t


def calls(*ops):
    d = Duplex([0, 0], permutation=lambda s: s)
    for kind, n in ops:
        d.absorb([0] * n) if kind == "absorb" else d.squeeze(n)
    return d.calls


def fprime(hi, zw=1):
    """F' at m = 2^hi besides the application F, whose state z has zw elements. Rows by part;
    the columns are the rows (each row outputs one new value) plus the advice: pp's digest, i,
    z_0, z_i, U_i, u_i = (cm, x), pi_i and the constant column."""
    pattern, acc, proof, t = step_shape(hi, W_STATE)
    perms = {"transcript": calls(*pattern),
             "accumulator digests": 2 * calls(("absorb", acc), ("squeeze", 4)),
             "state hashes": 2 * calls(("absorb", 4 + 1 + 2 * zw + 4), ("squeeze", 4))}
    parts = {
        "hashing": sum(perms.values()) * PER_PERM,
        # sigma, delta, alpha_f and c; a challenge in E is two squeezed elements, unreduced.
        "challenges of C": 4 * C_CHALLENGE,
        # The fold and the verifier's values, with the public values of the 2w cells of the state.
        "ring and E products": (lane_fold_products(KAPPA, t) * (2 * N - 1)
                                + step_other(N, LO, hi, S, LAM, t, KH, W_STATE)),
        # i = 0 (2), then U_{i+1} = 0 or the fold, z_i = z_0, and u_i's s_out = h_i otherwise.
        "base case": 2 + acc + zw + W_STATE,
    }
    advice = 4 + 1 + 2 * zw + acc + FRESH + 2 * W_STATE + proof + 1
    rows_total = sum(parts.values())
    cols = rows_total + advice
    return {"hi": hi, "perms": perms, "parts": parts, "rows": rows_total,
            "cols": cols, "room": 2**hi - cols, "acc": acc, "proof_bytes": 8 * proof,
            "witness_bytes": 8 * N * 2**hi, "error_bits": bits(step_errors(hi, S, DEG, NU, -2, 2)[2])}


# Pinned: the pattern at v1's size without a state is v1's step, and so are its sizes.
_p, _acc, _proof, _ = step_shape(HI)
assert _p == [("absorb", op[2]) if op[0] == "absorb" else ("squeeze", ELEMENTS[op[2]] * op[3])
              for op in step_pattern()] and (_acc, _proof) == (ACC, PROOF)
FPRIME = {hi: fprime(hi) for hi in range(16, HI + 1)}
SMALLEST = min(hi for hi, f in FPRIME.items() if f["room"] > 0)
assert SMALLEST == 17
assert {hi: (f["rows"], f["cols"], f["room"]) for hi, f in FPRIME.items()} == {
    16: (92830, 96602, -31066), 17: (93210, 97000, 34072), 18: (93740, 97548, 164596),
    19: (94120, 97946, 426342),
}
# At v1's size F' hashes the step's transcript with the public state, one call more than the
# step's 177 (Lean's `laneStepCalls_v1`, 178), the two accumulator digests and the two state hashes.
assert FPRIME[HI]["perms"] == {"transcript": STEP.calls + 1, "accumulator digests": 2 * ACC_RUN.calls,
                               "state hashes": 2}
assert FPRIME[HI]["perms"]["transcript"] == 178 and FPRIME[HI]["proof_bytes"] == 5952
# Every size keeps the step's 120 bits (v1_security's model).
assert all(f["error_bits"] >= 120 for f in FPRIME.values())
# Lean's F' at v1, the circuit (read): its columns and rows, and the application's first column and
# row in the assembly.
LEAN_FPRIME = json.loads((Path(__file__).resolve().parents[2] / "vectors" / "lane_package"
                          / "fprime_v1.json").read_text())
assert (LEAN_FPRIME["kappa"], LEAN_FPRIME["ring_elements"]) == (KAPPA, 2**HI)
LEAN_ROOM = 2**HI - LEAN_FPRIME["interface"]["first_column"]

if __name__ == "__main__":
    cols = ["rounds", "proof_bytes", "acc", "squeezed", "hashed", "perms", "hash_r1cs", "other_r1cs"]
    print(f"{'scheme':40}" + "".join(f"{c:>12}" for c in cols))
    for s in ALL:
        print(f"{s['name']:40}" + "".join(f"{s[c]:>12}" for c in cols))
    for s in (sn_paper, sn_dec, sn_rlc):
        print(f"{s['name']}: / v1 permutations {s['perms'] / v1['perms']:.2f}x, proof "
              f"{s['proof_bytes'] / v1['proof_bytes']:.1f}x, without Pi_DEC's commitments "
              f"{s['proof_bytes_no_dec_commitments']} B ({s['proof_bytes_no_dec_commitments'] / v1['proof_bytes']:.1f}x)")
    print(f"at log m = 30: {sn_rlc_30['perms'] / v1['perms']:.2f}x; sum-check rounds {sn_rlc_30['rounds']} vs {v1['rounds']}")
    print(f"v1 / printed: proof {v1['proof_bytes'] / printed['proof_bytes']:.2f}x, "
          f"accumulator {v1['acc'] / printed['acc']:.2f}x")
    share = v1["hash_r1cs"] / (v1["hash_r1cs"] + v1["other_r1cs"])
    print(f"v1: hashing is {100 * share:.0f}% of the counted verifier constraints, "
          f"accumulator {100 * 2 * v1['acc'] / v1['hashed']:.0f}% of the hashed elements")
    print(f"\nDR-018's F' without the application F, state width 1; room is 2^hi minus F's columns")
    print(f"{'hi':>4}{'perms':>7}{'hashing':>9}{'C':>7}{'products':>9}{'base':>7}"
          f"{'rows':>8}{'columns':>9}{'room':>9}{'proof':>7}{'acc':>6}{'witness MiB':>12}{'bits':>8}")
    for hi, f in FPRIME.items():
        p = f["parts"]
        print(f"{hi:>4}{sum(f['perms'].values()):>7}{p['hashing']:>9}{p['challenges of C']:>7}"
              f"{p['ring and E products']:>9}{p['base case']:>7}{f['rows']:>8}"
              f"{f['cols']:>9}{f['room']:>9}{f['proof_bytes']:>7}{f['acc']:>6}"
              f"{f['witness_bytes'] / 2**20:>12.0f}{f['error_bits']:>8.2f}")
    print(f"smallest step with room for F: {SMALLEST}; Lean's F' at v1: {LEAN_FPRIME['circuit_columns']} "
          f"columns and {LEAN_FPRIME['circuit_rows']} rows, the application from column "
          f"{LEAN_FPRIME['interface']['first_column']}, room {LEAN_ROOM} at 2^{HI}")
