"""v1's security level, computed: DR-022's, DR-026's and DR-030's parameters from a 120-bit target.

Plain Python, standard library only. Every parameter of v1 that affects security is derived here
from one target, and the script asserts that the values equal Lean's: `vectors/params/v1.json`,
which Lean emits from the definitions the targets pin (`formal/ProtogaLattice/Implementation/Export/Parameters/Vectors.lean`).
So a change to `Params.v1` that this derivation does not follow fails paper CI.

The field is q = 2^64 - 59 and the ring F_q[X]/(X^64 + 1), N = 64 (DR-022, the owner's choice of
2026-11-13). The application is a CCS of degree 7 with s = 4 matrices, DR-019's rows with
Poseidon2's x^7 (DR-026), whose rows are the 2^(6 + 19) lanes of a key of 2^19 ring elements
(DR-030, DR-033 item 5). Target. 120 bits (the user's call on 2026-10-22, DR-012):

* every knowledge error of the interactive step is at most 2^-120 (AFK22's Er(k; N), the formula
  of `RoK.knowledgeError`, an exact product, not a union bound). The step keeps it up to a key of
  2^21, and v1's 2^19 gives 2^-120.12;
* Module-SIS on v1's key, at the largest bound any extraction needs, the light chain's
  16 L T^2 B = 16,777,216 (every node of a run's extraction is within it, Lean's
  `V1LaneFoldChain`), costs at least 2^120 by the lattice attack, in the convention of the paper's
  Table 5 (the estimator's default cost model, with the l2 bound sqrt(mN) beta_inf over the whole
  width) and in ADPS16's classical and quantum core-SVP models, the quantum one being the target
  shared with SuperNeo (DR-024). The paper does not name its convention; the estimator
  reproduces its Table 5 in it (section 3 below). The bits are the lattice estimator's own
  (`msis_estimates.py`, with Sage, through `msis_estimates.json`), which `msis_cost.py` reproduces
  in CI. kappa rests on this bound: kappa = 17 was sized at a key of 2^21, where kappa = 16 missed
  ADPS16 quantum with 116.60 bits. On v1's key of 2^19 kappa = 17 gives 137.27 bits, and
  kappa = 16 is the smallest rank at 120 bits in all three models, 126.14 in ADPS16 quantum. v1
  keeps 17. SuperNeo keeps DR-022's 18;
* the transcript's Poseidon2 sponge has capacity 4 elements, about 256 bits, and round numbers that
  DR-025's rule makes 128-bit secure: the Poseidon2 reference's rules and ePrint 2026/1905's
  resultant bound (`poseidon2_params.py`).

Fiat-Shamir is not part of the 120 bits. AFK22's bound for the non-interactive step loses a factor
Q + 1 for Q random-oracle queries (`v1_fs_knowledgeError` in Lean).

The step (DR-030's step on the lane cube, DR-027's transcript, DR-015's front end): one sum-check
for Pi_NC on the fresh witness of m = 2^lz ring elements, one per column, Pi_CCS on the
application, a CCS over F_q whose 2^(6 + lz) rows are the lanes, with s matrices and degree deg,
and the accumulator's claim at its carried point, every one of its 6 + lz rounds of degree
max(2b, deg + 1); then the s + 2 readings of each instance stacked by lambda in E^l2,
l2 = ceil(log2(s + 2)), into one claim of nu ring elements; then DR-001's fold at degree 1 of the
nu stacked rows, with t = ceil(log2 nu). The sum-check's challenges and lambda lie in
E = F_q[u]/(u^nu - 2), the fold's in [-2, 2]^64.

Run: `python3 paper/checks/v1_security.py`. It prints the table and exits 0 when every assertion
holds.
"""
import json
from fractions import Fraction
from math import ceil, comb, log2, sqrt
from pathlib import Path


from msis_cost import KEY_WIDTH, v1_bounds

Q = 2**64 - 59
N = 64                          # X^64 + 1
TARGET = 120
LZ, S, DEG = 19, 4, 7           # v1's CCS: 2^(6 + 19) lanes, a key of 2^19, 4 matrices, degree 7 (DR-026, DR-033)


def er(rounds):
    """AFK22's knowledge error Er(k; N) = 1 - prod (1 - (k_i - 1)/N_i), exactly."""
    out = Fraction(1)
    for k, n in rounds:
        out *= 1 - Fraction(k - 1, n)
    return 1 - out


def bits(x):
    """-log2(x), exact enough for Fractions far below a float's range."""
    x = Fraction(x)
    return log2(x.denominator) - log2(x.numerator)


def clog2(x):
    return 0 if x <= 1 else (x - 1).bit_length()


# The step's rounds in transcript order, as Lean's laneRoundList lists them (DR-030 section 3).

def sumcheck_rounds(lo, hi, deg, b, E):
    """The sum-check: alpha's lo + hi coordinates and beta_lo's lo of arity 2, gamma of arity 3,
    then lo + hi rounds of degree max(2b, deg + 1)."""
    return ([(2, E)] * (lo + hi) + [(2, E)] * lo + [(3, E)]
            + [(max(2 * b, deg + 1) + 1, E)] * (lo + hi))


def fold_rounds(rows, t, C):
    """DR-001's fold at k = 1 and degree d = 1 on the input (sigma-vector, 0): sigma and delta of
    arity one per row, alpha of arity t + 1, c of arity d + 1 = 2."""
    return [(rows, C), (rows, C), (t + 1, C), (2, C)]


def step(lz, s, deg, nu, cmin, cmax):
    """The knowledge errors of one step on the lane cube at a circuit shape: the front end (the sum-check
    and lambda's l2 = ceil(log2(s + 2)) coordinates of arity 2), the fold on the nu stacked rows
    with t = ceil(log2 nu), the step, and the step's rounds."""
    E = Q**nu
    C = (cmax - cmin + 1) ** N
    r_front = sumcheck_rounds(clog2(N), lz, deg, 2, E) + [(2, E)] * clog2(s + 2)
    r_fold = fold_rounds(nu, clog2(nu), C)
    return er(r_front), er(r_fold), er(r_front + r_fold), r_front + r_fold


# Lean's numbers (`lake env lean --run scripts/params_vectors.lean` in formal/ writes them).

LEAN = json.loads((Path(__file__).resolve().parents[2] / "vectors" / "params" / "v1.json").read_text())


def lean_frac(x):
    num, den = x.split("/")
    return Fraction(int(num), int(den))


# Params.bindStepError's part over C at v1: the budget 2(n + nu - 1) + t + 1 = 23 at Params.v1's
# n + nu = 10 rows and t = 4. The step's count spends nu + t = 3 of it (Lean `lane_bindError_eq`,
# `V1LaneBindArithmetic`).
BIND_C = 23


def check_lean(v1, kappa, fold_msis, chain_msis):
    """This derivation's v1 equals Lean's: the parameter words, the MSIS instances, the knowledge
    error as an exact fraction, the step's tree size, the binding route's error, threshold and
    cap, and the step's sizes. `v1` is the shape and choices derived above; L, B and k are DR-002's
    scope choices."""
    lz, s, deg, nu, cmin, cmax = v1
    m = 2 ** lz
    n, d = s * nu, 1                       # the matrices' claim rows, and the rows' degree
    assert cmin == -cmax
    BC = cmax                              # DR-012: the box's half-width, C = [-BC, BC]^N
    T = N * BC                             # the operator norm bound Lean proves (negaOpNorm_le_of_mem)
    L, B, k = 64, 1, 1
    assert [int(w) for w in LEAN["words"]] == [Q, N, kappa, m, n, d, k, nu, L, B, BC, T]
    for use, beta in (("fold", fold_msis), ("chain", chain_msis)):
        inst = {key: int(v) for key, v in LEAN["msis"][use].items()}
        assert inst == {"kappa": kappa, "m": m, "N": N, "q": Q, "beta": beta}, use
    _, _, e_step, rounds = step(*v1)
    ke = LEAN["knowledge_errors"]
    assert lean_frac(ke["step"]) == e_step, "step"
    size = 1
    for arity, _ in rounds:
        size *= arity
    assert int(ke["step_tree_size"]) == size
    # AFK22's extractor makes about `size` prover calls, so the tree route loses about 119 bits,
    # inside Module-SIS's 137.27 in ADPS16 quantum and 177.40 by default on v1's key at the
    # largest bound (section 3; ERR-PGL-015).
    assert 2**118 < size < 2**119
    E, C = Q**nu, (cmax - cmin + 1) ** N
    units = sum(arity - 1 for arity, space in rounds if space == E)
    t = clog2(nu)
    bind = Fraction(units, E) + Fraction(BIND_C, C)
    assert units == 236 and Fraction(nu + t, C) + Fraction(units, E) <= bind
    assert lean_frac(LEAN["binding"]["error"]) == bind
    assert lean_frac(LEAN["binding"]["threshold"]) == bind + Fraction(1, 2**121)
    cap = int(LEAN["binding"]["cap"])
    assert cap == 121 * 2**121
    # The binding route's threshold and the extractor's expected calls below it (ERR-PGL-015).
    assert round(bits(bind + Fraction(1, 2**121)), 2) == 119.49
    assert 346 < 2 + (bind + Fraction(1, 2**121)) * cap < 347
    # The proof: the sum-check's 6 + lz rounds over E, each instance's s + 2 readings over E, one
    # claim of nu ring elements per instance and F's t; the accumulator (cm, r, lambda, mu_0, K, Y,
    # beta, e, u) with the point r over all 6 + lz variables and the s multipliers K in E^N
    # (Lean `V1LaneSizes`).
    lo, kh = clog2(N), max(2 * 2, deg + 1)
    e_bytes, ring_bytes = 8 * nu, 8 * N
    proof = ((lo + lz) * kh * e_bytes + 2 * (s + 2) * e_bytes + 2 * nu * ring_bytes
             + t * ring_bytes)
    acc = (kappa + nu + t + 2) * N + nu * (lo + lz) + nu * (clog2(s + 2) + 1 + s * N)
    assert {key: int(v) for key, v in LEAN["sizes"].items()} == {"proof_bytes": proof, "acc_elems": acc}
    assert (proof, acc) == (5952, 1978)
    print(f"Lean's v1 (vectors/params/v1.json) matches: kappa {kappa}, MSIS bound {chain_msis}, "
          f"step error 2^-{bits(e_step):.2f}, binding threshold "
          f"2^-{bits(bind + Fraction(1, 2**121)):.2f} at {units} units, proof {proof} bytes, "
          f"accumulator {acc} elements")


# Module-SIS from the lattice estimator (`msis_estimates.py` writes the JSON with Sage).

ESTIMATES = json.loads(Path(__file__).with_name("msis_estimates.json").read_text())
assert ESTIMATES["estimator_commit"] == "3e48ef421ec256afddb3e7d2249a77eab6e9ba12"
DELTA0 = 1.0045                 # Cyclo's root Hermite factor for 128 bits (its Appendix C.1)


def estimates(group):
    return [i for i in ESTIMATES["instances"] if i["group"] == group]


# The paper's Table 5 (lines 790-803): witness GiB, k, log q, kappa, log2 B_MSIS, Commit. KB.
TABLE5 = [
    (0.108, 1, 64, 54, 53.2, 27.0), (0.108, 2, 120, 58, 75.2, 81.6), (0.108, 3, 192, 59, 96.5, 177.0),
    (1.0, 1, 64, 57, 54.5, 28.5), (1.0, 2, 128, 56, 76.5, 84.0), (1.0, 3, 200, 58, 97.8, 181.3),
]


def check_table5():
    """The paper's convention, from its Table 5: (1) N = 32, since Table 4's commitment size
    (kappa' + k kappa) N log q gives every row's "Commit." column; (2) kappa is the smallest rank
    with 2 sqrt(kappa N log q log delta0) >= log B_MSIS at delta0 = 1.0045, in four rows, and one
    below it in two; (3) the lattice estimator's default model, given log B_MSIS as the l2 bound,
    reproduces the table's lambda column within 0.3 bits, and SuperNeo's 129 bits. So B_MSIS
    already holds the whole-width translation sqrt(mN) B_inf, and lambda is the estimator's default
    cost."""
    print("The paper's Table 5 under Cyclo's rule (delta0 = 1.0045, N = 32):")
    exact = 0
    for gib, k, lq, kappa, lb, commit in TABLE5:
        assert abs((kappa + k * kappa) * 32 * lq / 8 / 1024 - commit) <= 0.05 + 1e-9
        kmin = min(K for K in range(1, 200) if 2 * sqrt(K * 32 * lq * log2(DELTA0)) >= lb)
        print(f"  {gib:>5} GiB k={k}: kappa {kappa}, smallest by the rule {kmin}")
        assert kmin in (kappa, kappa - 1)
        exact += kmin == kappa
    assert exact == 4
    calibration = estimates("calibration")
    superneo = calibration[0]
    assert superneo["published_bits"] == 129 and abs(superneo["l2"]["default"]["bits"] - 129) < 0.1
    for row in calibration[1:]:
        print(f"  {row['name']}: estimator {row['l2']['default']['bits']}, "
              f"Table 5 {row['published_bits']}")
        assert abs(row["l2"]["default"]["bits"] - row["published_bits"]) <= 0.3


def is_prime(n):
    """Miller-Rabin with the first 12 primes as bases, deterministic below 3.3 * 10^24."""
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if n in small:
        return True
    if n < 2 or any(n % p == 0 for p in small):
        return False
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def check_field():
    """DR-022's field and ring: q is prime with q = 5 mod 8, so 2 is a non-residue and
    E = F_q[u]/(u^2 - 2) is a field; ord_128(q) = 32, so X^64 + 1 has two irreducible factors of
    degree 32, and every nonzero c with ||c||_inf < sqrt(q/2) is a unit (DR-022's units lemma)."""
    assert is_prime(Q) and Q % 8 == 5
    assert pow(2, (Q - 1) // 2, Q) == Q - 1, "2 is a square mod q"
    order = next(k for k in range(1, 129) if pow(Q, k, 128) == 1)
    assert order == 32 and N // order == 2
    assert 2 * 4**2 < Q, "challenge differences are units"
    print(f"q = 2^64 - 59 is prime, q = 5 mod 8, 2 is a non-residue; ord_128(q) = {order}, so "
          f"X^64 + 1 has {N // order} factors and every c with ||c|| < 2^{log2(Q / 2) / 2:.1f} is a unit")


def main():
    check_field()
    box = (-2, 2)

    # 1. The extension degree nu: the sum-checks' errors are ~ (arities - 1)/q^nu.
    print(f"Step knowledge error, bits (CCS: s = {S}, deg = {DEG}, 2^(6 + lz) lanes, m = 2^lz)")
    print(f"{'lz':>4} {'nu':>3} {'front end':>9} {'fold':>8} {'step':>8}")
    for nu in (2, 3):
        for lz in (18, 20, 21, 22):
            c, f, s, _ = step(lz, S, DEG, nu, *box)
            print(f"{lz:>4} {nu:>3} {bits(c):9.2f} {bits(f):8.2f} {bits(s):8.2f}")
    # v1's profile: a CCS on 2^(6 + 19) lanes, so m = 2^19 ring elements (DR-033, item 5).
    c, f, s, rounds = step(LZ, S, DEG, 2, *box)
    assert bits(s) >= TARGET, "the v1 step misses 120 bits"
    # The union bound of the step's error: 236 units over |E| = q^2, the sum-check's 233 and
    # lambda's 3, and 4 fold arities over |C| = 5^64 (Lean `V1LaneKnowledgeErrors`).
    union = sum(Fraction(arity - 1, n_) for arity, n_ in rounds)
    assert union == Fraction(236, Q**2) + Fraction(4, 5**64) and s <= union
    assert Fraction(235, 2**128) < s < Fraction(237, 2**128) and round(bits(s), 2) == 120.12
    print(f"v1's step: 2^-{bits(s):.2f} <= 236/q^2 + 4/5^64 = 2^-{bits(union):.2f}")
    # DR-023's decoder makes no challenge of C more than (floor(q^5 / 5^64) + 1) 5^64 / q^5 times
    # as likely as uniform; that factor on the fold's terms keeps the union below 2^-120.
    bias = Fraction((Q**5 // 5**64 + 1) * 5**64, Q**5)
    assert bias < 1 + Fraction(1, 2**171)
    assert bits(Fraction(236, Q**2) + bias * Fraction(4, 5**64)) >= TARGET
    # The step keeps 120 bits up to a key of 2^21, 2^-120.01 there and 2^-119.96 at 2^22. v1's key
    # is 2^19, SuperNeo's compression key (DR-033, item 5), two halvings below.
    lz_max = max(lz for lz in range(10, 128) if bits(step(lz, S, DEG, 2, *box)[2]) >= TARGET)
    print(f"largest key of a CCS of degree {DEG} on the lane cube at 120 bits with nu = 2: 2^{lz_max}")
    assert lz_max == 21 and LZ == 19
    assert [round(bits(step(lz, S, DEG, 2, *box)[2]), 2) for lz in (21, 22)] == [120.01, 119.96]
    # nu = 1 is far too small; nu = 2 is the smallest degree that reaches the target.
    assert bits(step(LZ, S, DEG, 1, *box)[2]) < 60

    # 2. The challenge set: the smallest symmetric box whose step clears the target. Differences
    # of distinct challenges have ||.||_inf <= 4, so they are units (check_field), and
    # T = N max|c|.
    for lo, hi in ((-1, 1), (-1, 2), (-2, 2), (-2, 3)):
        _, f, st, _ = step(LZ, S, DEG, 2, lo, hi)
        print(f"challenges [{lo}, {hi}]: |C| = 2^{N * log2(hi - lo + 1):.1f}, T = {N * max(-lo, hi)}, "
              f"fold {bits(f):.2f} bits, step {bits(st):.2f}")
    # [-1, 1] misses the target. [-1, 2] clears it at v1's key, 2^-120.09, at the same T = 128,
    # and misses it at 2^21, 2^-119.99. [-2, 2] is the symmetric box of half-width B_C = 2
    # (DR-022), with |C| = 5^64 and T = 128, the smallest symmetric box that clears it, and v1's.
    # [-2, 3] keeps the step's bits but raises T to 192.
    assert bits(step(LZ, S, DEG, 2, -1, 1)[2]) < TARGET
    assert [round(bits(step(lz, S, DEG, 2, -1, 2)[2]), 2) for lz in (LZ, 21)] == [120.09, 119.99]
    assert bits(step(LZ, S, DEG, 2, -2, 2)[2]) >= TARGET
    assert bits(Fraction(4, 5**64)) > 146

    # 3. kappa: Module-SIS at the largest bound any extraction needs, the light chain's
    # (`V1LaneFoldChain`), by the lattice estimator in the paper's convention (check_table5) and in
    # ADPS16's models.
    check_table5()
    T, L, B = N * box[1], 64, 1
    fold_out = L * T * B                               # 8192
    chain_gamma = fold_out + L * T * B                 # 16384
    chain_msis = 2 * (4 * T) * chain_gamma             # Lean's chainMSIS, 16 L T^2 B
    fold_msis = 2 * 2 * (2 * T) * fold_out             # Lean's foldMSIS, HFoldExtraction at k = 1
    bind_msis = 6 * T * fold_out                       # Lean's bindMSIS
    first_node = 6 * T * (fold_out + (L - 1) * T * B)  # V1LaneFoldChain: a run's first node
    assert (T, fold_out, chain_gamma) == (128, 8192, 16384)
    assert (fold_msis, chain_msis, bind_msis, first_node) == (8388608, 16777216, 6291456, 12484608)
    assert v1_bounds() == {"fold": fold_msis, "chain": chain_msis, "binding": bind_msis,
                           "node": first_node}
    assert first_node <= chain_msis == max(v1_bounds().values())
    assert KEY_WIDTH == 2**LZ
    by_rank = {i["kappa"]: {model: r["bits"] for model, r in i["l2"].items()}
               for i in estimates("v1") if i["name"].startswith("v1, chain,")}
    assert sorted(by_rank) == list(range(11, 22))
    print(f"MSIS bound {chain_msis} = 2^{log2(chain_msis):.2f}, m = 2^{LZ} ring elements of N = 64 "
          f"coefficients, v1's key, by the lattice estimator")
    print(f"{'kappa':>5} {'default':>8} {'ADPS16 classical':>17} {'ADPS16 quantum':>15}")
    for kappa, r in sorted(by_rank.items()):
        print(f"{kappa:>5} {r['default']:8.2f} {r['adps16_classical']:17.2f} {r['adps16_quantum']:15.2f}")
    smallest = {model: min(k for k, r in by_rank.items() if r[model] >= TARGET) for model in by_rank[17]}
    assert smallest == {"default": 13, "adps16_classical": 15, "adps16_quantum": 16}
    # kappa rests on the chain's bound. On v1's key of 2^19 kappa = 16 is the smallest rank at 120
    # bits in all three models, 126.14 in ADPS16 quantum, the target shared with SuperNeo
    # (DR-024), and it meets 120 on every one of v1's bounds. v1 keeps kappa = 17, sized at 2^21
    # (DR-030, DR-033 item 3), where kappa = 16 gave 116.60; a smaller rank is the owner's call.
    kappa = 17
    assert kappa == max(smallest.values()) + 1
    assert by_rank[kappa] == {"default": 177.4, "adps16_classical": 151.26, "adps16_quantum": 137.27}
    assert by_rank[16]["adps16_quantum"] == 126.14
    assert all(r["bits"] >= TARGET for i in estimates("v1") if i["kappa"] == 16
               for r in i["l2"].values())
    print(f"kappa = {kappa}: {by_rank[kappa]['adps16_quantum']:.2f} bits in ADPS16 quantum at "
          f"m = 2^{LZ}; the smallest at {TARGET} there is {smallest['default']} (default), "
          f"{smallest['adps16_classical']} (ADPS16 classical), {smallest['adps16_quantum']} "
          f"(ADPS16 quantum)")
    for i in estimates("v1"):
        if i["kappa"] == kappa and i["name"].endswith(f"m = 2^{LZ}"):
            assert all(r["bits"] >= TARGET for r in i["l2"].values()), i["name"]
    check_lean((LZ, S, DEG, 2, *box), kappa, fold_msis, chain_msis)

    # 4. Sizes at v1's profile.
    ring_bytes = N * 8
    assert ring_bytes == 512
    print(f"ring element {ring_bytes} bytes; commitment kappa N = {kappa * N} field elements")

    # 5. Poseidon2: capacity 4 elements of log2 q bits.
    assert 4 * log2(Q) / 2 >= TARGET
    print(f"Poseidon2 sponge: capacity {4 * log2(Q):.2f} bits, "
          f"{4 * log2(Q) / 2:.2f}-bit generic collision security")

    # 6. DR-011's key: a key element keeps the stream's 8-byte words below q, the first 64. A word
    # is rejected with p = 59/2^64, so a kept word is exactly uniform below q (Lean's count_reject).
    # SHAKE128's rate is 21 words, so 64 coefficients need at least 4 blocks, 84 words; an element
    # falls back to a 0 coefficient only when 21 or more of them are rejected.
    reject = Fraction(2**64 - Q, 2**64)
    words = 21 * -(-N // 21)
    assert words == 84
    fallback = sum(comb(words, k) * reject**k * (1 - reject) ** (words - k)
                   for k in range(words - N + 1, words + 1))
    whole_key = fallback * kappa * 2**LZ
    assert bits(fallback) > 1000 and bits(whole_key) > 1000
    print(f"key: a word is rejected with 2^-{bits(reject):.2f}; with {words} words an element falls "
          f"back with 2^-{bits(fallback):.1f}, the whole key with 2^-{bits(whole_key):.1f}")


if __name__ == "__main__":
    main()
