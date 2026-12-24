"""The cost of the lattice attack on Module-SIS, computed: an implementation independent of the
lattice estimator.

Plain Python, standard library only, at 60 significant digits. For SIS in the l2 norm with `n` rows,
modulus `q`, `m` columns and bound `B`, the attack the lattice estimator runs (its
`SISLattice.cost_euclidean`, at the commit `msis_estimates.json` records) is:

* the sublattice dimension `d = min(floor(sqrt(n log2 q / log2 delta*)), m)` with
  `log2 delta* = (log2 B)^2 / (4 n log2 q)`;
* the root-Hermite factor it needs, `log2 delta = (log2 B - (n/d) log2 q) / (d - 1)`;
* the block size, the smallest `beta >= 40` with `delta(beta) <= delta`, where
  `delta(beta) = (beta/(2 pi e) (pi beta)^(1/beta))^(1/(2(beta - 1)))` (the geometric series
  assumption with the Gaussian heuristic);
* the attack applies when `beta <= d` and `B > min(sqrt(n ln q), sqrt(d) q^(n/d))`;
* its cost under three models: ADPS16's core-SVP `2^(0.292 beta)` classical and `2^(0.265 beta)`
  quantum, and the estimator's default MATZOV, `d^3 + C^2 max(d - beta, 1) 2^(a (beta - f) + b)`
  with `C = 1/(1 - 2^-a)`, Ducas's dimensions for free `f = beta ln(4/3) / ln(beta/(2 pi e))`, and
  `a, b` the estimator's fit of list-decoding sieving (AGPS20 with MATZOV22's fix, read from the
  estimator's `reduction.py`).

Every number here is a value of these formulas, which are a model of the best known attacks, not a
proof of hardness. The block size is certified: `delta(beta - 1) > delta >= delta(beta)` at 60
digits, with the margins printed.

The script rebuilds every instance of `msis_estimates.json` the way `msis_estimates.py` builds it
and asserts that the block size, the dimension and each model's bits agree with the estimator's run.
SuperNeo's instance and the paper's Table 5 calibrate the method. The instances named "v1, …" are
v1's (`v1_estimator_instances`), so the numbers printed below are the estimator's own. It reads
v1's instance from `vectors/params/v1.json`, which Lean emits from `Params.v1`: κ = 17 and a key of
2^19 ring elements, DR-030's step on the lane cube at DR-033's key (item 5). It prints the largest
bound, the chain's 16,777,216 (Lean's `V1LaneFoldChain`), by rank at v1's key, and v1's four
bounds at κ - 1 and v1's rank on v1's key.

Run: `python3 paper/checks/msis_cost.py`.
"""
import json
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 60
HERE = Path(__file__).resolve().parent
LEAN = json.loads((HERE.parents[1] / "vectors" / "params" / "v1.json").read_text())
ESTIMATES = json.loads((HERE / "msis_estimates.json").read_text())
GOLDILOCKS = 2**64 - 2**32 + 1
KEY_WIDTH = int(LEAN["msis"]["chain"]["m"])    # v1's key, in ring elements
assert KEY_WIDTH == 2**19


def _pi():
    """pi to the context's precision (the `decimal` module's recipe)."""
    getcontext().prec += 2
    three = Decimal(3)
    lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
    while s != lasts:
        lasts = s
        n, na = n + na, na + 8
        d, da = d + da, da + 32
        t = (t * n) / d
        s += t
    getcontext().prec -= 2
    return +s


PI, E, LN2 = _pi(), Decimal(1).exp(), Decimal(2).ln()
MATZOV_A = Decimal("0.29613500308205365")    # list_decoding-classical, MATZOV.NN_AGPS
MATZOV_B = Decimal("20.387885985467914")
CORE_SVP = {"adps16_classical": Decimal("0.2920"), "adps16_quantum": Decimal("0.2650")}


def log2(x):
    return Decimal(x).ln() / LN2


def delta(beta):
    """The root-Hermite factor of BKZ-beta, for beta > 40 (the estimator's `_delta`)."""
    b = Decimal(beta)
    return ((b / (2 * PI * E)) * (PI * b) ** (1 / b)) ** (1 / (2 * (b - 1)))


def block_size(target):
    """The smallest beta in [40, 2^16] with delta(beta) <= target, or None."""
    if delta(40) < target:
        return 40
    lo, hi = 40, 2**16
    if delta(hi) > target:
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if delta(mid) <= target:
            hi = mid
        else:
            lo = mid
    return hi


def sis_l2(n, q, m, bound):
    """The lattice attack on SIS_l2(n, q, m, bound): the block size, the dimension, whether it
    applies, the margins of the block size, and the bits of each cost model."""
    lq, lb = log2(q), log2(bound)
    assert bound < q, "SIS is trivial"
    d = min(int((n * lq / (lb * lb / (4 * n * lq))).sqrt()), m)
    target = 2 ** ((lb - Decimal(n) / d * lq) / (d - 1))
    beta = block_size(target) if target >= 1 else None
    applies = beta is not None and beta <= d
    if not applies:
        beta = d
    # min(sqrt(n ln q), sqrt(d) q^(n/d)), compared in logarithms
    ln_q = Decimal(q).ln()
    lower = min(((n * ln_q).ln() / 2), (Decimal(d).ln() / 2 + Decimal(n) / d * ln_q))
    applies = applies and Decimal(bound).ln() > lower
    margins = (delta(beta - 1) / target - 1, 1 - delta(beta) / target) if beta > 40 else None
    bits = {model: c * beta for model, c in CORE_SVP.items()}
    C = 1 / (1 - 2 ** -MATZOV_A)
    f = max(Decimal(beta) * (Decimal(4) / 3).ln() / (Decimal(beta) / (2 * PI * E)).ln(), Decimal(0))
    rop = Decimal(d) ** 3 + C * max(d - beta, 1) * C * 2 ** (MATZOV_A * (beta - f) + MATZOV_B)
    bits["default"] = log2(rop)
    return {"beta": beta, "d": d, "applies": applies, "margins": margins,
            "bits": bits if applies else None}


PARANOID = Decimal("0.2075")    # ADPS16 paranoid core-SVP, and the sieve's output count 2^(0.2075 beta)
SQRT_4_3 = (Decimal(4) / 3).sqrt()
# erf's Taylor series cancels about x^2 log10 e digits, and erfc(8) m / ln 2 is below 2^-70 bits
# for every m this module evaluates, so the attack is granted certain success above the cutoff.
ERFC_CUTOFF = Decimal(8)


def erfc(x):
    """1 - erf(x) at the context's precision, from erf's Taylor series (x below ERFC_CUTOFF)."""
    x = Decimal(x)
    term, total, k = x, x, 0
    while True:
        k += 1
        term *= -x * x / k
        step = term / (2 * k + 1)
        if Decimal(k) > x * x and total + step == total:
            break
        total += step
    return 1 - 2 * total / PI.sqrt()


def log2_first_gs_norm(beta, n, q):
    """log2 of the first Gram-Schmidt norm of a BKZ-beta basis of a q-ary lattice of volume q^n
    whose dimension exceeds the Z-shape's slope.

    The slope `log2 ||b*_i|| = log2 r0 - 2 i log2 delta(beta)` runs from `r0` down to the
    unit-vector tail, so its length is `log2 r0 / (2 log2 delta)` and the volume identity
    `(log2 r0)^2 / (4 log2 delta) = n log2 q` fixes `r0`. The slope must fit: `r0 < q`, else
    q-vectors survive and this model does not apply.
    """
    return 2 * (Decimal(n) * log2(q) * log2(delta(beta))).sqrt()


def sis_linf(n, q, m, bound):
    """The lattice attack on SIS_linf(n, q, m, bound): the coefficient-l_inf instance priced in
    its own norm, with no Euclidean relaxation.

    One BKZ-beta run on the whole q-ary lattice ends in a sieve that outputs
    `N = 2^(0.2075 beta)` vectors of norm `sqrt(4/3) r0(beta)`. The Gaussian heuristic models
    each as `m` i.i.d. `N(0, sigma^2)` coordinates with `sigma = sqrt(4/3) r0 / sqrt(m)`, so one
    of them solves the instance when `log2 N + m log2 erf(bound / (sigma sqrt 2)) >= 0`. The
    block size is the smallest beta that meets it; the dimension is the full `m`.

    The experiment follows the lattice estimator's SIS `l_inf` small-box model, valid while
    `m bound^2 <= q^2`; `applies` reports it. Note: unlike `sis_l2`, this `sis_linf` formula has
    not yet been cross-checked in-repo against `malb/lattice-estimator` (`norm=oo`) in Sage
    (see DR-049). Dropping columns (`d < m`) was checked numerically across all `key30` and
    `key28` instances and never lowers `beta` (max reduction = 0). Unlike
    `sis_l2(n, q, m, bound sqrt m)` this charges the attacker for every coordinate it must keep
    inside the box, and unlike `sis_l2(n, q, d, bound sqrt d)` over `d <= m` it does not force the
    solution's support into a sublattice.
    """
    lq, lm = log2(q), log2(m)
    assert bound < q, "SIS is trivial"
    small_box = m * bound * bound <= q * q

    def log2_expected_solutions(beta):
        log_r0 = log2_first_gs_norm(beta, n, q)
        if log_r0 >= lq:
            return None
        log_sigma = log2(SQRT_4_3) + log_r0 - lm / 2
        x = Decimal(bound) / (2 ** log_sigma * Decimal(2).sqrt())
        per_coordinate = Decimal(0) if x >= ERFC_CUTOFF else log2(1 - erfc(x))
        return PARANOID * Decimal(beta) + Decimal(m) * per_coordinate

    lo, hi = 40, 2**16
    top = log2_expected_solutions(hi)
    beta = None
    if top is not None and top >= 0:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            value = log2_expected_solutions(mid)
            if value is None or value < 0:
                lo = mid
            else:
                hi = mid
        beta = hi
    applies = beta is not None and small_box and beta <= m
    if not applies:
        return {"beta": beta, "d": m, "applies": False, "small_box": small_box, "bits": None}
    bits = {model: c * beta for model, c in CORE_SVP.items()}
    bits["adps16_paranoid"] = PARANOID * beta
    C = 1 / (1 - 2 ** -MATZOV_A)
    f = max(Decimal(beta) * (Decimal(4) / 3).ln() / (Decimal(beta) / (2 * PI * E)).ln(), Decimal(0))
    rop = Decimal(m) ** 3 + C * max(m - beta, 1) * C * 2 ** (MATZOV_A * (beta - f) + MATZOV_B)
    bits["default"] = log2(rop)
    return {"beta": beta, "d": m, "applies": True, "small_box": small_box,
            "margins": (log2_expected_solutions(beta), log2_expected_solutions(beta - 1)),
            "bits": bits}


# The paper's Table 5 (lines 790-803): witness GiB, k, log2 q, kappa, log2 B_MSIS.
TABLE5 = [(0.108, 1, 64, 54, 53.2), (0.108, 2, 120, 58, 75.2), (0.108, 3, 192, 59, 96.5),
          (1.0, 1, 64, 57, 54.5), (1.0, 2, 128, 56, 76.5), (1.0, 3, 200, 58, 97.8)]


def instances():
    """`msis_estimates.py`'s instances, built the same way: name, rows, q, columns, l2 bound."""
    yield "SuperNeo Appendix B.2", 18 * 54, GOLDILOCKS, 2**30, 8 * 216 * 2**14 * Decimal(2**30).sqrt()
    for gib, k, lq, kappa, lb in TABLE5:
        columns = int(2**24.4 * 32 * gib / 0.108)
        yield (f"ProtogaLattice Table 5, {gib} GiB, k = {k}", kappa * 32, 2**lq, columns,
               2 ** Decimal(str(lb)))
    for name, kappa, beta, width in v1_estimator_instances():
        yield (name, *v1_instance(kappa, beta, width))


def v1_estimator_instances():
    """v1's instances that `msis_estimates.py` runs through the estimator, from Lean's numbers: the
    largest bound, the chain's, by rank from kappa - 6 to kappa + 4, then the fold's, the binding
    route's and a run's first node's bounds at kappa - 1 and kappa, all at v1's KEY_WIDTH. Each is
    a name, a rank, an l_inf bound and a key width in ring elements."""
    kappa = int(LEAN["msis"]["chain"]["kappa"])
    bounds = v1_bounds()
    for k in range(kappa - 6, kappa + 5):
        yield f"v1, chain, kappa = {k}, m = 2^{KEY_WIDTH.bit_length() - 1}", k, bounds["chain"], KEY_WIDTH
    for k in (kappa - 1, kappa):
        for use, beta in bounds.items():
            if use != "chain":
                yield f"v1, {use}, kappa = {k}, m = 2^{KEY_WIDTH.bit_length() - 1}", k, beta, KEY_WIDTH


def v1_instance(kappa, beta=None, m=None):
    """v1's MSIS instance at rank kappa from Lean's numbers, the whole width: by default the
    chain's bound and v1's KEY_WIDTH."""
    i = {k: int(v) for k, v in LEAN["msis"]["chain"].items()}
    columns = (m or KEY_WIDTH) * i["N"]
    return kappa * i["N"], i["q"], columns, (beta or i["beta"]) * Decimal(columns).sqrt()


def v1_bounds():
    """v1's four l_inf bounds from Lean's numbers: the fold's 8 T gamma, the chain's 16 L T^2 B,
    within which every node of a run's extraction lies (`V1LaneFoldChain`), the largest, the
    binding route's 6 T gamma (`bindMSIS`), with gamma = L T B the fold's output bound, and a run's
    first node's 6 T (gamma + (L - 1) T B), the largest node bound of `V1LaneFoldChain`."""
    w = [int(x) for x in LEAN["words"]]
    T, L, B = w[11], w[8], w[9]
    gamma = L * T * B
    fold = int(LEAN["msis"]["fold"]["beta"])
    assert fold == 8 * T * gamma
    bounds = {"fold": fold, "chain": int(LEAN["msis"]["chain"]["beta"]), "binding": 6 * T * gamma,
              "node": 6 * T * (gamma + (L - 1) * T * B)}
    assert bounds["chain"] == 16 * L * T**2 * B and max(bounds.values()) == bounds["chain"]
    return bounds


CHAIN = v1_bounds()["chain"]


def main():
    recorded = {i["name"]: i for i in ESTIMATES["instances"]}
    names = []
    worst = Decimal(1)
    for name, n, q, m, bound in instances():
        got, want = sis_l2(n, q, m, bound), recorded[name]["l2"]
        assert got["applies"], name
        for model, r in want.items():
            assert (got["beta"], got["d"]) == (r["beta"], r["d"]), (name, model, got, r)
            assert abs(got["bits"][model] - Decimal(str(r["bits"]))) <= Decimal("0.005"), \
                (name, model, got["bits"][model], r["bits"])
        worst = min(worst, *got["margins"])
        names.append(name)
    assert sorted(names) == sorted(recorded), "the instances differ from msis_estimates.json"
    print(f"msis_cost: {len(names)} instances agree with the lattice estimator's run "
          f"({ESTIMATES['estimator_commit'][:8]}) on the block size, the dimension and three models' "
          f"bits; smallest block-size margin {float(worst):.2e}")
    v1_kappa = int(LEAN["msis"]["chain"]["kappa"])
    header = (f"{'kappa':>5} {'beta':>5} {'d':>5} {'default':>8} {'core-SVP classical':>19} "
              f"{'core-SVP quantum':>17}")

    def row(first, r):
        b = r["bits"]
        return (f"{first:>5} {r['beta']:>5} {r['d']:>5} {float(b['default']):8.2f} "
                f"{float(b['adps16_classical']):19.2f} {float(b['adps16_quantum']):17.2f}")
    bounds = v1_bounds()
    print(f"v1's largest bound, the chain's {bounds['chain']}, from Lean, m = 2^{KEY_WIDTH.bit_length() - 1}, "
          f"N = {LEAN['msis']['chain']['N']}, by rank ({v1_kappa} is v1's):")
    print(header)
    for kappa in range(v1_kappa - 6, v1_kappa + 5):
        print(row(kappa, sis_l2(*v1_instance(kappa, bounds["chain"]))))
    for k in (v1_kappa - 1, v1_kappa):
        print(f"v1's four bounds at kappa = {k}, m = 2^{KEY_WIDTH.bit_length() - 1}:")
        print(f"{'bound':>18} {'log m':>5} " + header[6:])
        for use, beta in bounds.items():
            r = sis_l2(*v1_instance(k, beta))
            assert r["applies"], use
            print(f"{use + ' ' + str(beta):>18} " + row(KEY_WIDTH.bit_length() - 1, r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
