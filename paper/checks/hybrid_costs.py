"""DR-030's cost model: the hybrid witness encoding, priced at kappa = 17 and steps of 2^21.

Prints and asserts every number that `paper/decisions/DR-030-hybrid-encoding.md` marks "computed",
and checks that the record's text cites each of them. The checks marked `cited=False` reproduce
Lean's sizes and H0's own figures, so that the inputs are known to be copied right.
Standard library only. Run: `python3 -I paper/checks/hybrid_costs.py`.

The hybrid is v1's step: its rank, its proof, its accumulator and the digest's calls are asserted
against Lean's `vectors/params/v1.json` and `V1LaneSpongeCalls`, at v1's key of 2^19 since DR-033's
item 5. The record prices steps of 2^21, its size. What the record calls
today is the step it replaced, the stacked step on the position cube at kappa = 16 and 2^20
(DR-028, DR-031), whose F' sizes are Lean's at the commits named below.

Sources of the inputs, named beside each constant:
* "Lean" is a definition or theorem in `formal/`, at 7cf9457 for kappa = 18 and at 56ecb8e for
  kappa = 16 (DR-031). This script reimplements the size formulas it cites and asserts Lean's
  values for them.
* "Lean census" is `formal/scripts/memory_census.lean` at f109ae0, which counts DR-029's memory
  block by kind of column from Lean's own row and word lists (`Rows.memoryRows`, `Words.memoryCount`).
* "H0" is the hybrid encoding's kernel bench of 2026-11-20, a throwaway crate on b1e5b00's pgl-arith
  that is not committed. Its numbers are all-core medians of 7 reps of set c, on the owner's Mac mini,
  an Apple M5 Pro, at 18 threads with DIT on, at 1-minute load 2.5 to 4.1 with the Lima VM at 1 to 2 cores (one
  sum-check rep at 6.7). Each kernel's output was asserted equal to a slow reference.
* "census" is Starstream's column census of 2026-11-20, computed from S4's transliterations of
  SuperNeo e57744b and Starstream 5f5e305 (DR-029, S4). It ran no Rust. Its memory step is
  SuperNeo's, so this script takes the application from it and the memory from the Lean census.
* "DR-029" and the others are the records, read.
"""
import json
import re
import sys
from decimal import Decimal
from math import ceil, log2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from msis_cost import CHAIN, sis_l2  # noqa: E402

US, NS = 1e-6, 1e-9
Q = 2**64 - 59
N = 64                       # ring degree (DR-022)
KAPPA = 17                   # v1's rank since this record: a key of 2^21 ring elements at 120 bits
KAPPA_TODAY = 16             # the stacked step's rank (DR-031)
L0, S, L2, T_ROWS, B, DEG = 6, 4, 3, 1, 2, 7   # coefficient variables, matrices, lambda, t, b, degree
STEP_LHI = 21                # the record's step: a key of 2^21 ring elements
V1_LHI = 19                  # v1's key since DR-033's item 5, SuperNeo's compression key
TODAY_LHI = 20               # the stacked step's one size, 2^20 positions (DR-028)
# Lean's v1 (vectors/params/v1.json): the hybrid's rank, key, proof and accumulator.
LEAN = json.loads((Path(__file__).resolve().parents[2] / "vectors" / "params" / "v1.json").read_text())
assert (int(LEAN["words"][2]), int(LEAN["words"][3])) == (KAPPA, 2**V1_LHI)
assert all(int(LEAN["msis"][use]["kappa"]) == KAPPA and int(LEAN["msis"][use]["m"]) == 2**V1_LHI
           for use in ("fold", "chain"))

# ---- F' at each rank (Lean), and the census of its witness ---------------------------------------
# cols: a block's first own column (Lean v1StackFirstColumn), F''s live columns with its inputs.
# first_row: a block's first row (Lean v1StackFirstRow). rows: Lean StackFPrimeSized.
# kappa = 18 at 7cf9457; kappa = 16 at 56ecb8e, as DR-031 states its block's room,
# 956,895 columns and 960,006 rows of 2^20.
FP = {18: dict(cols=97_523, first_row=94_156, rows=94_148),
      16: dict(cols=2**20 - 956_895, first_row=2**20 - 960_006, rows=88_562)}
# Measured on steps 2 and 3 of the golden v1 run at b1e5b00, kappa = 18, each column's largest |centre|:
FP_SMALL, FP_MID, FP_FULL_18 = 3_031, 994, 93_498   # values in {-1,0,1}; 2 to 6 digits; 33 to 41 digits
FP_ENTRIES = 6_170_000       # F''s matrix entries, the same count
assert FP_SMALL + FP_MID + FP_FULL_18 == FP[18]["cols"]

# ---- Starstream's census, one SuperNeo step of each kind (census) ----------------------------
# low: every memory slot read-only (entries local); high: none read-only (entries uniform).
# fields: group c, field values. flags, ranges, memory: group a, bits by meaning. dead: bits no row reads.
CENSUS = {
    "micro": {
        "low": dict(fields=681_151, flags=964_800, ranges=1_747_200, memory=960_025, dead=511_616,
                    rows=4_661_105, entries=40_222_473),
        "high": dict(fields=681_151, flags=964_800, ranges=1_747_200, memory=960_025, dead=306_816,
                     rows=5_086_705, entries=44_680_073)},
    "small": {
        "low": dict(fields=710_775, flags=810_432, ranges=1_467_648, memory=1_109_272, dead=429_696,
                    rows=4_351_464, entries=40_242_621),
        "high": dict(fields=710_775, flags=810_432, ranges=1_467_648, memory=1_109_272, dead=257_664,
                     rows=4_708_968, entries=43_987_005)},
    "inter": {
        "low": dict(fields=74_703, flags=1_024, ranges=50_768, memory=105_221, dead=20_942,
                    rows=228_463, entries=3_012_046),
        "high": dict(fields=74_703, flags=1_024, ranges=50_768, memory=105_221, dead=5_070,
                     rows=246_607, entries=3_134_910)},
}
# The census's memory step, SuperNeo's (census): its words, locals, product columns and
# permutations are field values; its permutation is 150 columns, 150 rows and 150 * 63 entries.
CENSUS_MEMORY = {
    "micro": dict(words=136_561, locals=151, extra=104_495, perms=1_163,
                  low=dict(rows=1_034_787, entries=7_520_804, dead=204_800),
                  high=dict(rows=1_245_987, entries=8_762_404, dead=0)),
    "small": dict(words=152_945, locals=151, extra=125_999, perms=1_391,
                  low=dict(rows=1_243_170, entries=8_859_936, dead=172_032),
                  high=dict(rows=1_420_578, entries=9_902_880, dead=0)),
    "inter": dict(words=15_073, locals=151, extra=12_527, perms=172,
                  low=dict(rows=120_527, entries=853_092, dead=15_872),
                  high=dict(rows=136_895, entries=949_316, dead=0)),
}
PERM_COLS, PERM_ENTRIES = 150, 150 * 63
# DR-029's memory block at each step (Lean census). "lean" is the block at c4285b9, every product
# two squares (the census at af3097d); "one-row" is Lean's compile since H8, which writes a product
# of two linear forms, and z - x*y*y, in one row each (the census at 37e84f9, before DR-032).
LEAN_MEMORY = {
    "micro": {"lean": dict(aligned=967_937, lanes=3_091_273, columns=3_931_210, rows=3_975_979, entries=37_468_341),
              "one-row": dict(aligned=852_707, lanes=1_017_623, columns=1_819_130, rows=1_863_899, entries=27_816_876)},
    "small": {"lean": dict(aligned=1_104_537, lanes=3_489_094, columns=4_491_487, rows=4_523_712, entries=42_993_422),
              "one-row": dict(aligned=1_007_739, lanes=1_157_654, columns=2_122_385, rows=2_154_610, entries=32_511_756)},
    "inter": {"lean": dict(aligned=114_275, lanes=332_525, columns=437_376, rows=441_313, entries=4_443_606),
              "one-row": dict(aligned=105_317, lanes=108_691, columns=211_032, rows=214_969, entries=3_447_515)},
}
INTER_MERGE = 8              # Starstream's 8 interleaving steps a segment (DR-029, read)
# Today's split of a segment into our steps (S4): the step count divides the segment's cells.
MICRO_CELLS, SMALL_CELLS = 2_304, 5_120

# ---- whole-fold rates at b1e5b00 ----------------------------------------------------------------
FIXED = 0.10                 # s a fold, DR-029 (computed from the medians of a toy and a full step)
PER_COL = 2.2 * US           # a live column, the cost model's rate at b1e5b00 (computed from profiles)
ENTRY_PASSES = 0.16          # s of a full step's fold in passes over the cells (profile, measured)
# Live columns in the rank-18 `bits` workload, before the lane layout changed.
# https://github.com/LFDT-Nightstream/Nightstream/blob/1176b3104c7314fec9dcf7ea6399e9f09c356846b27697fc4a8be32fe34e4b4f/crates/DESIGN-HISTORY.md?plain=1#L790-L800
FULL_STEP_COLS = 1_048_511
TILES_SAVE = 0.45 * US       # the commitment's tiles, a live column (DR-029, from measured medians)
FULL_STEP_FOLD = {"b1e5b00": 2.53, "tiles": 2.04}   # s, a full step's fold, medians (DR-029, measured)
# DR-031's runs of kappa = 18 against 16 with the tiles, same block, 5 alternated pairs at load 3.2 to
# 17.7 (measured): medians, and the four pairs' range of the fall.
KAPPA_FOLDS = {"bits": (2.104, 1.990, (0.060, 0.186)), "toy": (0.264, 0.240, (0.021, 0.030))}

# ---- H0's kernels, ns a unit, all cores ----------------------------------------------------------
CLAIMS = {"b1e5b00": 547.56, "tiles": 400.73}   # a block's 16 claim products, forms 1a and 1b
TWIST, TWIST_CHECK = 777.15, 37.59              # 16 twisted copies (2e), the check's additions in it
FULL_READ = 31.07                               # a full element's 8 twisted readings (2c)
COMMIT = {"3a": 1614.13, "3b": 1227.01, "3d": 847.68}   # blinded b1e5b00, blinded tiles, unblinded tiles
KEYS = {18: 361.21, 19: 377.80}                 # the key alone, at 18 and 19 elements a column
# A row's F and twisted term, then its bind, in each of the 6 coefficient rounds.
COEF_ROUND_ROW = [(4.59, 1.34), (8.40, 0.93), (4.24, 0.62), (2.21, 0.47), (1.14, 0.36), (0.63, 0.31)]
ENTRY_PASS = {"local": 0.57 + 0.17, "uniform": 3.06 + 0.92}   # passes A and B, an entry

# ---- the earlier estimate of a packed block (the hybrid analysis, before H0) ---------------------
RQ_PRODUCT = (1.13 * US, 1.48 * US)   # one ring product, one core (DR-029, measured)
SHIFT_ADD = 0.378 * US                # one ternary shift-add, one core (measured)
CORES_ASSUMED = 17



RECORD = (Path(__file__).resolve().parents[1] / "decisions" / "DR-030-hybrid-encoding.md").read_text()
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def say(label, got, want, cited=True):
    """Assert a computed value. A cited one's every number must also appear in DR-030's text."""
    assert got == want, f"{label}: computed {got!r}, expected {want!r}"
    missing = [n for n in NUMBER.findall(str(want)) if n not in RECORD] if cited else []
    assert not missing, f"{label}: DR-030 does not cite {missing}"
    print(f"{label}: {got}")


def rng(a, b, fmt=".2f"):
    lo, hi = f"{min(a, b):{fmt}}", f"{max(a, b):{fmt}}"
    return lo if lo == hi else f"{lo} to {hi}"


def sep(n):
    return f"{n:,}"


# ==== F''s sizes (Lean's size formulas, reimplemented) ============================================
RATE = 12


def calls(ops):
    """RoK.Duplex.callsFrom from (0, last): permutation calls of a list of sponge operations."""
    a, s, n = 0, RATE, 0
    for op, k in ops:
        for _ in range(k):
            if op == "absorb":
                n, a = (n + 1, 1) if a == RATE else (n, a + 1)
            else:
                n, a, s = (n + 1, 0, 1) if s == RATE else (n, a, s + 1)
        if op == "absorb":
            s = RATE
    return n


def hash_calls(n, m):
    return calls([("absorb", n), ("squeeze", m)])


def step_calls(kappa, l1, kl, w=4):
    """stackStepCalls: the statement, alpha, beta_lo, gamma, the rounds, values, lambda, claims, F."""
    kh = max(2 * B, DEG + 1)
    ops = [("absorb", 4), ("absorb", 1), ("absorb", 4), ("absorb", kappa * N), ("absorb", 2 * w),
           ("squeeze", 2 * (L0 + l1)), ("squeeze", 2 * L0), ("squeeze", 2)]
    ops += [x for _ in range(L0) for x in (("absorb", kl * 2), ("squeeze", 2))]
    ops += [x for _ in range(l1) for x in (("absorb", kh * 2), ("squeeze", 2))]
    J = S + 2
    ops += [("absorb", 4 * J), ("squeeze", 2 * L2), ("absorb", 4 * N), ("squeeze", 5), ("squeeze", 5),
            ("absorb", T_ROWS * N), ("squeeze", 5), ("squeeze", 5)]
    return calls(ops)


def acc_len(kappa, point):
    """stackAccLen with the carried point of `point` elements of E."""
    return (kappa + 2 + T_ROWS + 2) * N + 2 * point + 2 * (L0 + L2 + S + 1)


def acc_len_dense(kappa, point):
    """The accumulator on the lane cube (Lean laneCf, laneMult): the multiplier of each matrix
    claim is a vector K_l of N elements of E, so the multipliers take lambda and mu_0 and the S
    vectors K_l in place of DR-027's (r_lo, lambda, mu)."""
    return (kappa + 2 + T_ROWS + 2) * N + 2 * point + 2 * (L2 + 1) + 2 * S * N


def values_size(l1, kl, eq_a, pub_vars, pub=8, terms=48):
    """stackValuesSize, with the round messages' coefficient-round length kl, the e_a tables over
    eq_a variables, and the public term over pub_vars variables (F''s 8 public cells)."""
    msgs = L0 * kl + l1 * max(2 * B, DEG + 1)
    s1, e2 = S + 1, 2 * N - 1
    return (6 * (2**L0 - 1) * 3 + 2 * e2 * (2**T_ROWS - T_ROWS - 1) + 6 + (2 * e2 + 6 * N) + 6 + 6 * msgs
            + 6 * (2 * B - 2) + 6 * pub_vars * pub + terms + 6 + 6 * (2 * (L0 + l1) - 1) + 12
            + 6 * (2**L2 - 1) * 2 + 6 * s1 * (N + 1) + 2 * e2 * s1 * 2
            + s1 * 2 * (2 * e2 + 2 * e2 + 6 * N) + 2 * 6 * (2 * eq_a - 1) + s1 * 12)


def fprime_size(kappa, hybrid, l1, guard=6, zw=4, w=4):
    """stackVerifierCols and Rows, then stackFPrimeCols and Rows: the guard, two digests, the
    verifier, the scaling, two state hashes and, in rows only, the checks. Each is (columns, rows)."""
    kl = 8 if hybrid else 2 * B
    point = L0 + l1 if hybrid else l1
    shared = (150 * step_calls(kappa, l1, kl) + values_size(l1, kl, point, point)
              + 2 * (2 * N - 1) * (kappa + 2 + 5 * T_ROWS - 3))
    verifier = (shared + 4 * 616 + 2 * 6 * (S + 2), shared + 4 * 628 + 2 + 2 * (6 * (S + 2) + 2))
    rest = 2 * 150 * hash_calls(acc_len(kappa, point), 4) + acc_len(kappa, point) \
        + 2 * 150 * hash_calls(4 + 1 + zw + zw + 4, w)
    total = (3 + guard + verifier[0] + rest, 4 + guard + verifier[1] + rest + zw + 3 * w)
    return dict(verifier=verifier, total=total)


def fp_at(kappa, hybrid, l1):
    """F''s live columns with its inputs, two accumulators and 366 more (inferred: the form fits
    Lean's columns at both ranks), its rows, and its columns of 33 to 41 digits. The columns that
    kappa, the hybrid or the size adds or removes are hash states, ring products, commitments and
    point coordinates, all field values (inferred)."""
    point = L0 + l1 if hybrid else l1
    cols_, rows = fprime_size(kappa, hybrid, l1)["total"]
    live = cols_ + 2 * acc_len(kappa, point) + 366
    return dict(cols=live, rows=rows, first_row=rows + 8, full=FP_FULL_18 - (FP[18]["cols"] - live))


assert all(fp_at(k, False, 20)[x] == FP[k][x] for k in (16, 18) for x in ("cols", "rows", "first_row"))


# ==== 1. The layout and the step ================================================================
def bits(c):
    return c["flags"] + c["ranges"] + c["memory"] - c["dead"]


def app(kind, bound):
    """The census's step less its memory step: the application's field values, bits, rows, entries."""
    c, m = CENSUS[kind][bound], CENSUS_MEMORY[kind]
    mb = m[bound]
    return dict(fields=c["fields"] - (m["words"] + m["locals"] + m["extra"] + m["perms"] * PERM_COLS),
                bits=c["flags"] + c["ranges"] - (c["dead"] - mb["dead"]),
                rows=c["rows"] - (mb["rows"] + m["perms"] * PERM_COLS),
                entries=c["entries"] - (mb["entries"] + m["perms"] * PERM_ENTRIES))


def step_parts(kind, bound, memory):
    """A SuperNeo step's field values, lanes, today's columns, rows and entries: the census's
    whole step for "census", else the application with Lean's memory block."""
    if memory == "census":
        c = CENSUS[kind][bound]
        return dict(fields=c["fields"], lanes=bits(c), columns=c["fields"] + bits(c), rows=c["rows"],
                    entries=c["entries"])
    a, m = app(kind, bound), LEAN_MEMORY[kind][memory]
    return dict(fields=a["fields"] + m["aligned"], lanes=a["bits"] + m["lanes"],
                columns=a["fields"] + a["bits"] + m["columns"], rows=a["rows"] + m["rows"],
                entries=a["entries"] + m["entries"])


def hybrid_shape(kind, bound, fp, memory):
    """A segment as one step: full elements, packed blocks, rows and entries, F' included."""
    c, merge = step_parts(kind, bound, memory), INTER_MERGE if kind == "inter" else 1
    full = FP_MID + fp["full"] + c["fields"] * merge
    blocks = ceil(FP_SMALL / 64) + ceil(c["lanes"] * merge / 64)
    return dict(full=full, blocks=blocks, rows=fp["rows"] + c["rows"] * merge,
                entries=FP_ENTRIES + c["entries"] * merge)


PLAN_FP = fp_at(KAPPA, True, STEP_LHI)


def shapes_at(fp=PLAN_FP, memory="one-row"):
    return {k: [hybrid_shape(k, b, fp, memory) for b in ("low", "high")] for k in CENSUS}


def elements(shape):
    return shape["full"] + shape["blocks"]


def lhi(shape):
    """The square rule on the lane cube: 2^(6 + l_hi) >= max(64 * elements, rows)."""
    return max(ceil(log2(elements(shape))), ceil(log2(shape["rows"])) - 6)


def layout():
    print("== 1. The layout and the step ==")
    m = [step_parts("micro", b, "lean") for b in ("low", "high")]
    share = [100 * (c["columns"] - c["fields"]) / c["columns"] for c in m]
    say("bits and small values, share of a Micro step's live columns, %", rng(*share, ".1f"), "81.3")
    a = {k: app(k, "low") for k in ("micro", "small")}
    say("the application at Micro and Small: field values, bits", tuple(
        (sep(a[k]["fields"]), sep(a[k]["bits"])) for k in a), (("265,494", "2,405,184"), ("223,030", "2,020,416")))
    mm = LEAN_MEMORY["micro"]
    say("Lean's block at Micro, as it is and one-row: field values, elements, columns, rows", tuple(
        tuple(sep(x) for x in (m["aligned"], m["aligned"] + ceil(m["lanes"] / 64), m["columns"], m["rows"]))
        for m in (mm["lean"], mm["one-row"])),
        (("967,937", "1,016,239", "3,931,210", "3,975,979"), ("852,707", "868,608", "1,819,130", "1,863,899")))
    say("products the one-row forms remove at Micro", sep((mm["lean"]["columns"] - mm["one-row"]["columns"]) // 2),
        "1,056,040")
    for memory in ("lean", "one-row"):
        shapes = shapes_at(memory=memory)
        elems = {k: [elements(s) for s in v] for k, v in shapes.items()}
        print(f"  {memory}: " + ", ".join(f"{k} {sep(v[0])} to {sep(v[1])}" for k, v in elems.items()))
        say(f"segments in ring elements, Lean's block {memory}",
            tuple(sep(v[0]) if v[0] == v[1] else f"{sep(v[0])} to {sep(v[1])}" for v in elems.values()),
            {"lean": ("1,413,408", "1,507,748", "1,224,916"),
             "one-row": ("1,265,777", "1,374,521", "1,125,273")}[memory])
        assert all(2**TODAY_LHI < elements(s) <= 2**STEP_LHI for v in shapes.values() for s in v)
    shapes = shapes_at()
    rows = [s["rows"] for v in shapes.values() for s in v]
    say("rows of a segment, largest", sep(max(rows)), "5,623,969")
    say("l_hi of every segment, set by its elements", sorted({lhi(s) for v in shapes.values() for s in v}),
        [STEP_LHI])
    assert all(ceil(log2(s["rows"])) - 6 < STEP_LHI for v in shapes.values() for s in v)
    micro_today = {today_steps("micro", b) for b in ("low", "high")}
    say("today's steps a Micro segment", micro_today, {8})
    say("segments a 64-step run holds, today and hybrid", (64 // max(micro_today), 64 // 1), (8, 64))


# ==== 2. The knowledge error ======================================================================
def units(l_hi, coef_degree):
    """Units over E: gamma 2, alpha, beta_lo 6, the rounds, lambda 3 (DR-015, DR-027)."""
    return 2 + (L0 + l_hi) + 6 + L0 * coef_degree + l_hi * (DEG + 1) + 3


def er_bits(u):
    return -log2(u / Q**2 + 4 / 5**64)


def knowledge():
    print("\n== 2. The knowledge error ==")
    table = {lh: (units(lh, 4), f"{er_bits(units(lh, 4)):.2f}", units(lh, 8), f"{er_bits(units(lh, 8)):.2f}")
             for lh in range(18, 23)}
    for lh, row in table.items():
        print(f"  2^{lh}: today {row[0]} units, 2^-{row[1]}; hybrid {row[2]} units, 2^-{row[3]}")
    say("2^18", table[18], (203, "120.33", 227, "120.17"))
    say("2^20", table[20], (221, "120.21", 245, "120.06"))
    say("2^21", table[21], (230, "120.15", 254, "120.01"))
    say("2^22", table[22], (239, "120.10", 263, "119.96"))
    say("formula", (units(0, 4), units(1, 4) - units(0, 4), units(0, 8)), (41, 9, 65))
    budget = 255   # the binding route's budget (Lean v1_bindThreshold_le)
    top = max(lh for lh in range(17, 30) if units(lh, 8) <= budget and er_bits(units(lh, 8)) >= 120)
    say("largest l_hi at 120 bits and within 255 units", top, STEP_LHI)


# ==== 3. Module-SIS ==============================================================================
def msis():
    print("\n== 3. Module-SIS, the chain's bound ==")
    say("the chain's bound, 16 L T^2 B", sep(CHAIN), "16,777,216")
    bits_at = {}
    for kappa, lm in ((16, 20), (16, 21), (17, 21), (17, 22)):
        cols = 2**lm * N
        r = sis_l2(kappa * N, Q, cols, CHAIN * Decimal(cols).sqrt())
        assert r["applies"]
        bits_at[kappa, lm] = {k: f"{float(v):.2f}" for k, v in r["bits"].items()}
    trio = lambda b: (b["adps16_quantum"], b["adps16_classical"], b["default"])
    say("kappa 16, key 2^20: ADPS16 quantum", bits_at[16, 20]["adps16_quantum"], "121.37")
    say("kappa 16, key 2^21: ADPS16 quantum", bits_at[16, 21]["adps16_quantum"], "116.60")
    say("kappa 17, key 2^21: ADPS16 quantum, classical, default", trio(bits_at[17, 21]),
        ("127.20", "140.16", "166.79"))
    say("kappa 17, key 2^22: ADPS16 quantum", bits_at[17, 22]["adps16_quantum"], "122.43")


# ==== 4. Rates ====================================================================================
def commit_at(form, kappa):
    """H0's commitment at rank kappa: the key's elements and the products scale with their counts.
    Blinded, kappa + 1 key elements and 2 kappa products a column; unblinded, kappa and kappa."""
    total = COMMIT[form] * NS
    if form == "3d":
        return total * kappa / 18
    keys = KEYS[19] * NS
    return keys * (kappa + 1) / 19 + (total - keys) * 2 * kappa / 36


FORM = {"b1e5b00": "3a", "tiles": "3b", "unblinded": "3d"}


def rates(kappa):
    """Per kernel set: today's live column, the hybrid's full element and packed block, a row and an
    entry. At kappa = 18 these are H0's model; below it each ring element saves the commitment's share."""
    claim_scales = ENTRY_PASSES / FULL_STEP_COLS
    ring_work = PER_COL - claim_scales
    twist = (TWIST - TWIST_CHECK) * NS
    row = sum(a + b for a, b in COEF_ROUND_ROW) * NS
    no_blind = (COMMIT["3b"] - COMMIT["3d"]) * NS
    base = {
        "b1e5b00": dict(col=PER_COL, full=PER_COL + FULL_READ * NS,
                        blk=ring_work + CLAIMS["b1e5b00"] * NS + twist),
        "tiles": dict(col=PER_COL - TILES_SAVE, full=PER_COL - TILES_SAVE + FULL_READ * NS,
                      blk=ring_work - TILES_SAVE + CLAIMS["tiles"] * NS + twist),
    }
    base["unblinded"] = {k: v - no_blind for k, v in base["tiles"].items()}
    out = {}
    for name, r in base.items():
        save = commit_at(FORM[name], 18) - commit_at(FORM[name], kappa)
        out[name] = {k: v - save for k, v in r.items()}
        out[name].update(row=row, save=save)
    return out


# ==== 5. Folds ====================================================================================
def today_steps(kind, bound, kappa=KAPPA_TODAY, memory="lean"):
    """Today's encoding at 2^20: the fewest steps that divide the segment's cells and fit the room."""
    c, f = step_parts(kind, bound, memory), FP[kappa]
    cells = MICRO_CELLS if kind == "micro" else SMALL_CELLS
    return next(k for k in range(1, 64) if cells % k == 0
                and ceil(c["rows"] / k) <= 2**TODAY_LHI - f["first_row"]
                and ceil(c["columns"] / k) <= 2**TODAY_LHI - f["cols"])


def fold_today(kind, bound, col, kappa, memory):
    c = step_parts(kind, bound, memory)
    k = today_steps(kind, bound, kappa, memory) if kind != "inter" else 1
    folds = k if kind != "inter" else INTER_MERGE
    return folds * (FIXED + col * (FP[kappa]["cols"] + c["columns"] / k))


def fold_hybrid(shape, r, entry):
    parts = dict(full=r["full"] * shape["full"], blocks=r["blk"] * shape["blocks"],
                 rows=r["row"] * shape["rows"], fixed=FIXED, entries=entry * shape["entries"])
    return sum(parts.values()), parts


def folds(r, fp, memory, r_today, kappa_today):
    shapes, out = shapes_at(fp, memory), {}
    today_memory = "census" if memory == "census" else "lean"
    for bound, entry in (("low", ENTRY_PASS["local"] * NS), ("high", ENTRY_PASS["uniform"] * NS)):
        i = 0 if bound == "low" else 1
        f = {k: fold_hybrid(shapes[k][i], r, entry)[0] for k in shapes}
        t = {k: fold_today(k, bound, r_today["col"], kappa_today, today_memory) for k in CENSUS}
        out[bound] = dict(micro=f["micro"], small=f["small"], inter=f["inter"],
                          e2e=2 * f["micro"] + f["inter"], enzo=2 * f["small"] + f["inter"],
                          today_micro=t["micro"], today_e2e=2 * t["micro"] + t["inter"],
                          today_enzo=2 * t["small"] + t["inter"])
    return {k: (out["low"][k], out["high"][k]) for k in out["low"]}


ROWS_OUT = ("micro", "small", "inter", "e2e", "enzo", "today_micro", "today_e2e", "today_enzo")


def costs():
    print("\n== 4. Rates and folds ==")
    r18, r16, r17 = rates(18), rates(KAPPA_TODAY), rates(KAPPA)
    # H0's own figures at kappa = 18 (its model, reproduced): the census's whole steps, today's F'.
    h0 = {"b1e5b00": ("2.15 to 2.34", "2.20 to 2.38", "1.77 to 1.88", "6.07 to 6.56", "6.17 to 6.65",
                      "10.34 to 10.79", None, "25.51 to 26.55"),
          "tiles": ("1.77 to 1.96", "1.81 to 1.99", "1.45 to 1.56", "4.99 to 5.48", "5.07 to 5.54",
                    "8.35 to 8.71", None, "20.66 to 21.49"),
          "unblinded": ("1.46 to 1.64", "1.48 to 1.67", "1.18 to 1.29", "4.10 to 4.58", "4.15 to 4.62",
                        "6.67 to 6.95", None, "16.57 to 17.22")}
    for name, want in h0.items():
        f = folds(r18[name], fp_at(18, False, TODAY_LHI), "census", r18[name], 18)
        got = tuple(rng(*f[k]) if w else None for k, w in zip(ROWS_OUT, want))
        say(f"kappa 18, {name}, H0's figures", got, want, cited=False)
    say("kappa 18, tiles, Enzo-like, the census", rng(*folds(r18["tiles"], fp_at(18, False, TODAY_LHI),
        "census", r18["tiles"], 18)["enzo"]), "5.07 to 5.54")
    for kappa, rk in ((KAPPA_TODAY, r16), (KAPPA, r17)):
        for name, r in rk.items():
            print(f"  kappa {kappa}, {name}: col {r['col']/US:.3f} us, full {r['full']/US:.3f} us,"
                  f" block {r['blk']/US:.3f} us, row {r['row']/NS:.1f} ns, saves {r['save']/NS:.1f} ns")
    say("kappa 16 and 17 save a ring element, ns", tuple(f"{r16[k]['save']/NS:.0f} and {r17[k]['save']/NS:.0f}"
        for k in FORM), ("177 and 89", "134 and 67", "94 and 47"))
    say("kappa 17 full element, us", tuple(f"{r17[k]['full']/US:.2f}" for k in FORM), ("2.14", "1.71", "1.35"))
    say("kappa 17 packed block, us", tuple(f"{r17[k]['blk']/US:.2f}" for k in FORM), ("3.25", "2.67", "2.31"))
    say("a row, ns; an entry, ns", (f"{r17['tiles']['row']/NS:.1f}",
        rng(ENTRY_PASS["local"], ENTRY_PASS["uniform"])), ("25.2", "0.74 to 3.98"))
    table = {name: folds(r17[name], PLAN_FP, "one-row", r16[name], KAPPA_TODAY) for name in FORM}
    as_lean = {name: folds(r17[name], PLAN_FP, "lean", r16[name], KAPPA_TODAY) for name in FORM}
    want = {
        "micro": ("3.05 to 3.25", "2.50 to 2.70", "2.04 to 2.24"),
        "small": ("3.27 to 3.47", "2.68 to 2.88", "2.18 to 2.38"),
        "inter": ("2.62 to 2.75", "2.14 to 2.26", "1.73 to 1.86"),
        "e2e": ("8.72 to 9.24", "7.13 to 7.66", "5.82 to 6.34"),
        "enzo": ("9.17 to 9.69", "7.49 to 8.01", "6.10 to 6.62"),
        "today_micro": ("15.64", "12.65", "10.16"),
        "today_e2e": ("41.74", "33.82", "27.22"),
        "today_enzo": ("42.28", "34.25", "27.56"),
    }
    print("  kappa 17 hybrid at 2^21, kappa 16 today at 2^20, s a fold:", " | ".join(FORM))
    for row, w in want.items():
        say(f"  {row}", tuple(rng(*table[k][row]) for k in FORM), w)
    say("  Enzo-like, Lean's block as it is", tuple(rng(*as_lean[k]["enzo"]) for k in FORM),
        ("10.25 to 10.87", "8.40 to 9.02", "6.88 to 7.49"))
    speed = [table["tiles"]["today_enzo"][i] / table["tiles"]["enzo"][i] for i in (0, 1)]
    say("Enzo-like, today over hybrid, tiles", rng(*speed, ".1f"), "4.3 to 4.6")
    micro = shapes_at()["micro"][0]
    say("Micro segment, low bound: full, blocks, rows, entries",
        (sep(micro["full"]), sep(micro["blocks"]), sep(micro["rows"]), f"{micro['entries'] / 1e6:.1f} M"),
        ("1,212,247", "53,530", "5,409,569", "55.7 M"))
    lo, parts = fold_hybrid(micro, r17["tiles"], ENTRY_PASS["local"] * NS)
    say("Micro segment, low bound, tiles: where it goes, s",
        {k: f"{v:.3f}" for k, v in parts.items()},
        {"full": "2.078", "blocks": "0.143", "rows": "0.137", "fixed": "0.100", "entries": "0.041"})
    say("full elements' share, %", f"{100 * parts['full'] / lo:.0f}", "83")
    memory_full = LEAN_MEMORY["micro"]["one-row"]["aligned"]
    say("of which the memory block's field values, elements and s",
        (sep(memory_full), f"{memory_full * r17['tiles']['full']:.3f}"), ("852,707", "1.462"))
    # The model against whole folds: a full step, today's encoding, at b1e5b00 and with the tiles.
    model = {k: FIXED + r18[k]["col"] * FULL_STEP_COLS for k in ("b1e5b00", "tiles")}
    say("full step's fold, model against measured, s",
        tuple(f"{model[k]:.2f} against {FULL_STEP_FOLD[k]:.2f}" for k in model),
        ("2.41 against 2.53", "1.93 against 2.04"))
    say("model over measured", tuple(f"{model[k] / FULL_STEP_FOLD[k]:.2f}" for k in model), ("0.95", "0.95"))
    # The kappa scaling against DR-031's measured falls: a full step's live columns at kappa = 18
    # (the same block at 16 has F''s fewer), and a toy step's F' alone.
    live = {"bits": (FULL_STEP_COLS, FULL_STEP_COLS - (FP[18]["cols"] - FP[16]["cols"])),
            "toy": (FP[18]["cols"], FP[16]["cols"])}
    say("F''s live columns at kappa 18 and 16, and the fall", tuple(sep(FP[k]["cols"]) for k in (18, 16))
        + (sep(FP[18]["cols"] - FP[16]["cols"]),), ("97,523", "91,681", "5,842"))
    t18, t16 = r18["tiles"]["col"], r16["tiles"]["col"]
    pred = {k: t18 * a - t16 * b for k, (a, b) in live.items()}
    fall = {k: v[0] - v[1] for k, v in KAPPA_FOLDS.items()}
    say("kappa 16's fall in a fold, predicted against measured, s",
        tuple(f"{pred[k]:.3f} against {fall[k]:.3f}" for k in live), ("0.150 against 0.114", "0.023 against 0.024"))
    assert all(lo_ <= pred[k] <= hi for k, (_, _, (lo_, hi)) in KAPPA_FOLDS.items())
    implied = (fall["bits"] - t18 * (live["bits"][0] - live["bits"][1])) / live["bits"][1]
    sh = shapes_at()
    enzo_elems = sum(n * elements(sh[k][0]) for k, n in (("small", 2), ("inter", 1)))
    rise = r17["tiles"]["save"] * (1 - implied / r16["tiles"]["save"]) * enzo_elems
    say("the saving a ring element the bits fold's median implies at kappa 16, ns, and the Enzo-like"
        " fold's rise at kappa 17 at that share, s", (f"{implied / NS:.0f}", f"{rise:.2f}"), ("100", "0.07"))
    return r18, r17


# ==== 6. The break-even width w* ==================================================================
def width():
    print("\n== 5. The break-even width w* ==")
    ring_work = PER_COL - ENTRY_PASSES / FULL_STEP_COLS
    est = [ring_work + (12 * 2 * p + 4 * 2 * SHIFT_ADD) / CORES_ASSUMED for p in RQ_PRODUCT]
    say("the earlier packed block, us", rng(*(b / US for b in est)), "3.82 to 4.31")
    say("its w*", rng(*(PER_COL / (b / 64) for b in est), ".1f"), "32.6 to 36.9")
    r18, r17 = rates(18), rates(KAPPA)
    say("H0's packed block at b1e5b00, us, against its 6 us check", f"{r18['b1e5b00']['blk']/US:.2f}", "3.33")
    assert r18["b1e5b00"]["blk"] <= 6 * US
    say("H0's w* at kappa 18, b1e5b00 and tiles",
        tuple(f"{r18[k]['full'] / (r18[k]['blk'] / 64):.1f}" for k in ("b1e5b00", "tiles")), ("42.8", "41.6"))
    ratio = {k: r["full"] / (r["blk"] / 64) for k, r in r17.items()}
    say("w* at kappa 17, by kernel set", tuple(f"{ratio[k]:.1f}" for k in FORM), ("42.2", "41.1", "37.5"))
    say("36 is below every kernel set", all(r > 36 for r in ratio.values()), True, cited=False)
    lane = r17["tiles"]["blk"] / 64
    say("a 41-digit value at the tiles, lanes against aligned, us",
        f"{41 * lane / US:.3f} against {r17['tiles']['full'] / US:.3f}", "1.711 against 1.714")


# ==== 7. F' and the sizes =========================================================================
def fprime_and_sizes():
    print("\n== 6. F' and the sizes ==")
    say("Lean stackStepCalls_v1 and the digest's calls at kappa 18",
        (step_calls(18, 20, 2 * B), hash_calls(acc_len(18, 20), 4), acc_len(18, 20)), (179, 129, 1_540),
        cited=False)
    f18, f16 = fprime_size(18, False, TODAY_LHI), fprime_size(16, False, TODAY_LHI)
    say("Lean stackVerifier_v1_sized and StackFPrimeSized at kappa 18, columns and rows",
        (f18["verifier"], f18["total"]), ((53_228, 53_282), (94_077, FP[18]["rows"])), cited=False)
    say("the same at kappa 16, as DR-031 states them", (f16["verifier"], f16["total"]),
        ((51_070, 51_124), (88_491, FP[16]["rows"])), cited=False)
    # Each change of the hybrid on its own, at kappa = 17 and 2^21.
    k, l1, kh = KAPPA, STEP_LHI, max(2 * B, DEG + 1)
    items = {
        "coefficient rounds' permutations": 150 * (step_calls(k, l1, 8) - step_calls(k, l1, 2 * B)),
        "round chain": values_size(l1, 8, l1, l1) - values_size(l1, 2 * B, l1, l1),
        "e_a tables over the full point": values_size(l1, 2 * B, L0 + l1, l1) - values_size(l1, 2 * B, l1, l1),
        "public term over the full point": values_size(l1, 2 * B, l1, L0 + l1) - values_size(l1, 2 * B, l1, l1),
        "two digests of the longer point": 2 * 150 * (hash_calls(acc_len(k, L0 + l1), 4)
                                                      - hash_calls(acc_len(k, l1), 4)),
        "scaling of the longer point": acc_len(k, L0 + l1) - acc_len(k, l1),
    }
    assert kh == 8
    say("F' rows the hybrid adds, by change", tuple(items.values()), (900, 144, 144, 288, 300, 12))
    grow = [h - t for h, t in zip(fprime_size(k, True, l1)["total"], fprime_size(k, False, l1)["total"])]
    assert grow == [sum(items.values())] * 2
    say("F' columns and rows the hybrid adds", sep(grow[0]), "1,788")
    say("F' at kappa 17 and 2^21, today and hybrid, columns by rows",
        tuple(" by ".join(sep(x) for x in fprime_size(k, h, l1)["total"]) for h in (False, True)),
        ("91,943 by 92,014", "93,731 by 93,802"))
    say("F''s live columns with its inputs, the plan's", sep(PLAN_FP["cols"]), "97,077")
    perms = (step_calls(k, l1, 8) - step_calls(k, l1, 2 * B),
             hash_calls(acc_len(k, L0 + l1), 4) - hash_calls(acc_len(k, l1), 4))
    say("more permutations a fold, the step and each digest", perms, (6, 1))
    say("more permutations a fold, in all", perms[0] + 2 * perms[1], 8)
    # The proof: the rounds, the values, the claims and F (DR-027), 8 bytes a field element.
    def proof(l1_, kl):
        rounds = L0 * kl + l1_ * max(2 * B, DEG + 1)
        return 8 * (2 * rounds + 4 * (S + 2) + 4 * N + T_ROWS * N)
    say("proof a fold, today at 2^20 and hybrid at 2^21, B", (sep(proof(20, 4)), sep(proof(21, 8))),
        ("5,696", "6,208"))
    say("accumulator, today at kappa 16 and 2^20, hybrid at kappa 17 and 2^21",
        (sep(acc_len(16, 20)), sep(acc_len(k, L0 + l1))), ("1,412", "1,490"))
    say("accumulator on the lane cube with its dense multipliers, at kappa 17 and 2^21",
        sep(acc_len_dense(k, L0 + l1)), "1,982")
    say("permutations of one accumulator digest, compact and dense multipliers",
        (hash_calls(acc_len(k, L0 + l1), 4), hash_calls(acc_len_dense(k, L0 + l1), 4)), (125, 166))
    # v1's step is the hybrid with the dense multipliers, on its key of 2^19 since DR-033's item 5:
    # Lean's proof, accumulator and digest calls (`V1LaneSizes`, `V1LaneSpongeCalls`).
    say("v1's proof and accumulator at 2^19, Lean's vectors/params/v1.json",
        (proof(V1_LHI, 8), acc_len_dense(k, L0 + V1_LHI)),
        (int(LEAN["sizes"]["proof_bytes"]), int(LEAN["sizes"]["acc_elems"])), cited=False)
    say("v1's accumulator digest at 2^19, permutations, Lean's V1LaneSpongeCalls",
        hash_calls(int(LEAN["sizes"]["acc_elems"]), 4), 165, cited=False)


def main():
    layout()
    knowledge()
    msis()
    costs()
    width()
    fprime_and_sizes()
    print("\nhybrid_costs: every computed number in DR-030 agrees")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
