import ProtogaLattice.Spec.Parameters.Profile

/-!
# v1's parameter profile

Paper: Table 3 (lines 731–751) and Table 5 (lines 788–803) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; DR-002, DR-004, DR-006,
DR-010, DR-012, DR-022, DR-026, DR-028 and DR-030.

The target is 120 bits (DR-012, chosen by the user on 2026-10-22): every knowledge error of the
interactive step at most `2^{−120}` (`Spec.Parameters.Knowledge`), and Module-SIS at the largest bound of
the extraction at least `2^{120}` by the lattice estimator, in the convention of the paper's
Table 5: the estimator's default cost model with the ℓ2 bound `β √(mN)` over the whole width
(`paper/checks/msis_estimates.py`, `paper/checks/v1_security.py`). The values:

* `q = 2^64 − 59` and the ring `F_q[X]/(X^64 + 1)`, so `N = 64` (`Spec.Parameters.Modulus`,
  `Spec.Parameters.Ring`), the owner's choice of 2026-11-13 (DR-022). Every nonzero element with
  `‖·‖_∞ ≤ 4` is a unit, so every difference of distinct challenges is one.
* The challenges `[−2, 2]^64`, `B_C = 2` as the box's half-width (`Spec.Parameters.Profile`), with
  `T = 64 · 2 = 128` (`negaOpNorm_le_of_mem`) and `|C| = 5^64`. The fold's error is then below
  `2^{−144}` (`Spec.Parameters.Knowledge`), which leaves the step's budget to the sum-checks.
* `ν = 2`, `E = F_q[u]/(u^2 − 2)`. The step's knowledge error is between `235/2^{128}` and
  `237/2^{128}`, about `2^{−120.12}` (`V1LaneKnowledgeErrors`); `ν = 1` gives about 57 bits.
* `κ = κ' = 17` and `m = 2^19` ring elements, SuperNeo's compression key, the owner's
  acceptance of DR-033 on 2026-11-23 (item 5). At the chain's MSIS bound `16777216` on a key of
  `2^19` ring elements, the lattice estimator gives 137.27 bits in ADPS16's quantum model at
  `κ = 17`, 151.26 classical and 177.40 by its default, and 126.14 at `κ = 16`, which also meets
  120 (`msis_estimates.json`, DR-033, item 5). v1 keeps `κ = 17`. A wider key is no harder,
  since a solution on v1's key pads to one on any wider key that it begins
  (`Relations.isMSISSolution_padZero`).
* DR-030's step on the lane cube: DR-027's stacked light step with the CCS's rows on the
  `2^{6 + 19}` lanes of `2^19` ring elements and every claim read through `ct`, for `s = 4`
  matrices of degree `7`, DR-019's rows with Poseidon2's `x^7` (DR-026). The sum-check has
  `ℓ_lo + ℓ_hi = 6 + 19` rounds, each of `max(2b, deg + 1) = 8` elements of `E`, each instance
  stacks its `s + 2 = 6` readings by `λ⃗ ∈ E^{ℓ₂}` with `ℓ₂ = 3`, and the fold carries the `ν = 2`
  stacked rows of degree `d = 1` at a point, with `t = 1`. The step keeps 120 bits up to `2^21`
  (`2^{−120.01}`, and `2^{−119.96}` at `2^22`, DR-030, section 4).
* `k = 1`, `B = 1` (ternary digits, DR-010), `L = 64`.
* No boot (DR-002, chosen by the user on 2026-10-21): `k' = 0`, and `b`, `s`, `B_s`, `B_d` are
  `0`. An accumulator starts at `0` and takes at most `L = 64` folds.

`v1_foldChecks` proves `Params.FoldChecks v1`; `v1_foldCheck` is the Bool checker's verdict by
`decide`. `v1` has no boot, so the schedule checks of `Params.Checks` fail (`v1_check`).

`v1Boot` is the profile of the deferred boot, DR-004's repair at `k' = 2` with `s = 2` sub-digits
of base `B_s = 25`, `B_d = 12` per digit and `b = 304`, on DR-010's step, whose fold carried rows of
degree `max(ℓ_n + 1, log m + 1) = 24` at `2^23` rows, pinned as its `d`. `304` is the smallest base for which a
boot of output bound `(2T + 1)(b − 1)`, its `k' s = 4` sub-digit folds of growth `T B_d = 1536` and
`L = 64` folds of growth `kTB = 128` stay decomposable,
`257(b − 1) + 4 · 1536 + 64 · 128 + 1 ≤ b²`, with `B_d` the smallest bound for which every digit
of norm at most `b − 1` has two balanced base-`(2B_d + 1)` sub-digits: `303 ≤ 12 · 26` and
`303 > 11 · 24`.
`v1Boot_checks` proves `Params.Checks v1Boot`. Its chain's MSIS bound is `112123904`, between
`2^26` and `2^27`. The boot's parameters are to be chosen again when it comes back (DR-004). With
`k' = 3` the smallest base is `30`, with sub-digits `B_s = 9`, `B_d = 4`, and its chain's bound is
`49668096`, below `v1Boot`'s (`v1Boot_base_choice`).

`v1NoRepair` is the boot profile before DR-004: PGL-Boot as printed (`s = 0`) with its smallest
base `285`. It fails `Params.Checks` (`v1NoRepair_check`), since extraction does not compose across
its boots (ERR-PGL-016). Its numbers are those of the targets about the unrepaired boot
(`tests/V1/Chain.lean`).
-/

namespace ProtogaLattice.Params

/-- v1's parameter profile: the fold only, at most `L = 64` folds per accumulator, for a CCS of
degree `7` on DR-030's lane cube of `2^19` ring elements (DR-010, DR-026, DR-030, DR-033). -/
def v1 : Params where
  q := v1Modulus
  N := 64
  κ := 17
  m := 2 ^ 19
  n := 8
  d := 1
  k := 1
  ν := 2
  b := 0
  k' := 0
  L := 64
  B := 1
  BC := 2
  T := 128
  s := 0
  Bs := 0
  Bd := 0
  ℓn := 19
  degCCS := 7

/-- The deferred boot's profile (DR-004): v1 with PGL-Boot at `k' = 2` and base `304`, and two
sub-digits of base `25` per digit, on DR-010's step, whose fold has degree `24` before the
selector, at the rank and size it was last stated at, `κ = 16` (DR-031) and `2^20` (DR-028). -/
def v1Boot : Params :=
  { v1 with
    κ := 16, m := 2 ^ 20, ℓn := 20, d := 24, b := 304, k' := 2, s := 2, Bs := 25, Bd := 12 }

/-- The boot profile before DR-004: PGL-Boot as printed, without sub-digits, at its smallest base
`285`. -/
def v1NoRepair : Params := { v1Boot with b := 285, s := 0, Bs := 0, Bd := 0 }

theorem v1_foldCheck : v1.foldCheck = true := by
  decide

theorem v1_foldChecks : v1.FoldChecks :=
  (foldCheck_eq_true_iff v1).mp v1_foldCheck

/-- v1 has no boot, so the schedule checks fail. -/
theorem v1_check : v1.check = false := by
  decide

/-- The folded system: the sum-check's `ℓ_lo = log₂ 64 = 6` and `ℓ_hi = 19`, `10` rows,
`t = 4`, the fold's degree `1` and `4` prover ring elements per fold, `F`'s `t`. -/
theorem v1_shape :
    v1.logN = 6 ∧ v1.logM = 19 ∧ v1.rows = 10 ∧ v1.t = 4 ∧ v1.foldDegree = 1 ∧ v1.foldMsgs = 4 := by
  decide

/-- DR-007's parameter words at v1: `q, 64, 17, 2^19, 8, 1, 1, 2, 64, 1, 2, 128`. -/
theorem v1_words : v1.words = [v1Modulus, 64, 17, 2 ^ 19, 8, 1, 1, 2, 64, 1, 2, 128] := by
  decide

/-- From an accumulator of bound `0`, `64` folds of growth `kTB = 128` reach `γ = 8192`.
`HFoldExtraction` at `8192` needs MSIS bound `8Tγ = 8388608`, and every node of the extraction of
a run of at most `64` folds needs at most `chainMSIS = 16777216 = 2^24`, with `Γ = 16384`. -/
theorem v1_bounds :
    v1.foldGrowth = 128 ∧ v1.bootOut = 0 ∧ v1.repairOut = 0 ∧ v1.foldOut = 8192 ∧
      v1.freshExt = 16384 ∧ v1.freshSlack = 256 ∧ v1.accExtAt v1.foldOut = 4194304 ∧
      v1.accSlack = 256 ∧ v1.foldMSIS = 8388608 ∧ v1.chainGamma = 16384 ∧
      v1.chainMSIS = 16777216 ∧ 2 ^ 23 < v1.chainMSIS ∧ v1.chainMSIS ≤ 2 ^ 24 := by
  decide

/-- Per step: `200` elements of `E` over the sum-check's `25` rounds on the lane cube, each
instance's `6` values and its one claim of `ν = 2` ring elements, and `1` ring element of `F`,
with `4096`-bit ring elements: `47616` bits or `5952` bytes, the executable proof's length
(`stackProofLen` at `kl = kh`); and an accumulator of `1978` elements of `ℤ_q`. -/
theorem v1_sizes :
    v1.coeffBits = 64 ∧ v1.ringBits = 4096 ∧ v1.challengeBits = 192 ∧ v1.bNC = 2 ∧
      v1.ncRounds = 25 ∧ v1.laneRoundElems = 200 ∧ v1.stackFoldMsgs = v1.stackT ∧
      v1.stackReads = 6 ∧ v1.laneProofBits = 47616 ∧ v1.laneAccElems = 1978 ∧
      v1.foldCommitBits = 139264 := by
  decide

theorem v1_msis :
    v1.msis .fold = ⟨17, 2 ^ 19, 64, v1Modulus, 8388608⟩ ∧
      v1.msis .chain = ⟨17, 2 ^ 19, 64, v1Modulus, 16777216⟩ ∧
      v1.largestMSIS = .chain := by
  decide

/-- The chain's MSIS bound is the largest bound of a run of folds at v1. -/
theorem v1_chainMSIS_largest : ∀ x ∈ v1.foldNormBounds, x ≤ v1.chainMSIS := by
  decide

theorem v1Boot_check : v1Boot.check = true := by
  decide

theorem v1Boot_checks : v1Boot.Checks :=
  (check_eq_true_iff v1Boot).mp v1Boot_check

theorem v1Boot_shape :
    v1Boot.logN = 6 ∧ v1Boot.logM = 20 ∧ v1Boot.mRP = 43 ∧ v1Boot.rows = 10 ∧
      v1Boot.t = 4 ∧ v1Boot.foldDegree = 25 ∧ v1Boot.foldMsgs = 28 := by
  decide

theorem v1Boot_bounds :
    v1Boot.foldGrowth = 128 ∧ v1Boot.bootOut = 77871 ∧ v1Boot.foldOut = 92207 ∧
      v1Boot.b ^ v1Boot.k' = 92416 ∧ v1Boot.freshExt = 184414 ∧ v1Boot.freshSlack = 256 ∧
      v1Boot.accExtAt v1Boot.foldOut = 47209984 ∧ v1Boot.accSlack = 256 ∧
      v1Boot.foldMSIS = 94419968 ∧ v1Boot.bootSlack = 256 ∧ v1Boot.digitSums = 305 ∧
      v1Boot.bootExt = 87371262 ∧ v1Boot.bootMSIS = 79739904 := by
  decide

/-- DR-004's bounds at `v1Boot`: `4` sub-digit folds of growth `1536` per boot, the accumulator
bound `84015` after them, digits recombined from tight sub-digits of norm at most `312`, the
boot's input reconstructed with bound `95160`, and the repaired chain's `Γ = 109496` and MSIS
bound `112123904`, between `2^26` and `2^27`. -/
theorem v1Boot_repair_bounds :
    v1Boot.digitFolds = 4 ∧ v1Boot.digitFoldGrowth = 1536 ∧ v1Boot.repairOut = 84015 ∧
      v1Boot.digitBound = 312 ∧ v1Boot.reconBound = 95160 ∧ v1Boot.chainGamma = 109496 ∧
      v1Boot.chainMSIS = 112123904 ∧ 2 ^ 26 < v1Boot.chainMSIS ∧ v1Boot.chainMSIS < 2 ^ 27 := by
  decide

theorem v1Boot_sizes :
    v1Boot.coeffBits = 64 ∧ v1Boot.ringBits = 4096 ∧ v1Boot.challengeBits = 192 ∧
      v1Boot.bNC = 2 ∧ v1Boot.ncRounds = 26 ∧ v1Boot.ccsProofBits = 53248 ∧
      v1Boot.ncProofBits = 21504 ∧ v1Boot.bootFoldProofBits = 189440 ∧
      v1Boot.foldCommitBits = 131072 ∧ v1Boot.bootQuotients = 2 ∧ v1Boot.bootQuotCoeffs = 24 ∧
      v1Boot.bootMsgs = 50 ∧ v1Boot.bootProofBits = 204800 ∧ v1Boot.bootCommitBits = 131072 ∧
      v1Boot.cycleProofBits = 13166592 := by
  decide

/-- DR-004's sizes at `v1Boot`, per sub-digit: Π_NC at range `13` (`94720` bits), the fold's `28`
ring elements and one commitment; per boot, four of each: `837632` bits of proof and `262144`
bits of commitments. -/
theorem v1Boot_repair_sizes :
    v1Boot.digitBNC = 13 ∧ v1Boot.digitNCBits = 94720 ∧ v1Boot.digitFoldMsgs = 28 ∧
      v1Boot.digitProofBits = 209408 ∧ v1Boot.digitCommitBits = 65536 ∧
      v1Boot.repairProofBits = 837632 ∧ v1Boot.repairCommitBits = 262144 := by
  decide

theorem v1Boot_msis :
    v1Boot.msis .fold = ⟨16, 2 ^ 20, 64, v1Modulus, 94419968⟩ ∧
      v1Boot.msis .boot = ⟨16, 2 ^ 20, 64, v1Modulus, 79739904⟩ ∧
      v1Boot.msis .chain = ⟨16, 2 ^ 20, 64, v1Modulus, 112123904⟩ ∧
      v1Boot.largestMSIS = .chain := by
  decide

/-- `b = 304` is the smallest base for `k' = 2`; `k' = 3` with its smallest base `30` and
sub-digits `B_s = 9`, `B_d = 4` passes the checks with a smaller chain MSIS bound. -/
theorem v1Boot_base_choice :
    ({ v1Boot with b := 303 } : Params).check = false ∧
      ({ v1Boot with k' := 3, b := 30, Bs := 9, Bd := 4 } : Params).check = true ∧
      ({ v1Boot with k' := 3, b := 29, Bs := 9, Bd := 4 } : Params).check = false ∧
      ({ v1Boot with k' := 3, b := 30, Bs := 9, Bd := 4 } : Params).chainMSIS = 49668096 ∧
      ({ v1Boot with k' := 3, b := 30, Bs := 9, Bd := 4 } : Params).chainMSIS <
        v1Boot.chainMSIS := by
  decide

/-- The repaired chain's MSIS bound is the largest norm bound of `v1Boot`. -/
theorem v1Boot_chainMSIS_largest : ∀ x ∈ v1Boot.normBounds, x ≤ v1Boot.chainMSIS := by
  decide

/-- The profile before DR-004 keeps the boot's pre-repair numbers, and fails the checks. -/
theorem v1NoRepair_numbers :
    v1NoRepair.b = 285 ∧ v1NoRepair.s = 0 ∧ v1NoRepair.mRP = 42 ∧ v1NoRepair.foldDegree = 24 ∧
      v1NoRepair.bootOut = 72988 ∧ v1NoRepair.foldOut = 81180 ∧
      v1NoRepair.foldMSIS = 83128320 ∧ v1NoRepair.bootMSIS = 74739712 ∧
      v1NoRepair.cycleProofBits = 12058624 := by
  decide

theorem v1NoRepair_check : v1NoRepair.check = false := by
  decide

end ProtogaLattice.Params
