import ProtogaLattice.Spec.Parameters.V1
import tests.Meta.AxiomAudit
import tests.V1.Nega64

/-!
# v1's parameter profile

Each `def … : Prop` states a claim about v1's parameters. The modulus targets use Mathlib notions
only; `V1StrongChallenges` ties `Params.v1` to `tests/V1/Nega64.lean`'s challenge set over
`F_q[X]/(X^64 + 1)` (DR-022). The other targets are about the library's `Params`
(`Spec.Parameters.Profile`, `Spec.Parameters.V1`): `BoundFormulas` pins each derived bound to the expression of the
theorem it comes from, so the numeric targets can be read against `tests/Paper/Extraction.lean`,
`tests/V1/SlackFold.lean` and `Spec.Folding.SlackFold.Basic`. Each `theorem` proves its target from
the library. Paper line numbers refer to
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

MSIS hardness is not proved. `V1MSIS` records the instances as data and reduces
`Params.MSISHardFor` to the largest one; `paper/checks/v1_security.py` estimates it.
-/

namespace ProtogaLattice.Tests.Profile

open Finset ProtogaLattice.Math ProtogaLattice.Params ProtogaLattice.Tests.Nega64

/-! ## The modulus -/

/-- v1's modulus `18446744073709551557 = 2^64 − 59` is prime (Lucas's test). -/
def ModulusPrime : Prop :=
  (18446744073709551557 : ℕ) = 2 ^ 64 - 59 ∧ Nat.Prime (2 ^ 64 - 59)

theorem modulusPrime : ModulusPrime := by
  refine ⟨by norm_num, ?_⟩
  rw [← v1Modulus_eq]
  exact v1_prime

/-- The certificate and DR-022's residue: `q − 1 = 2^2 · 11 · 137 · 547 · 5594472617641` with
every factor prime; and `q ≡ 69 (mod 128)`, whose order `32` modulo `128` splits `X^64 + 1` into two
irreducible factors (`Nega64Units`). -/
def ModulusChoice : Prop :=
  2 ^ 64 - 59 - 1 = 2 ^ 2 * 11 * 137 * 547 * 5594472617641 ∧
    (∀ r ∈ [2, 11, 137, 547, 5594472617641], Nat.Prime r) ∧ 2 ^ 64 - 59 ≡ 69 [MOD 128]

theorem modulusChoice : ModulusChoice := by
  refine ⟨by norm_num, fun r hr => ?_, by decide⟩
  have hmem : r ∈ v1Factors.map Prod.fst := by simpa [v1Factors] using hr
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hmem
  simp only [v1Factors, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | rfl | rfl | rfl
  · exact Nat.prime_two
  · norm_num
  · norm_num
  · norm_num
  · exact prime_5594472617641

/-- Poseidon2's S-box for `q`, `x ↦ x^7`, is a permutation of `F_q`, with inverse
`x ↦ x^10540996613548315175`, since `7 · 10540996613548315175 ≡ 1 (mod q − 1)` (DR-022, DR-026). -/
def SboxPermutation : Prop :=
  (∀ x : ZMod (2 ^ 64 - 59), (x ^ 10540996613548315175) ^ 7 = x) ∧
    Function.Bijective fun x : ZMod (2 ^ 64 - 59) => x ^ 7

theorem sboxPermutation : SboxPermutation := by
  rw [SboxPermutation, ← v1Modulus_eq]
  exact ⟨v1_pow_inv_pow_seven, v1_pow_seven_bijective⟩

/-- `Params.v1`'s challenge set is `tests/V1/Nega64.lean`'s: `[−2, 2]^64` over
`F_q[X]/(X^64 + 1)`, a strong sampling set with `T = 128` and `|C| = 5^64`, which are `v1`'s `T`
and `(2B_C + 1)^N`. -/
def V1StrongChallenges : Prop :=
  Nega64StrongChallenges ∧ v1.q = 2 ^ 64 - 59 ∧ v1.N = 64 ∧ v1.BC = 2 ∧
    nega64ChallengeSet.T = v1.T ∧ nega64ChallengeSet.C.card = (2 * v1.BC + 1) ^ v1.N

theorem v1StrongChallenges : V1StrongChallenges :=
  ⟨nega64StrongChallenges, v1Modulus_eq, rfl, rfl, v1_foldChecks.challengeSet.1,
    v1_foldChecks.challengeSet.2⟩

/-! ## The parameter structure -/

/-- `Params.foldCheck` decides `Params.FoldChecks` and `Params.check` decides `Params.Checks`;
the fold's checks fix `2^64 − 59`, so the modulus is prime, and a schedule with boots
that passes the checks passes the fold's. -/
def CheckAgrees : Prop :=
  ∀ p : Params, (p.foldCheck = true ↔ p.FoldChecks) ∧ (p.check = true ↔ p.Checks) ∧
    (p.FoldChecks → p.q.Prime) ∧ (p.Checks → p.FoldChecks)

theorem checkAgrees : CheckAgrees := fun p =>
  ⟨p.foldCheck_eq_true_iff, p.check_eq_true_iff, FoldChecks.prime, Checks.toFoldChecks⟩

/-- Each derived bound of `Params` is the bound of the result it comes from, with `k' = kb + 1`
digits numbered as in `BootExtraction` and `hboot_complete`: the fold's output `γ + kTB`
(`hfold_complete`) and the schedule's step, PGL-Boot's output `(2Tkb + 1)(b − 1)`
(`hboot_complete`), `HFoldExtraction`'s accumulator bound, slack and MSIS bound,
`BootExtraction`'s slack, accumulator bound and MSIS bound, DR-001's message count with
`binom(k + d_fold, d_fold)`, the fold's degree `d` with DR-004's selector (`+ 1` when `s ≥ 1`),
and `n + ν ≤ 2^t` (`hfold_sound`). -/
def BoundFormulas : Prop :=
  ∀ (p : Params) (γ i kb : ℕ), p.k' = kb + 1 →
    p.foldOutputBound γ = γ + p.k * p.T * p.B ∧
    p.accBound (i + 1) = p.foldOutputBound (p.accBound i) ∧
    p.bootOut = (2 * p.T * kb + 1) * (p.b - 1) ∧
    p.accExtAt γ = (p.k + 1) * (2 * p.T) ^ p.k * γ ∧ p.accSlack = (2 * p.T) ^ p.k ∧
    p.foldMSISAt γ = 2 * (p.k + 1) * (2 * p.T) ^ p.k * γ ∧
    p.bootSlack = (2 * p.T) ^ kb ∧
    p.bootExtAt γ = (2 * p.T) ^ kb * γ +
      (kb * p.T + ∑ l : Fin kb, ∑ j ∈ range (l + 2), p.b ^ j) * (2 * p.T) ^ (kb - 1) * (2 * γ) ∧
    p.bootMSISAt γ = 2 * (kb + 1) * (2 * p.T) ^ kb * γ ∧
    p.foldMsgs = p.t + (p.k + p.foldDegree).choose p.foldDegree - 1 - p.k ∧
    p.foldDegree = p.d + (if p.s = 0 then 0 else 1) ∧
    p.n + p.ν ≤ 2 ^ p.t

theorem boundFormulas : BoundFormulas := by
  intro p γ i kb hk
  refine ⟨rfl, p.accBound_succ i, ?_, rfl, rfl, rfl, ?_, ?_, ?_, p.foldMsgs_eq, rfl,
    p.rows_le_two_pow_t⟩
  · simp only [bootOut, hk, Nat.add_sub_cancel]
  · simp only [bootSlack, hk, Nat.add_sub_cancel]
  · simp only [bootExtAt, digitSums]
    rw [hk, Nat.add_sub_cancel]
  · simp only [bootMSISAt, hk, Nat.add_sub_cancel]

/-- The schedule: after a boot, every accumulator of the next `L` folds decomposes at the boot
(ERR-PGL-011, `b^{k'} ≥ γ + 1`), is below `q/2`, and has a fold MSIS bound at most `foldMSIS`. -/
def ScheduleBounds : Prop :=
  ∀ p : Params, p.Checks → ∀ i ≤ p.L,
    p.accBound i + 1 ≤ p.b ^ p.k' ∧ 2 * p.accBound i < p.q ∧
      p.foldMSISAt (p.accBound i) ≤ p.foldMSIS

theorem scheduleBounds : ScheduleBounds := fun p h _ hi =>
  ⟨h.accBound_add_one_le hi, h.two_mul_accBound_lt hi, p.foldMSISAt_accBound_le hi⟩

/-- A run of folds without a boot: with `k' = 0` and `b = 0` the accumulator starts at `0` and
has bound `i kTB` after `i` folds, and every accumulator of a run of at most `L` folds is below
`q/2` and has a fold MSIS bound at most `foldMSIS`. -/
def RunBounds : Prop :=
  ∀ p : Params, p.FoldChecks → p.k' = 0 → p.b = 0 → ∀ i ≤ p.L,
    p.accBound i = i * (p.k * p.T * p.B) ∧ 2 * p.accBound i < p.q ∧
      p.foldMSISAt (p.accBound i) ≤ p.foldMSIS

theorem runBounds : RunBounds := fun p h hk hb _ hi =>
  ⟨by simp [accBound, repairOut, bootOut, digitFolds, foldGrowth, hk, hb],
    h.two_mul_accBound_lt hi, p.foldMSISAt_accBound_le hi⟩

/-- Hardness at the binding argument with the larger bound gives `MSISHardFor`, for any verdict
that is antitone in the bound. -/
def MSISLargest : Prop :=
  ∀ (p : Params) (Hard : Params.MSISInstance → Prop),
    (∀ u, (p.msis u).β ≤ (p.msis p.largestMSIS).β) ∧
      ((∀ (i : Params.MSISInstance) (β : ℕ), β ≤ i.β → Hard i → Hard { i with β := β }) →
        Hard (p.msis p.largestMSIS) → MSISHardFor Hard p)

theorem msisLargest : MSISLargest := fun p _ =>
  ⟨p.msis_beta_le_largest, fun hmono h => MSISHardFor.of_largest hmono h⟩

/-! ## v1's profile -/

/-- v1's fields: DR-022's field and ring (`q = 2^64 − 59`, `N = 64`, `B_C = 2`, `T = 128`),
`κ = 17` (DR-030), DR-030's step on the lane cube for a CCS of degree `7` (DR-026; `n = s ν = 8`
claim rows of the matrices, the fold's rows of degree `d = 1`, `m = 2^19` ring elements, DR-033), and no
boot (`k' = 0`, with `b`, `s`, `B_s` and `B_d` at `0`, DR-002); and
`Params.FoldChecks v1`. The schedule checks fail, since v1 has no boot. -/
def V1Profile : Prop :=
  v1 =
      { q := 2 ^ 64 - 59, N := 64, κ := 17, m := 2 ^ 19, n := 8, d := 1, k := 1, ν := 2,
        b := 0, k' := 0, L := 64, B := 1, BC := 2, T := 128, s := 0, Bs := 0, Bd := 0, ℓn := 19,
        degCCS := 7 } ∧
    v1.FoldChecks ∧ ¬ v1.Checks

theorem v1Profile : V1Profile := by
  refine ⟨by decide, v1_foldChecks, fun h => ?_⟩
  rw [← check_eq_true_iff, v1_check] at h
  exact Bool.false_ne_true h

/-- v1's parameter words (DR-007), the list `q, N, κ, m, n, d, k, ν, L, B, B_C, T` of `Params.v1`
that every transcript's tag absorbs (DR-015 section 4): `d = 1`, the degree of the claim rows the
fold folds, and `n = sν` the matrices' claim rows, with the witness's `ν` rows outside it, as DR-007
has them. At the golden circuit's shape (`m = 2^8`, `s = 2`) they are
`q, 64, 17, 256, 4, 1, 1, 2, 64, 1, 2, 128`. The vector emitters derive their words from
`Params.words`, so a change to the profile changes the tags. -/
def V1Words : Prop :=
  v1.n = 4 * v1.ν ∧ v1.d = 1 ∧
    v1.words = [2 ^ 64 - 59, 64, 17, 2 ^ 19, 8, 1, 1, 2, 64, 1, 2, 128] ∧
    { v1 with m := 2 ^ 8, n := 2 * v1.ν }.words =
      [2 ^ 64 - 59, 64, 17, 256, 4, 1, 1, 2, 64, 1, 2, 128]

theorem v1Words : V1Words := by
  unfold V1Words
  decide

/-- v1's folded system and bounds, at DR-030's step on the lane cube: the sum-check's
`log₂ 64 + 19 = 25` rounds, the `s + 2 = 6` readings each instance stacks by `λ⃗ ∈ E^{ℓ₂}` with
`ℓ₂ = 3`, the `ν = 2` stacked rows, `t = 1`, the fold's degree `1` and one prover ring element per
fold, `F`'s `t`. From an accumulator of bound `0`, `64` folds of growth `kTB = 128` reach `8192`;
`HFoldExtraction` there gives fresh witnesses of bound `16384` and the accumulator `4194304`, with
slacks `2T = 256`, and needs MSIS bound `8388608`. -/
def V1Numbers : Prop :=
  v1.ncRounds = 25 ∧ v1.stackReads = 6 ∧ v1.stackLam = 3 ∧ v1.ν = 2 ∧ v1.stackT = 1 ∧
    v1.foldDegree = 1 ∧ v1.stackFoldMsgs = 1 ∧
    v1.foldOut = 8192 ∧ v1.freshExt = 16384 ∧ v1.freshSlack = 256 ∧
    v1.accExtAt v1.foldOut = 4194304 ∧ v1.accSlack = 256 ∧ v1.foldMSIS = 8388608

theorem v1Numbers : V1Numbers := by
  unfold V1Numbers
  decide

/-- v1's step's sizes, DR-030's step on the lane cube's, from the profile's definitions
(`Spec.Parameters.Profile`). The sum-check sends `200` elements of `E`, the coefficients other than the
linear one of each round's polynomial of degree `laneDeg`: `max(4, deg + 1) = 8` in each of its
`6 + 19 = 25` rounds. The CCS's `s = 4` matrices give `s + 2 = 6` readings per instance, stacked by
`λ⃗ ∈ E^{ℓ₂}` with `ℓ₂ = 3`, and the fold on the `ν = 2` stacked rows has `t = 1` and sends `F`'s
`1` ring element. A step's proof: the sum-check's `200` elements of `E`, `3200` bytes; the two
instances' `6` readings over `E`, `192`; their one claim of `ν = 2` ring elements each, `2048`; and
`F`, `512`: `5952` bytes. The accumulator `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`:
`(κ + ν + t + 2) N = 1408` elements of `ℤ_q`, `ν (ℓ_lo + ℓ_hi) = 50` for the carried point, and
`520` for `λ⃗ ∈ E^3`, `μ_0 ∈ E` and the multipliers `K ∈ E^{4 × 64}`, `1978` in all. -/
def V1LaneSizes : Prop :=
  v1.logN = 6 ∧ v1.logM = 19 ∧ v1.bNC = 2 ∧ v1.degCCS = 7 ∧ v1.ncRounds = 25 ∧
    v1.laneRoundElems = 200 ∧ v1.ccsMats = 4 ∧ v1.stackReads = 6 ∧ v1.stackLam = 3 ∧ v1.ν = 2 ∧
    v1.stackT = 1 ∧ v1.stackFoldMsgs = v1.stackT ∧
    v1.laneProofBits = v1.laneRoundElems * v1.ν * v1.coeffBits +
      2 * v1.stackReads * v1.ν * v1.coeffBits + 2 * v1.ν * v1.ringBits +
      v1.stackFoldMsgs * v1.ringBits ∧
    v1.laneRoundElems * v1.ν * v1.coeffBits / 8 = 3200 ∧
    2 * v1.stackReads * v1.ν * v1.coeffBits / 8 = 192 ∧ 2 * v1.ν * v1.ringBits / 8 = 2048 ∧
    v1.stackFoldMsgs * v1.ringBits / 8 = 512 ∧ v1.laneProofBits % 8 = 0 ∧
    v1.laneProofBits / 8 = 5952 ∧
    v1.laneAccElems = (v1.κ + v1.ν + v1.stackT + 2) * v1.N + v1.ν * v1.ncRounds +
      v1.ν * (v1.stackLam + 1 + v1.ccsMats * v1.N) ∧
    (v1.κ + v1.ν + v1.stackT + 2) * v1.N = 1408 ∧ v1.ν * v1.ncRounds = 50 ∧
    v1.ν * (v1.stackLam + 1 + v1.ccsMats * v1.N) = 520 ∧ v1.laneAccElems = 1978

theorem v1LaneSizes : V1LaneSizes := by
  unfold V1LaneSizes
  decide

/-! ## The deferred boot's profile (DR-004) -/

/-- The deferred boot's fields: v1 with PGL-Boot at `k' = 2` and base `304`, and two sub-digits
of base `25` with `B_d = 12` (DR-004); and `Params.Checks v1Boot`. -/
def V1BootProfile : Prop :=
  v1Boot =
      { q := 2 ^ 64 - 59, N := 64, κ := 16, m := 2 ^ 20, n := 8, d := 24, k := 1, ν := 2,
        b := 304, k' := 2, L := 64, B := 1, BC := 2, T := 128, s := 2, Bs := 25, Bd := 12,
        ℓn := 20, degCCS := 7 } ∧
    v1Boot.Checks

theorem v1BootProfile : V1BootProfile :=
  ⟨by decide, v1Boot_checks⟩

/-- The deferred boot's folded system and bounds: `t = 4`, the fold's degree `25` with DR-004's
selector, `28` prover ring elements per fold, `43` entries of `x_RP` with the selector; PGL-Boot's
output bound `77871`, the largest accumulator bound `92207 ≤ 304^2 − 1` after the boot's four
sub-digit folds and `64` folds; `HFoldExtraction` at `92207` and `BootExtraction` at `77871`,
with slacks `2T = 256`. -/
def V1BootNumbers : Prop :=
  v1Boot.t = 4 ∧ v1Boot.foldDegree = 25 ∧ v1Boot.foldMsgs = 28 ∧ v1Boot.mRP = 43 ∧
    v1Boot.bootOut = 77871 ∧ v1Boot.foldOut = 92207 ∧ v1Boot.b ^ v1Boot.k' = 92416 ∧
    v1Boot.freshExt = 184414 ∧ v1Boot.freshSlack = 256 ∧
    v1Boot.accExtAt v1Boot.foldOut = 47209984 ∧ v1Boot.accSlack = 256 ∧
    v1Boot.foldMSIS = 94419968 ∧ v1Boot.bootSlack = 256 ∧ v1Boot.bootExt = 87371262 ∧
    v1Boot.bootMSIS = 79739904

theorem v1BootNumbers : V1BootNumbers := by
  obtain ⟨-, -, h1, -, h2, h3, h4⟩ := v1Boot_shape
  obtain ⟨-, h5, h6, h7, h8, h9, h10, h11, h12, h13, -, h14, h15⟩ := v1Boot_bounds
  exact ⟨h2, h3, h4, h1, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩

/-- The boot parameters with DR-004's sub-digits: with `k' = 2`, the base `303` breaks the
checks, so `304` is the smallest; `k' = 3` with base `30` and sub-digits `B_s = 9`, `B_d = 4`
passes the checks and `29` does not, and that profile's repaired chain needs a smaller MSIS bound
than `v1Boot`'s, `49668096` against `112123904`. -/
def V1BaseChoice : Prop :=
  ¬ ({ v1Boot with b := 303 } : Params).Checks ∧
    ({ v1Boot with k' := 3, b := 30, Bs := 9, Bd := 4 } : Params).Checks ∧
    ¬ ({ v1Boot with k' := 3, b := 29, Bs := 9, Bd := 4 } : Params).Checks ∧
    ({ v1Boot with k' := 3, b := 30, Bs := 9, Bd := 4 } : Params).chainMSIS = 49668096 ∧
    v1Boot.chainMSIS = 112123904 ∧
    ({ v1Boot with k' := 3, b := 30, Bs := 9, Bd := 4 } : Params).chainMSIS < v1Boot.chainMSIS

theorem v1BaseChoice : V1BaseChoice := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := v1Boot_base_choice
  refine ⟨fun h => ?_, (check_eq_true_iff _).mp h2, fun h => ?_, h4,
    v1Boot_repair_bounds.2.2.2.2.2.2.1, h5⟩
  · rw [← check_eq_true_iff, h1] at h
    exact Bool.false_ne_true h
  · rw [← check_eq_true_iff, h3] at h
    exact Bool.false_ne_true h

/-- The deferred boot's sizes. Per fold of DR-010's step: Π_NC's `21504` bits and, with the
selector's degree, `28` ring elements, `189440` bits or `23680` bytes. Per boot: `50` ring
elements, `204800` bits or `25600` bytes, plus `16384` bytes of commitments. Per cycle of `64`
folds and one boot with its four sub-digit folds: `1645824` bytes of proof. -/
def V1BootSizes : Prop :=
  v1Boot.ringBits = 4096 ∧ v1Boot.challengeBits = 192 ∧ v1Boot.ncProofBits = 21504 ∧
    v1Boot.bootFoldProofBits = 189440 ∧ v1Boot.bootFoldProofBits / 8 = 23680 ∧
    v1Boot.foldCommitBits / 8 = 16384 ∧ v1Boot.bootMsgs = 50 ∧ v1Boot.bootProofBits = 204800 ∧
    v1Boot.bootProofBits / 8 = 25600 ∧ v1Boot.bootCommitBits / 8 = 16384 ∧
    v1Boot.cycleProofBits / 8 = 1645824

theorem v1BootSizes : V1BootSizes := by
  obtain ⟨-, h1, h2, -, -, -, h3, h4, h5, -, -, h6, h7, h8, h9⟩ := v1Boot_sizes
  refine ⟨h1, h2, h3, h4, by rw [h4], by rw [h5], h6, h7, by rw [h7], by rw [h8], by rw [h9]⟩

/-! ## Against the paper's tables -/

/-- Against Tables 4 and 5 at `k = 1`. Table 4's prover count
`t + k(k+1)/2 · binom(k + d − 2, k)` at v1's degree `d = 1` is `t = 4` ring elements, equal to
DR-001's count `t + binom(k + d, d) − 1 − k` there and to `foldMsgs`: at degree `1` the fold sends
`F` only. Table 5's `27.0` KB of commitments is the paper's `2κ = 108` ring elements of `256` bytes;
v1's `2κ = 34` ring elements of `512` bytes are `17408` bytes. -/
def V1VsTables : Prop :=
  v1.t + v1.k * (v1.k + 1) / 2 * (v1.k + v1.d - 2).choose v1.k = 4 ∧
    v1.t + (v1.k + v1.d).choose v1.d - 1 - v1.k = 4 ∧ v1.foldMsgs = 4 ∧
    2 * 54 * 256 = 27 * 1024 ∧ v1.foldCommitBits / 8 = 2 * v1.κ * 512 ∧
    v1.foldCommitBits / 8 = 17408

theorem v1VsTables : V1VsTables := by
  unfold V1VsTables
  decide

/-- v1's MSIS instances `(κ, m, N, q, β)` with ℓ∞ bounds: `HFoldExtraction` at the largest
accumulator bound `8192`, and every node of the extraction of a run of at most `64` folds
(`V1LaneFoldChain`), share `κ = 17`, `m = 2^19`, `N = 64` and `q`. The chain's bound
`16777216 = 2^24` is the largest bound of v1's runs and lies below `q/2`. DR-030 (section 4)
prices it at the key width `2^19` with `msis_cost.py`'s model of the lattice estimator (DR-033, item 5). For a
verdict antitone in the bound, hardness at the chain's instance is v1's whole MSIS
assumption. -/
def V1MSIS : Prop :=
  v1.msis .fold = ⟨17, 2 ^ 19, 64, 2 ^ 64 - 59, 8388608⟩ ∧
    v1.msis .chain = ⟨17, 2 ^ 19, 64, 2 ^ 64 - 59, 16777216⟩ ∧
    (∀ x ∈ v1.foldNormBounds, x ≤ v1.chainMSIS) ∧ 2 * v1.chainMSIS < v1.q ∧
    ∀ Hard : Params.MSISInstance → Prop,
      (∀ (i : Params.MSISInstance) (β : ℕ), β ≤ i.β → Hard i → Hard { i with β := β }) →
      Hard (v1.msis .chain) → MSISHardFor Hard v1

theorem v1MSIS : V1MSIS := by
  obtain ⟨hf, hc, hl⟩ := v1_msis
  rw [v1Modulus_eq] at hf hc
  refine ⟨hf, hc, v1_chainMSIS_largest, v1_foldChecks.foldNoWrap _ (by simp [foldNormBounds]),
    fun Hard hmono h => MSISHardFor.of_largest hmono (by rw [hl]; exact h)⟩

/-- The deferred boot's MSIS instances `(κ, m, N, q, β)` with ℓ∞ bounds: `HFoldExtraction` at
the largest accumulator bound, `BootExtraction` at PGL-Boot's output bound, and every node of
DR-004's repaired chain (`V1RepairedChain`) share `κ = 16`, `m = 2^20`, `N = 64` and `q`. The
chain's bound `112123904`, between `2^26` and `2^27`, is the largest norm bound of `v1Boot` and
lies below `q/2`; the lattice estimator's figure at it is in `paper/checks/msis_estimates.py`, and
the boot's parameters are to be chosen again (DR-004). For a verdict antitone in the
bound, hardness at the chain's instance is that profile's whole MSIS assumption. -/
def V1BootMSIS : Prop :=
  v1Boot.msis .fold = ⟨16, 2 ^ 20, 64, 2 ^ 64 - 59, 94419968⟩ ∧
    v1Boot.msis .boot = ⟨16, 2 ^ 20, 64, 2 ^ 64 - 59, 79739904⟩ ∧
    v1Boot.msis .chain = ⟨16, 2 ^ 20, 64, 2 ^ 64 - 59, 112123904⟩ ∧
    (∀ x ∈ v1Boot.normBounds, x ≤ v1Boot.chainMSIS) ∧ 2 * v1Boot.chainMSIS < v1Boot.q ∧
    ∀ Hard : Params.MSISInstance → Prop,
      (∀ (i : Params.MSISInstance) (β : ℕ), β ≤ i.β → Hard i → Hard { i with β := β }) →
      Hard (v1Boot.msis .chain) → MSISHardFor Hard v1Boot

theorem v1BootMSIS : V1BootMSIS := by
  obtain ⟨hf, hb, hc, hl⟩ := v1Boot_msis
  rw [v1Modulus_eq] at hf hb hc
  refine ⟨hf, hb, hc, v1Boot_chainMSIS_largest, v1Boot_checks.noWrap _ (by simp [normBounds]),
    fun Hard hmono h => MSISHardFor.of_largest hmono (by rw [hl]; exact h)⟩

/-! ## Axiom audit: targets and every library theorem of `Spec.Parameters.Profile` and `Spec.Parameters.V1` -/

#audit_axioms ProtogaLattice.Tests.Profile.modulusPrime
#audit_axioms ProtogaLattice.Tests.Profile.modulusChoice
#audit_axioms ProtogaLattice.Tests.Profile.sboxPermutation
#audit_axioms ProtogaLattice.Tests.Profile.v1StrongChallenges
#audit_axioms ProtogaLattice.Tests.Profile.checkAgrees
#audit_axioms ProtogaLattice.Tests.Profile.boundFormulas
#audit_axioms ProtogaLattice.Tests.Profile.scheduleBounds
#audit_axioms ProtogaLattice.Tests.Profile.runBounds
#audit_axioms ProtogaLattice.Tests.Profile.msisLargest
#audit_axioms ProtogaLattice.Tests.Profile.v1Profile
#audit_axioms ProtogaLattice.Tests.Profile.v1Words
#audit_axioms ProtogaLattice.Tests.Profile.v1Numbers
#audit_axioms ProtogaLattice.Tests.Profile.v1LaneSizes
#audit_axioms ProtogaLattice.Tests.Profile.v1BootProfile
#audit_axioms ProtogaLattice.Tests.Profile.v1BootNumbers
#audit_axioms ProtogaLattice.Tests.Profile.v1BaseChoice
#audit_axioms ProtogaLattice.Tests.Profile.v1BootSizes
#audit_axioms ProtogaLattice.Tests.Profile.v1VsTables
#audit_axioms ProtogaLattice.Tests.Profile.v1MSIS
#audit_axioms ProtogaLattice.Tests.Profile.v1BootMSIS

-- Spec.Parameters.Profile
#audit_axioms ProtogaLattice.Params.le_two_pow_clog2
#audit_axioms ProtogaLattice.Params.exists_eq_two_pow_iff
#audit_axioms ProtogaLattice.Params.rows_le_two_pow_t
#audit_axioms ProtogaLattice.Params.foldMsgs_eq
#audit_axioms ProtogaLattice.Params.accBound_succ
#audit_axioms ProtogaLattice.Params.accBound_mono
#audit_axioms ProtogaLattice.Params.foldMSISAt_accBound_le
#audit_axioms ProtogaLattice.Params.foldCheck_eq_true_iff
#audit_axioms ProtogaLattice.Params.check_eq_true_iff
#audit_axioms ProtogaLattice.Params.FoldChecks.prime
#audit_axioms ProtogaLattice.Params.FoldChecks.challengeSet
#audit_axioms ProtogaLattice.Params.Checks.accBound_add_one_le
#audit_axioms ProtogaLattice.Params.FoldChecks.two_mul_accBound_lt
#audit_axioms ProtogaLattice.Params.msis_beta_le_largest
#audit_axioms ProtogaLattice.Params.MSISHardFor.of_largest
-- Spec.Parameters.V1
#audit_axioms ProtogaLattice.Params.v1_foldCheck
#audit_axioms ProtogaLattice.Params.v1_foldChecks
#audit_axioms ProtogaLattice.Params.v1_check
#audit_axioms ProtogaLattice.Params.v1_shape
#audit_axioms ProtogaLattice.Params.v1_words
#audit_axioms ProtogaLattice.Params.v1_bounds
#audit_axioms ProtogaLattice.Params.v1_sizes
#audit_axioms ProtogaLattice.Params.v1_msis
#audit_axioms ProtogaLattice.Params.v1_chainMSIS_largest
#audit_axioms ProtogaLattice.Params.v1Boot_check
#audit_axioms ProtogaLattice.Params.v1Boot_checks
#audit_axioms ProtogaLattice.Params.v1Boot_shape
#audit_axioms ProtogaLattice.Params.v1Boot_bounds
#audit_axioms ProtogaLattice.Params.v1Boot_repair_bounds
#audit_axioms ProtogaLattice.Params.v1Boot_sizes
#audit_axioms ProtogaLattice.Params.v1Boot_repair_sizes
#audit_axioms ProtogaLattice.Params.v1Boot_msis
#audit_axioms ProtogaLattice.Params.v1Boot_base_choice
#audit_axioms ProtogaLattice.Params.v1Boot_chainMSIS_largest
#audit_axioms ProtogaLattice.Params.v1NoRepair_numbers
#audit_axioms ProtogaLattice.Params.v1NoRepair_check

end ProtogaLattice.Tests.Profile
