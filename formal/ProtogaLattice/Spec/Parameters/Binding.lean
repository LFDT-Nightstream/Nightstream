import ProtogaLattice.Spec.Parameters.Knowledge
import Mathlib.Algebra.Order.Ring.Pow

/-!
# v1's binding route: the binding break's bound, its MSIS instance and the extractor's search

DR-002's binding route rewinds only `c` and compares accepted outputs. Its numbers that do not
depend on the step's front end:

* `bindMSIS`: the binding break of the binding route compares accepted outputs, `6Tγ` at the
  largest accumulator bound (`Protocols.vecNorm_rewindCollision_one_le`). At v1, without a boot,
  it is `6291456`, between `2^{22}` and `2^{23}`, below the fold's `8Tγ = 8388608` and the run's
  chain bound `16777216` (`v1_bindMSIS`). At the deferred boot's profile it is `70814976`
  (`v1Boot_bindMSIS`). `bindMSISInstance` is its MSIS instance, the fold's with the smaller
  bound.

The extractor's search is capped at `M = 121 · 2^{121}` samples (`v1BindCap`), so that a bad
fraction of at least `2^{−121}` is missed with probability at most `2^{−121}`:

* `v1_bindCap_miss`: when at least a `2^{−121}` fraction of the tuples breaks binding, all `M`
  samples miss with probability at most `2^{−121}` (Bernoulli's inequality,
  `one_sub_pow_mul_le`);
* `bindCost_large`: at least `e₀` above a step error `e ≤ 2e₀`, the expected number of prover
  calls `2 + ε/(ε − e)` is at most `5`.

The step's error and threshold (DR-027 section 8, "The binding route"):

* `bindStepError U`: the binding route's error for a front end of `U` units,
  `U/|E| + (2(n + ν − 1) + t + 1)/|C|`, whose `C`-part is AFK22's count for `σ`, `δ`, `α_f` and
  `c`. At v1 it is `U/q² + 23/5^64` (`v1_bindStepError`). v1's step's count proves
  `(ν + t)/|C| = 3/|C|` (`Protocols.lane_bindError_eq`), so `23` keeps a slack of `20/|C|`.
* `v1BindThreshold U = bindStepError U + 2^{−121}`: below `3/2^{121}` for `U ≤ 255`, and the
  extractor's expected calls `2 + τM` below `365` (`v1_bindThreshold_le`). v1's step on the lane
  cube spends `236` units (`V1LaneBindArithmetic`).
* `bind_success_of`: above the threshold, the share of the coins on which the capped search wins,
  which `V1LaneBindKnowledge` turns into v1's knowledge claim for its step.
-/

namespace ProtogaLattice.Params

variable (p : Params)

/-- The binding route's MSIS bound: `6Tγ` at the largest accumulator bound. -/
def bindMSIS : ℕ := 6 * p.T * p.foldOut

/-- The binding route's MSIS instance: the fold's key with the bound `6Tγ`. -/
def bindMSISInstance : MSISInstance := ⟨p.κ, p.m, p.N, p.q, p.bindMSIS⟩

/-- The binding route's MSIS bound at v1: `6Tγ = 6291456` at `γ = 8192`, between `2^{22}` and
`2^{23}`, below the fold's `8Tγ = 8388608` and the run's chain bound `16777216`; its instance is
the fold's key with a smaller bound. -/
theorem v1_bindMSIS :
    v1.bindMSIS = 6291456 ∧ 2 ^ 22 < v1.bindMSIS ∧ v1.bindMSIS < 2 ^ 23 ∧
      v1.foldMSIS = 8 * v1.T * v1.foldOut ∧ v1.bindMSIS < v1.foldMSIS ∧
      v1.bindMSIS < v1.chainMSIS ∧
      v1.bindMSISInstance = ⟨17, 2 ^ 19, 64, v1Modulus, 6291456⟩ ∧
      v1.bindMSISInstance = { v1.msis .fold with β := v1.bindMSIS } := by
  decide

/-- The binding route's MSIS bound at the deferred boot's profile: `6Tγ = 70814976` at
`γ = 92207`, between `2^{26}` and `2^{27}`, below the fold's `8Tγ = 94419968` and the boot's
`79739904`. -/
theorem v1Boot_bindMSIS :
    v1Boot.bindMSIS = 70814976 ∧ 2 ^ 26 < v1Boot.bindMSIS ∧ v1Boot.bindMSIS < 2 ^ 27 ∧
      v1Boot.foldMSIS = 8 * v1Boot.T * v1Boot.foldOut ∧ v1Boot.bindMSIS < v1Boot.foldMSIS ∧
      v1Boot.bindMSIS < v1Boot.bootMSIS ∧
      v1Boot.bindMSISInstance = ⟨16, 2 ^ 20, 64, v1Modulus, 70814976⟩ ∧
      v1Boot.bindMSISInstance = { v1Boot.msis .fold with β := v1Boot.bindMSIS } := by
  decide

/-! ## The extractor at v1 -/

/-- Bernoulli's inequality for the search's misses: `(1 − x)^n (1 + n x) ≤ 1` for
`0 ≤ x ≤ 1`. -/
theorem one_sub_pow_mul_le {x : ℚ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (n : ℕ) :
    (1 - x) ^ n * (1 + n * x) ≤ 1 := by
  have h1 : 1 + n * x ≤ (1 + x) ^ n := one_add_mul_le_pow (by linarith) n
  have h2 : (1 - x) ^ n * (1 + x) ^ n ≤ 1 := by
    rw [← mul_pow]
    exact pow_le_one₀ (by nlinarith) (by nlinarith)
  exact (mul_le_mul_of_nonneg_left h1 (pow_nonneg (by linarith) n)).trans h2

/-- The search's cap at v1: `M = 121 · 2^{121}` samples. -/
def v1BindCap : ℕ := 121 * 2 ^ 121

/-- At v1, if at least a `2^{−121}` fraction `Δ ≤ 1` of the tuples is bad, all `M` samples miss
with probability `(1 − Δ)^M ≤ 2^{−121}`. -/
theorem v1_bindCap_miss {Δ : ℚ} (hΔ : 1 / 2 ^ 121 ≤ Δ) (hΔ1 : Δ ≤ 1) :
    (1 - Δ) ^ v1BindCap ≤ 1 / 2 ^ 121 := by
  have hΔ0 : 0 ≤ Δ := le_trans (by positivity) hΔ
  have h1Δ : 0 ≤ 1 - Δ := sub_nonneg.mpr hΔ1
  have h2 : (2 : ℚ) ≤ 1 + ((2 ^ 121 : ℕ) : ℚ) * Δ := by
    rw [div_le_iff₀ (by positivity)] at hΔ
    push_cast
    linarith
  have hb := one_sub_pow_mul_le hΔ0 hΔ1 (2 ^ 121)
  have hnn : 0 ≤ (1 - Δ) ^ (2 ^ 121) := pow_nonneg h1Δ _
  have hhalf : (1 - Δ) ^ (2 ^ 121) ≤ 1 / 2 := by
    rw [le_div_iff₀ (by norm_num : (0 : ℚ) < 2)]
    exact (mul_le_mul_of_nonneg_left h2 hnn).trans hb
  calc (1 - Δ) ^ v1BindCap = ((1 - Δ) ^ (2 ^ 121)) ^ 121 := by
        rw [v1BindCap, mul_comm, pow_mul]
    _ ≤ (1 / 2) ^ 121 := pow_le_pow_left₀ hnn hhalf 121
    _ = 1 / 2 ^ 121 := by norm_num

/-- At least `e₀` above a step error `e ≤ 2e₀`, the expected number of calls `2 + ε/(ε − e)` is
at most `5`. -/
theorem bindCost_large {e e₀ ε : ℚ} (he₀ : 0 < e₀) (hee : e ≤ 2 * e₀) (hε : e + e₀ ≤ ε) :
    2 + ε / (ε - e) ≤ 5 := by
  have hpos : 0 < ε - e := by linarith
  have h : ε / (ε - e) ≤ 3 := by
    rw [div_le_iff₀ hpos]
    linarith
  linarith

/-- v1's step's binding error for a front end of `U` units: `U/|E| + (2(n − 1) + t + 1)/|C|`,
whose `C`-part is the budget `23` that v1's `ν + t = 3` fits inside
(`Protocols.stack_bindError_eq`). -/
def bindStepError (U : ℕ) : ℚ :=
  (U : ℚ) / p.ncFieldSize + ((2 * (p.rows - 1) + p.t + 1 : ℕ) : ℚ) / p.challengeCount

/-- The extractor's threshold for v1's step: `bindStepError U + 2^{−121}`. -/
def v1BindThreshold (U : ℕ) : ℚ :=
  v1.bindStepError U + 1 / 2 ^ 121

/-- `bindStepError U` at v1: `U/q² + 23/5^64`. -/
theorem v1_bindStepError (U : ℕ) :
    v1.bindStepError U = (U : ℚ) / (v1Modulus : ℚ) ^ 2 + 23 / 5 ^ 64 := by
  obtain ⟨hC, hE, -⟩ := v1_rounds
  rw [bindStepError, hC, hE, show 2 * (v1.rows - 1) + v1.t + 1 = 23 by decide]
  push_cast
  ring

/-- For at most `255` units the binding error is at least `1/5^64` and below `2^{−120}`, and the
threshold below `3/2^{121}`; the expected calls below the threshold, `2 + τM`, are below `365`. -/
theorem v1_bindThreshold_le {U : ℕ} (hU : U ≤ 255) :
    (1 : ℚ) / 5 ^ 64 ≤ v1.bindStepError U ∧ v1.bindStepError U < 2 * (1 / 2 ^ 121) ∧
      v1BindThreshold U < 3 / 2 ^ 121 ∧ 2 + v1BindThreshold U * v1BindCap < 365 := by
  have hU' : (U : ℚ) ≤ 255 := by exact_mod_cast hU
  have hq : (0 : ℚ) < (v1Modulus : ℚ) ^ 2 := by norm_num [v1Modulus]
  have hle : (U : ℚ) / (v1Modulus : ℚ) ^ 2 ≤ 255 / (v1Modulus : ℚ) ^ 2 :=
    div_le_div_of_nonneg_right hU' hq.le
  have h0 : (0 : ℚ) ≤ (U : ℚ) / (v1Modulus : ℚ) ^ 2 := by positivity
  have hτ : v1BindThreshold U = (U : ℚ) / (v1Modulus : ℚ) ^ 2 + 23 / 5 ^ 64 +
      1 / 2 ^ 121 := by
    rw [v1BindThreshold, v1_bindStepError]
  have h255 : (255 : ℚ) / (v1Modulus : ℚ) ^ 2 + 23 / 5 ^ 64 < 2 * (1 / 2 ^ 121) := by
    norm_num [v1Modulus]
  have hM : (255 / (v1Modulus : ℚ) ^ 2 + 23 / 5 ^ 64 + 1 / 2 ^ 121) * v1BindCap < 363 := by
    norm_num [v1Modulus, v1BindCap]
  have hMpos : (0 : ℚ) < v1BindCap := by norm_num [v1BindCap]
  rw [v1_bindStepError, hτ]
  refine ⟨by linarith [show (0 : ℚ) < 22 / 5 ^ 64 by norm_num], by linarith, by linarith, ?_⟩
  have := mul_le_mul_of_nonneg_right (show (U : ℚ) / (v1Modulus : ℚ) ^ 2 + 23 / 5 ^ 64 +
    1 / 2 ^ 121 ≤ 255 / (v1Modulus : ℚ) ^ 2 + 23 / 5 ^ 64 + 1 / 2 ^ 121 by linarith)
    hMpos.le
  linarith

/-- The success bound above the threshold for a binding error `e₀ ≥ 1/5^64`: for a step error
`0 ≤ e ≤ e₀` and `e₀ + 2^{−121} ≤ ε ≤ 1`, `(ε − 1/5^64)(1 − (1 − (ε − e))^M) ≥ ε − (e₀ + 2^{−121})`
with `M = 121 · 2^{121}`. -/
theorem bind_success_of {e₀ e ε : ℚ} (h₀ : 1 / 5 ^ 64 ≤ e₀) (he0 : 0 ≤ e) (he : e ≤ e₀)
    (hε : e₀ + 1 / 2 ^ 121 ≤ ε) (hε1 : ε ≤ 1) :
    ε - (e₀ + 1 / 2 ^ 121) ≤ (ε - 1 / 5 ^ 64) * (1 - (1 - (ε - e)) ^ v1BindCap) := by
  have hmiss := v1_bindCap_miss (Δ := ε - e) (by linarith) (by linarith)
  have h6 : (1 : ℚ) / 5 ^ 64 < 1 / 2 ^ 121 := by norm_num
  have hε0 : 0 ≤ ε - 1 / 5 ^ 64 := by linarith
  have hlow : 1 - 1 / 2 ^ 121 ≤ 1 - (1 - (ε - e)) ^ v1BindCap := by linarith
  calc ε - (e₀ + 1 / 2 ^ 121) ≤ (ε - 1 / 5 ^ 64) * (1 - 1 / 2 ^ 121) := by
        have h3 : (1 : ℚ) / 5 ^ 64 * (1 / 2 ^ 121) ≥ 0 := by positivity
        nlinarith
    _ ≤ (ε - 1 / 5 ^ 64) * (1 - (1 - (ε - e)) ^ v1BindCap) :=
        mul_le_mul_of_nonneg_left hlow hε0

end ProtogaLattice.Params
