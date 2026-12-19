import ProtogaLattice.Proofs.Compression.Batch.Security

/-! # Charging circuit size across the producer's private tapes -/

namespace ProtogaLattice.RoK.Batch.Profile

open Finset Gates
open scoped BigOperators Classical

noncomputable section

set_option maxRecDepth 4096
attribute [local irreducible] Verify Invalid Check verify decode

variable {e k : ℕ} (P : Profile e k) (enc : Encoding P.Paths P.Index)
  {Tape : Type} [Fintype Tape] [Nonempty Tape] (A : Tape → Prover k)
  (s : Tape → SampleSpace (Row k) → Request k) (size : Tape → ℕ)

def meanSize := 𝔼 r, (size r : ℝ)

theorem average (adm : ∀ r, Admitted (A r) (size r))
    (hard : MatrixMSIS solverBudget (1/2^12)) :
    P.success enc A s ≤ replayError + 1/2^12 + meanSize size / (circuitBudget + 1 : ℝ) := by
  let rate := replayError + (1:ℝ)/2^12
  have nonneg : 0 ≤ rate := by unfold rate replayError retryLoss; positivity
  have mean : (𝔼 r, (rate + (size r : ℝ) / (circuitBudget + 1 : ℝ))) =
      rate + meanSize size / (circuitBudget + 1 : ℝ) := by
    simp only [meanSize,div_eq_mul_inv,expect_add_distrib,← expect_mul,Fintype.expect_const]
  refine le_trans ?_ mean.le
  refine expect_le_expect fun r _ => ?_
  by_cases within : size r ≤ circuitBudget
  · have cap : Admitted (A r) circuitBudget := Build.pad (adm r) within
    exact (P.false_bound enc (A r) regular cap (s r) hard).trans (le_add_of_nonneg_right (by positivity))
  · have top : (1:ℝ) ≤ (size r : ℝ) / (circuitBudget + 1 : ℝ) := by
      rw [le_div_iff₀ (by positivity),one_mul]
      exact_mod_cast Nat.lt_of_not_ge within
    refine le_trans ?_ (top.trans (le_add_of_nonneg_left nonneg))
    refine le_trans ?_ (Fintype.expect_const (ι := Key) (1 : ℝ)).le
    refine expect_le_expect fun M _ => ?_
    refine le_trans ?_ (Fintype.expect_const (ι := Oracle k) (1 : ℝ)).le
    refine expect_le_expect fun O _ => ?_
    split_ifs <;> norm_num

omit [Nonempty Tape] in
theorem mean_numerical (h : meanSize size ≤ 2^61) :
    replayError + 1/2^12 + meanSize size / (circuitBudget + 1 : ℝ) < 1/2^10 := by
  refine lt_of_le_of_lt (add_le_add le_rfl (div_le_div_of_nonneg_right h (by positivity))) ?_
  norm_num [replayError,retryLoss,circuitBudget,fee,retries]

end
end ProtogaLattice.RoK.Batch.Profile
