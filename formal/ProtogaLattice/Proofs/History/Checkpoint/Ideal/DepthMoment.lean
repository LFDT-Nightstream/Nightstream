import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportExamples

/-! # Prediction of a uniformly chosen table of fold depths -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

namespace Depth
variable {X : Type} [Fintype X]

def hits (f guess : X → Fin 64) : ℕ := ∑ x, if f x = guess x then 1 else 0

theorem depth_sum (y : Fin 64) :
    ∑ j : Fin 64, (2:ℝ)^(if j = y then 1 else 0 : ℕ) = 65 := by
  have point (j : Fin 64) :
      (2:ℝ)^(if j = y then 1 else 0 : ℕ) = 1 + if j = y then 1 else 0 := by
    split <;> norm_num
  simp_rw [point]
  rw [sum_add_distrib,Fintype.sum_ite_eq']
  norm_num

theorem moment (guess : X → Fin 64) :
    (𝔼 f, (2:ℝ) ^ hits f guess) = (65/64:ℝ) ^ Fintype.card X := by
  rw [Fintype.expect_eq_sum_div_card]
  simp only [hits,← prod_pow_eq_pow_sum]
  rw [← Fintype.prod_sum (fun x j => (2:ℝ)^(if j = guess x then 1 else 0 : ℕ))]
  simp only [depth_sum,prod_const,card_univ,Fintype.card_fun,Fintype.card_fin,
    Nat.cast_pow,Nat.cast_ofNat,div_pow]

theorem moment_ceiling (N : ℕ) : (65/64:ℝ)^N ≤ 2^(N/44+1) := by
  have step : (65/64:ℝ)^44 ≤ 2 := by norm_num
  calc
    _ ≤ (65/64:ℝ)^(44*(N/44+1)) := pow_le_pow_right₀ (by norm_num) (by omega)
    _ ≤ _ := by rw [pow_mul]; exact pow_le_pow_left₀ (by positivity) step _

theorem linearize (n b : ℕ) : (n:ℝ) ≤ b + (2:ℝ)^n / 2^b := by
  rcases le_total n b with h|h
  · exact (Nat.cast_le.mpr h).trans (le_add_of_nonneg_right (by positivity))
  rw [div_eq_mul_inv,← pow_sub₀ _ (by norm_num : (2:ℝ) ≠ 0) h]
  have bound := Nat.lt_two_pow_self (n := n-b)
  have step : n ≤ b + 2^(n-b) := by omega
  exact_mod_cast step

end Depth
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
