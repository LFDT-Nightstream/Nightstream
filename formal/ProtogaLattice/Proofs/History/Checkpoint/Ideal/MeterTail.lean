import ProtogaLattice.Proofs.History.Checkpoint.Ideal.MeterBound

/-! # Joint loss when over-budget recoveries are counted as failures -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel

theorem over_indicator (accept miss : Prop) (cost cap : ℕ) :
    indicator (accept ∧ (miss ∨ cap < cost)) ≤
      indicator (accept ∧ miss) + (cost:ℝ) / ((cap:ℝ)+1) := by
  have pos : 0 ≤ (cost:ℝ) / ((cap:ℝ)+1) := by positivity
  by_cases over : cap < cost
  · have fee : 1 ≤ (cost:ℝ) / ((cap:ℝ)+1) := by
      rw [le_div_iff₀ (by positivity),one_mul]
      exact_mod_cast (show cap+1 ≤ cost from over)
    unfold indicator
    split <;> split <;> linarith only [fee]
  · simp only [over,or_false]
    exact le_add_of_nonneg_right pos

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ) (r : Prices)

noncomputable def overBudget (cap : ℕ) :=
  𝔼 i, 𝔼 t : Retry.Tape (Coins slack m N k) n,
    let out := recover a seed A slack m n N k r i t
    indicator ((result A (initial a seed slack m i)).isSome = true ∧ (out.1 = none ∨ cap < out.2))

theorem over_mean (cap : ℕ) :
    overBudget a seed A slack m n N k r cap ≤
      failure a seed A slack m n N k + spent a seed A slack m n N k r / ((cap:ℝ)+1) := by
  rw [← recover_miss a seed A slack m n N k r]
  unfold spent recoverMiss
  simp only [div_eq_mul_inv,Finset.expect_mul,← expect_add_distrib]
  apply expect_le_expect
  intro i _
  apply expect_le_expect
  intro t _
  rw [← div_eq_mul_inv]
  exact over_indicator _ _ _ cap

theorem over_work
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) (cap : ℕ) :
    overBudget a seed A slack m n N k r cap ≤ failure a seed A slack m n N k +
      workBound N m slack r / ((cap:ℝ)+1) :=
  (over_mean a seed A slack m n N k r cap).trans
    (add_le_add le_rfl
      (div_le_div_of_nonneg_right (spent_bound a seed A slack m n N k r budget room) (by positivity)))

theorem over_bound
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) (cap : ℕ) :
    overBudget a seed A slack m n N k r cap ≤ returnBound N m n slack + samplingFee N m k slack +
      workBound N m slack r / ((cap:ℝ)+1) :=
  (over_work a seed A slack m n N k r budget room cap).trans
    (add_le_add (private_failure a seed A slack m n N k budget room) le_rfl)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
