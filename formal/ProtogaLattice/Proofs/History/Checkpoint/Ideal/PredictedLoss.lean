import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PredictedFront
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PredictedRounds

/-! # Joint evidence loss under a uniform public forward permutation -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
attribute [local irreducible] BadRead Hit

noncomputable def predictionFee (N : ℕ) := N * frontFee N + remainingFee N

noncomputable def returnBound (N m n slack : ℕ) :=
  replayLoss N m slack + (N * (1/((n:ℝ)+1)) + predictionFee N)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (g : Predictor seed)
    (slack m n N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5)
include budget room

omit budget room in
theorem prediction_stages : predictedRate a seed A g ≤
    (𝔼 p, indicator (¬ escape a seed A p ∧ Marked a seed A g (FrontHit a seed A) p)) +
    (𝔼 p, indicator (¬ escape a seed A p ∧ Marked a seed A g (LaterHit a seed A) p)) := by
  have point (p : World) : indicator (¬escape a seed A p ∧ PredictedRead a seed A g p) ≤
      indicator (¬escape a seed A p ∧ Marked a seed A g (FrontHit a seed A) p) +
      indicator (¬escape a seed A p ∧ Marked a seed A g (LaterHit a seed A) p) := by
    have pos (u : Prop) : 0 ≤ indicator u := by unfold indicator; split <;> norm_num
    by_cases h : ¬escape a seed A p ∧ PredictedRead a seed A g p
    · rw [indicator,ite_eq_left h]
      obtain ⟨clean,r,w,out,eq,bad⟩ := h
      rcases split_read a seed A _ _ p bad with front | later
      · apply le_add_of_le_of_nonneg _ (pos _)
        exact (ite_eq_left (show ¬escape a seed A p ∧ Marked a seed A g (FrontHit a seed A) p from
          ⟨clean,r,_,w,out,rfl,eq,front⟩)).symm.le
      · apply le_add_of_nonneg_of_le (pos _)
        exact (ite_eq_left (show ¬escape a seed A p ∧ Marked a seed A g (LaterHit a seed A) p from
          ⟨clean,r,_,w,out,rfl,eq,later⟩)).symm.le
    rw [indicator,ite_eq_right h]
    exact add_nonneg (pos _) (pos _)
  apply le_trans (expect_le_expect fun p _ => point p)
  rw [expect_add_distrib]

theorem predicted_read : predictedRate a seed A g ≤ predictionFee N := by
  refine (prediction_stages a seed A g).trans ?_
  exact add_le_add (marked_front a seed A g N budget room) (marked_later a seed A g N budget room)

theorem joint_failure :
    (𝔼 i, returnFailure a seed A slack m n i) ≤ returnBound N m n slack :=
  (return_loss a seed A slack m n N budget room).trans
    (add_le_add le_rfl (add_le_add le_rfl (predicted_read a seed A _ N budget room)))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
