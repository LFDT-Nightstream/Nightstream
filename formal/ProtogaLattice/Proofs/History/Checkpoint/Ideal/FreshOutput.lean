import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Observed
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Uniform

/-! # One block test after any history of distinct or repeated forward queries -/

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

open CheckpointFullOutput (Unused current_unused)
open CheckpointLambdaUniform (block_card restrict_output)

noncomputable def blockFee (N : ℕ) (δ : ℝ) := δ*((Q:ℝ)^16/(Q^16-N : ℕ))

theorem output_bound (test : Block → Prop) (δ : ℝ)
    (bound : (𝔼 b, indicator (test b)) ≤ δ)
    (N : ℕ) (room : N < Q^5) {h : List (Block × Block)} {x : Block}
    (base : Completion h) (fresh : x ∉ h.map Prod.fst) (size : h.length ≤ N) :
    (𝔼 p : Completion h, indicator (test (p.val x))) ≤ blockFee N δ := by
  let b : Unused h := ⟨base.val x,current_unused fresh base⟩
  let e := CheckpointFullOutput.split fresh b
  let : Nonempty (CheckpointFullOutput.Reference x b.val h) := ⟨(e base).1⟩
  have space : N < Fintype.card Block := by
    rw [block_card]
    exact lt_of_lt_of_le room (by decide +kernel)
  have usable : (𝔼 y : Unused h, indicator (test y.val)) ≤ blockFee N δ := by
    have rate : (𝔼 z, if decide (test z) then (1:ℝ) else 0) ≤ δ := by
      simpa only [decide_eq_true_eq,indicator] using bound
    simpa only [decide_eq_true_eq,indicator,blockFee,block_card,Nat.cast_pow] using
      restrict_output (fun v => decide (test v)) δ rate h N size space
  rw [CheckpointFullOutput.independent fresh b]
  refine expect_le univ_nonempty fun ref _ => ?_
  have out (y : Unused h) : (e.symm (ref,y)).val x = y.val :=
    CheckpointFullOutput.replace_at ref.val x y.val
  change (𝔼 y, indicator (test ((e.symm (ref,y)).val x))) ≤ _
  simp_rw [out]
  exact usable

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
