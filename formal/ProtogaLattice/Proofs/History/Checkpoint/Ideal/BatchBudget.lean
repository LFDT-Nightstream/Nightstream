import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BatchStage
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SharedReads

/-! # The common producer pays for its prefix once and one further key per row -/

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
theorem union_extra {X : Type} (base : Finset X) (sets : Fin 64 → Finset X)
    (extra : Fin 64 → Option X) (cover : ∀ i, sets i ⊆ base ∪ (extra i).toFinset) :
    (univ.biUnion sets).card ≤ base.card + 64 := by
  have sub : univ.biUnion sets ⊆ base ∪ univ.biUnion (fun i => (extra i).toFinset) := by
    intro x mem
    obtain ⟨i,ok,seen⟩ := mem_biUnion.mp mem
    exact mem_union.mpr ((mem_union.mp (cover i seen)).imp_right fun h => mem_biUnion.mpr ⟨i,ok,h⟩)
  refine (card_le_card sub).trans ((card_union_le ..).trans (Nat.add_le_add_left ?_ _))
  refine card_biUnion_le.trans ?_
  have each (i : Fin 64) : (extra i).toFinset.card ≤ 1 := by cases extra i <;> simp
  simpa using sum_le_sum (s := univ) (fun i _ => each i)

variable (a : Application) (seed : List UInt8) (B : Batch a seed) (S : ℕ) (bound : MixedBound B S)
include bound
local notation "rows" => projection a seed B

theorem batch_stage_count (ops : File a seed → Exec.Transcript) (site : EligibleSite a seed ops)
    (p : World) : (sharedKeys a seed (rows) ops p).card ≤ S + 64 := by
  refine (union_extra _ _ (projectedKey a seed B ops p) (batch_cover a seed B ops site p)).trans ?_
  apply Nat.add_le_add_right
  refine (List.toFinset_card_le _).trans ?_
  rw [batch_length]
  exact CheckpointPermutation.trace_bound _ (mixed_bound a seed B S bound)

theorem batch_stages : StageBudget a seed (rows) (S + 69615) := by
  intro op site
  apply expect_le univ_nonempty
  intro p _
  exact Nat.cast_le.mpr ((batch_stage_count a seed B S bound op site p).trans (by omega))

theorem batch_reads (room : S + 69615 < Q^5) (g : Fin 64 → Predictor seed) :
    (∑ i, predictedRate a seed (rows i) (g i)) ≤ predictionFee (S + 69615) :=
  shared_reads a seed (rows) (projection_index a seed B) _ (projection_budget a seed B S bound)
    room (batch_stages a seed B S bound) g

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
