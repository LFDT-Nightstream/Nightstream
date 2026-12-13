import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainPrefix

/-! # One read allowance along a nested sequence of history stages -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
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
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost

variable (key : KeyInput) (stages : Fin 64 → Stage key)
  (extendsPath : Extends key stages) (S : ℕ) (budget : ∀ i, MixedBound (stages i) S)
local notation "a" => key.app
local notation "seed" => List.ofFn key.seed
local notation "rows" => submissions key stages

theorem packet_index : IndexedRows a seed (rows) := by
  intro i
  exact projection_index a seed (pending key (stages i)) i

include extendsPath budget

theorem path_count (ops : File a seed → Exec.Transcript) (site : EligibleSite a seed ops)
    (p : World) : (sharedKeys a seed (rows) ops p).card ≤ S + 64 := by
  refine (union_extra _ _ _ (packet_coverage key stages extendsPath ops site p)).trans ?_
  apply Nat.add_le_add_right
  refine (List.toFinset_card_le _).trans ?_
  rw [batch_length]
  exact CheckpointPermutation.trace_bound _ (mixed_bound a seed _ S (budget 0))

theorem path_stages : StageBudget a seed (rows) (S + 69615) := by
  intro op site
  apply expect_le univ_nonempty
  intro p _
  exact Nat.cast_le.mpr ((path_count key stages extendsPath S budget op site p).trans (by omega))

theorem path_sum (slack m n k cap : ℕ) (room : S + 69615 < Q^5) :
    (∑ i, tapeMiss a seed (rows i) slack m n (S + 69615) k cap) ≤
      sharedLoss slack m n (S + 69615) k cap :=
  shared_sum a seed (rows) slack m n _ k cap (packet_index key stages)
    (fun i => projection_budget a seed _ S (pending_budget key _ S (budget i)) i)
    room (path_stages key stages extendsPath S budget)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
