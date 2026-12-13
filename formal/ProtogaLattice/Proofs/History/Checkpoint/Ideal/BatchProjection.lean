import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BatchPrefix

/-! # Separate guarded row verifiers after a single adaptive submission -/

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
open CheckpointVerifierBudget
variable (a : Application) (seed : List UInt8)

abbrev Rows := Fin 64 → Option (Submission a seed)
abbrev Batch := OracleComp Mixed (Rows a seed)

def chooseRow (i : Fin 64) (rows : Rows a seed) :=
  (rows i).filter (fun r => r.1.folds == i.val)

variable (B : Batch a seed)
def projection (i : Fin 64) : Producer a seed := chooseRow a seed i <$> B

local notation "low" => simulateQ (lower a seed)
local notation "row" => projection a seed B
noncomputable def batchResult (p : World) := evalWithAnswerFn (CheckpointPermutation.answers p) (low B)

theorem projection_checked (i : Fin 64) (p : World) (r : Submission a seed)
    (ok : result (row i) (environment a seed p) = some r) :
    chooseRow a seed i (batchResult a seed B p) = some r := by
  have got := ((verified_row a seed p (row i) r).mp ((original_result a seed (row i) p).symm.trans ok)).1
  rw [projection,simulateQ_map,evalWithAnswerFn_map] at got
  exact got

theorem projection_index : IndexedRows a seed (row) := by
  intro i p r got _
  have selected := projection_checked a seed B i p r got
  rw [chooseRow,Option.filter_eq_some_iff] at selected
  exact eq_of_beq selected.2

theorem projection_prefix (i : Fin 64) :
    ∃ K, checkedProgram a seed (row i) = low B >>= K := by
  simp only [checkedProgram,CheckpointPermutation.guard,CheckpointBlockExposure.verified,projection,← bind_pure_comp,
    bind_assoc,simulateQ_bind]
  exact ⟨_,rfl⟩

theorem projection_budget (S : ℕ) (bound : MixedBound B S) (i : Fin 64) :
    MixedBound (CheckpointPermutation.guard a seed (verified a seed (row i))) (S + 69615) := by
  have raw := (mapBudget B (chooseRow a seed i) S).mpr bound
  have h := guarded_verified_budget a seed (row i) S raw
  have width : (a.lane seed).dk.cs.w = 4 := rfl
  simp only [rowCost,width] at h
  exact h

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
