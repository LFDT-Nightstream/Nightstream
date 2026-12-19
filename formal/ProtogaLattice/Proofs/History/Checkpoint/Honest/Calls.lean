import ProtogaLattice.Proofs.History.Checkpoint.Honest.Submission

/-! # Guarded budget for the honest producer and its verified submission -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointBlockWork CheckpointBlockExposure CheckpointPermutation CheckpointVerifierBudget
  HistoryAddressResume HistoryChallengeSchedule OracleComp
open CheckpointBlockChosen (World Producer)
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8)
local notation "X" => a.lane seed
local notation "Q" => Params.v1Modulus
variable (ps : (a.lane seed).ProverState)

theorem schedule_budget (f : File a seed) :
    listCost (HistoryFileSchedule.reads a seed f) ≤ 33 * rowCost a seed := by
  unfold listCost
  refine (List.sum_le_length_nsmul _ (rowCost a seed) ?_).trans ?_
  · intro _ h
    obtain ⟨entry,mem,rfl⟩ := List.mem_map.mp h
    exact (callBound_words entry.1 entry.2).trans
      ((prefix_words (CheckpointBlockPrior.scheduled_prefix a seed f entry.1 entry.2 mem)).trans
        (checkpoint_words a seed f))
  · rw [List.length_map,(HistoryFileSchedule.schedule a seed f).2.1,smul_eq_mul]

theorem producer_bound :
    MixedBound (producer a seed ps) (33 * rowCost a seed) := by
  rw [producer,mapBudget]
  apply adaptive_budget
  intro H
  let G := fun tr n => H (tr,n)
  change (addresses (runLog (answer G) (issue a seed ps))).Nodup ∧
    listCost (addresses (runLog (answer G) (issue a seed ps))) ≤ _
  rw [issue_schedule]
  exact ⟨List.Nodup.of_map Prod.fst (HistoryFileSchedule.schedule a seed _).1,schedule_budget a seed _⟩

theorem guarded :
    MixedBound (guard a seed (verified a seed (producer a seed ps))) (68 * rowCost a seed) := by
  rw [show 68 * rowCost a seed = 33 * rowCost a seed + 35 * rowCost a seed by omega]
  exact guarded_verified_budget a seed _ _ (producer_bound a seed ps)

end ProtogaLattice.Exec.IVC.HistoryHonest
