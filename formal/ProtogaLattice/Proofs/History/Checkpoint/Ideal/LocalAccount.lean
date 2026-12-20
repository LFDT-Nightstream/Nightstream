import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalFile
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalMargin

/-! # Accounting for missing evidence and explicit reports on the same file -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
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
open CheckpointFullOutput
open CheckpointPairFuel (limit)

variable (key : KeyInput) (c : Profile) (B : Submit)
local notation "first" => root key B
local notation "fixed" => CheckpointDeployedWorld.world

attribute [local irreducible] total drive idealRate pinnedRate

theorem complete_budget (S : ℕ) (bound : MixedBound B S) (t : Tapes c.width) :
    MixedBound (drive key c (first) t 64) (S + 64*1989) :=
  drive_budget key c _ t S (root_budget key B S bound) 64

theorem ideal_account :
    idealRate (Failed key c B) ≤ idealRate (Disagree key c (first)) +
      idealRate (Reports key c B) + idealRate (Lost key c (first)) := by
  unfold idealRate
  simp only [← expect_add_distrib]
  apply expect_le_expect
  intro t _
  apply expect_le_expect
  intro p _
  have h := Delivery.account_events (acc := Failed key c B t p) (pairs := False)
    (ker := Disagree key c (first) t p) (dig := Reports key c B t p)
    (failure := Lost key c (first) t p) fun fail found =>
      Or.inr ((file_failure key c B t p fail).imp_right fun last => last.resolve_right found)
  simpa only [show indicator False = 0 by simp [indicator],zero_add] using h

theorem pinned_account :
    pinnedRate (Failed key c B) ≤ pinnedRate (Reports key c B) + pinnedRate (Lost key c (first)) := by
  unfold pinnedRate
  simp only [← expect_add_distrib]
  apply expect_le_expect
  intro t _
  have h := Delivery.account_events (acc := Failed key c B t fixed) (pairs := False)
    (ker := False) (dig := Reports key c B t fixed)
    (failure := Lost key c (first) t fixed) fun fail found =>
      Or.inr (Or.inr (((file_failure key c B t fixed fail).resolve_left
        (no_disagree key c (first) t)).resolve_right found))
  simpa only [show indicator False = 0 by simp [indicator],zero_add] using h

variable (bound : MixedBound B 853654)
include bound

theorem loss_bound : idealRate (Lost key c (first)) ≤ total c :=
  joint_bound key c _ (root_budget key B _ bound)

set_option maxRecDepth 4096

theorem short_loss : idealRate (Lost key short (first)) < 47/500 :=
  (loss_bound key short B bound).trans_lt short_total

theorem long_loss : idealRate (Lost key long (first)) < 1/2^100 :=
  (loss_bound key long B bound).trans_lt long_total

theorem long_ideal :
    idealRate (Failed key long B) < idealRate (Disagree key long (first)) +
      idealRate (Reports key long B) + 1/2^100 :=
  (ideal_account key long B).trans_lt (add_lt_add_right (long_loss key B bound) _)

theorem long_pinned (δ : ℝ)
    (transfer : pinnedRate (Lost key long (first)) ≤ idealRate (Lost key long (first)) + δ) :
    pinnedRate (Failed key long B) < pinnedRate (Reports key long B) + (1/2^100 + δ) :=
  (pinned_account key long B).trans_lt
    (add_lt_add_right (transfer.trans_lt (add_lt_add_left (long_loss key B bound) δ)) _)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
