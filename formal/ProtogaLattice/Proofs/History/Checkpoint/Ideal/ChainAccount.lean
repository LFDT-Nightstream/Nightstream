import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainBytes
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BatchEvidence

/-! # Failure of witness recovery on submitted bytes in the ideal and pinned experiments -/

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

variable (key : KeyInput) (c : Limits) (B : Submit)
local notation "first" => root key B
local notation "fixed" => CheckpointDeployedWorld.world

noncomputable def idealRate {cap : ℕ} (event : Tapes cap → World → Prop) :=
  𝔼 t, 𝔼 p, indicator (event t p)

noncomputable def pinnedRate {cap : ℕ} (event : Tapes cap → World → Prop) :=
  𝔼 t, indicator (event t fixed)

attribute [local irreducible] walk

theorem complete_budget (S : ℕ) (bound : MixedBound B S) (t : Tapes c.cap) :
    MixedBound (walk key c (first) t 64) (S + 64*c.queries) :=
  walk_budget key c (first) t S (root_budget key B S bound) 64

theorem ideal_account :
    idealRate (Failed key c B) ≤ idealRate (Disagree key c (first)) +
      idealRate (Timeout key c (first)) + idealRate (Reports key c B) +
      idealRate (Lost key c (first)) := by
  unfold idealRate
  simp only [← expect_add_distrib]
  apply expect_le_expect
  intro t _
  apply expect_le_expect
  intro p _
  apply Delivery.account_events
  intro fail found
  exact (file_failure key c B t p fail).imp_right fun tail => tail.imp_right fun last => last.resolve_right found

theorem pinned_account :
    pinnedRate (Failed key c B) ≤ pinnedRate (Timeout key c (first)) +
      pinnedRate (Reports key c B) + pinnedRate (Lost key c (first)) := by
  unfold pinnedRate
  simp only [← expect_add_distrib]
  apply expect_le_expect
  intro t _
  have h := Delivery.account_events (acc := Failed key c B t fixed) (pairs := False)
    (ker := Timeout key c (first) t fixed) (dig := Reports key c B t fixed)
    (failure := Lost key c (first) t fixed) fun fail found =>
      Or.inr (((file_failure key c B t fixed fail).resolve_left (no_disagree key c (first) t)).imp_right
        fun last => last.resolve_right found)
  simpa only [show indicator False = 0 by simp [indicator],zero_add] using h

theorem loss_bound (S : ℕ) (bound : MixedBound B S) (fits : S + 63*c.queries ≤ c.allowance)
    (room : c.guarded < Q^5) :
    idealRate (Lost key c (first)) ≤ sharedLoss c.slack c.inner c.outer c.guarded c.draws c.cap :=
  walk_bound key c _ S (root_budget key B S bound) fits room

theorem ideal_recovery {loss : ℝ} (small : idealRate (Lost key c (first)) < loss) :
    idealRate (Failed key c B) < idealRate (Disagree key c (first)) +
      idealRate (Timeout key c (first)) + idealRate (Reports key c B) + loss :=
  (ideal_account key c B).trans_lt (add_lt_add_right small _)

theorem pinned_recovery {loss δ : ℝ} (small : idealRate (Lost key c (first)) < loss)
    (transfer : pinnedRate (Lost key c (first)) ≤ idealRate (Lost key c (first)) + δ) :
    pinnedRate (Failed key c B) < pinnedRate (Timeout key c (first)) +
      pinnedRate (Reports key c B) + (loss + δ) :=
  (pinned_account key c B).trans_lt (add_lt_add_right (transfer.trans_lt (add_lt_add_left small δ)) _)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
