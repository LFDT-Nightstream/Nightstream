import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConstantLoss

/-! # A lower bound on the transfer loss for precomputed submissions -/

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
attribute [local irreducible] drive Failed Lost Reports Disagree
variable (same : ConstantInput key B)
include same

theorem silent_rates : idealRate (Reports key c B) = 0 ∧ pinnedRate (Reports key c B) = 0 := by
  simp only [idealRate,pinnedRate,indicator,ite_eq_right (constant_silent key c B _ _ same),
    Fintype.expect_const,and_self]

variable (ok : Accepted key B fixed) (pos : 0 < (input key B fixed).steps.toNat)
include ok pos

theorem failed_rates : idealRate (Failed key c B) = 1 ∧ pinnedRate (Failed key c B) = 1 := by
  simp only [idealRate,pinnedRate,indicator,ite_eq_left (constant_failure key c B _ _ same ok pos),
    Fintype.expect_const,and_self]

theorem pinned_loss_one : pinnedRate (Lost key c (first)) = 1 := by
  simp only [pinnedRate,indicator,ite_eq_left (constant_loss key c B _ same ok pos),Fintype.expect_const]

theorem loss_floor :
    1 ≤ idealRate (Disagree key c (first)) + idealRate (Lost key c (first)) := by
  have h := ideal_account key c B
  rw [(failed_rates key c B same ok pos).1,(silent_rates key c B same).1,add_zero] at h
  exact h

variable (bound : MixedBound B 853654)
include bound
set_option maxRecDepth 4096
attribute [local irreducible] idealRate pinnedRate

theorem disagreement_floor :
    1 - 1/2^100 < idealRate (Disagree key long (first)) := by
  have h := loss_floor key long B same ok pos
  have small := long_loss key B bound
  exact sub_lt_iff_lt_add.mpr (h.trans_lt (add_lt_add_right small _))

theorem transfer_floor (δ : ℝ)
    (transfer : pinnedRate (Lost key long (first)) ≤ idealRate (Lost key long (first)) + δ) :
    1 - 1/2^100 < δ := by
  rw [pinned_loss_one key long B same ok pos] at transfer
  exact sub_lt_iff_lt_add'.mpr (transfer.trans_lt (add_lt_add_left (long_loss key B bound) δ))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
