import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConstantRate

/-! # Charging missed evidence only on false accepted submissions -/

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
open CheckpointClearFileProducer (Arguments)

variable (key : KeyInput) (c : Profile) (B : Submit)
local notation "fixed" => CheckpointDeployedWorld.world
local notation "first" => root key B

def FalseSubmission (x : Arguments) : Prop :=
  Kind14Verifier.verifyV1 key x.steps x.start x.finish x.file = some () ∧
    ¬ Kind14Work.hasRun (CheckpointClearFileProducer.submission key.app x) key.seed

def FalseLoss (t : Tapes c.width) (p : World) :=
  FalseSubmission key (input key B p) ∧ Lost key c (first) t p

theorem false_positive_length (x : Arguments) (bad : FalseSubmission key x) : 0 < x.steps.toNat := by
  obtain ⟨z,zn,pr,hz,hn,_,ok⟩ := (Kind14Verifier.acceptsV1 ..).mp bad.1
  cases pr with
  | some v => exact ok.1
  | none =>
    change x.steps.toNat = 0 ∧ zn = z at ok
    exact (bad.2 ⟨[],z,hz,ok.1.symm,trivial,(congrArg List.ofFn ok.2.symm).trans hn⟩).elim

theorem false_failure (p : World) (bad : FalseSubmission key (input key B p)) (t : Tapes c.width) :
    Failed key c B t p := by
  refine ⟨bad.1,?_⟩
  rintro ⟨ws,z,_,start,len,valid,finish⟩
  exact bad.2 ⟨ws,z,start,len,valid,finish⟩

theorem false_ideal : idealRate (FalseLoss key c B) ≤ idealRate (Lost key c (first)) := by
  apply expect_le_expect
  intro t _
  apply expect_le_expect
  intro p _
  by_cases h : Lost key c (first) t p
  · rw [indicator,indicator,ite_eq_left h]
    split <;> norm_num
  · rw [indicator,indicator,ite_eq_right h,ite_eq_right (fun hit => h hit.2)]

theorem false_pinned :
    indicator (FalseSubmission key (input key B fixed)) ≤
      pinnedRate (Reports key c B) + pinnedRate (FalseLoss key c B) := by
  by_cases bad : FalseSubmission key (input key B fixed)
  · have h := pinned_account key c B
    simpa only [pinnedRate,FalseLoss,bad,true_and,indicator,ite_true,
      ite_eq_left (false_failure key c B fixed bad _),Fintype.expect_const] using h
  · rw [indicator,ite_eq_right bad]
    have pos (P : Prop) : 0 ≤ indicator P := by unfold indicator; split <;> norm_num
    exact add_nonneg (expect_nonneg fun _ _ => pos _) (expect_nonneg fun _ _ => pos _)

set_option maxRecDepth 4096
attribute [local irreducible] idealRate pinnedRate FalseLoss Reports

theorem false_bound (bound : MixedBound B 853654) (δ : ℝ)
    (transfer : pinnedRate (FalseLoss key long B) ≤ idealRate (FalseLoss key long B) + δ) :
    indicator (FalseSubmission key (input key B fixed)) < pinnedRate (Reports key long B) + (1/2^100 + δ) :=
  (false_pinned key long B).trans_lt (add_lt_add_right
    (transfer.trans_lt (add_lt_add_left ((false_ideal key long B).trans_lt (long_loss key B bound)) δ)) _)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
