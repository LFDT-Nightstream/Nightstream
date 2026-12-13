import ProtogaLattice.Proofs.History.Checkpoint.Ideal.FalseLoss

/-! # Uniform transfer on false submissions would require perfect soundness at each fixed key -/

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
set_option maxRecDepth 4096

variable (key : KeyInput) (δ : ℝ)
local notation "fixed" => CheckpointDeployedWorld.world

def UniformFalseTransfer :=
  ∀ B : Submit, MixedBound B 853654 →
    pinnedRate (FalseLoss key long B) ≤ idealRate (FalseLoss key long B) + δ

attribute [local irreducible] drive Reports pinnedRate idealRate FalseLoss

theorem perfect_iff (positive : 0 ≤ δ) (small : δ ≤ 1 - 1/2^100) :
    UniformFalseTransfer key δ ↔ ∀ x : Arguments, ¬FalseSubmission key x := by
  constructor
  · intro transfer x bad
    let B : Submit := pure x
    have budget : MixedBound B 853654 :=
      monoBudget B (show MixedBound B 0 from OracleComp.isQueryBound_pure ..) (by decide +kernel)
    have same : ConstantInput key B := fun _ => rfl
    have hit : FalseSubmission key (input key B fixed) := bad
    have h := false_bound key B budget δ (transfer B budget)
    rw [indicator,ite_eq_left hit,(silent_rates key long B same).2,zero_add] at h
    exact (not_lt_of_ge (le_sub_iff_add_le'.mp small)) h
  · intro sound B _
    have no (t : Tapes long.width) (p : World) : ¬ FalseLoss key long B t p :=
      by unfold FalseLoss; exact fun h => sound _ h.1
    simp only [pinnedRate,idealRate,indicator,ite_eq_right (no _ _),Fintype.expect_const,zero_add]
    exact positive

theorem raw_sound (salt : Kind14History.Seed) (positive : 0 ≤ δ) (small : δ ≤ 1 - 1/2^100)
    (transfer : ∀ a : Application, UniformFalseTransfer ⟨salt,a⟩ δ) (bytes : List Bool) :
    ¬ Kind14Work.falseFile (List.ofFn salt) bytes := by
  rintro ⟨z,s,seed,_,ok,absent⟩
  cases List.ofFn_injective seed
  exact (perfect_iff ⟨salt,s.app⟩ δ positive small).mp (transfer s.app)
    ⟨s.steps,s.start,s.finish,s.file⟩ ⟨ok,absent⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
