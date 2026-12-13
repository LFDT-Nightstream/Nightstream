import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConstantRate

/-! # An honest one-step witness and a counterexample for every v1 seed -/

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
open Kind14Verifier Circuit

variable (salt : Fin 32 → UInt8) (z : Fin 4 → Fin Q)
local notation "K" => exampleKey salt
local notation "A" => exampleFile salt z
local notation "sub" => firstSubmission salt z
local notation "fixed" => CheckpointDeployedWorld.world
local notation "first" => root K A
set_option maxRecDepth 4096
attribute [local irreducible] drive Failed Lost Reports Disagree idealRate pinnedRate

theorem honest_history :
    ∃ out, Kind14Arguments.returnsHistory (sub) salt out := by
  let ws := [chainApp.witness z]
  let wire := CanonicalStageWire.history reference (List.ofFn salt)
  have ok := chainApp.block_complete z
  have next : (K).lane.F z (chainApp.witness z) = chainF z := ok.2
  refine ⟨wire.encode ws,ws,z,(wire.canonical _ _).mpr rfl,rfl,rfl,⟨ok.1,trivial⟩,?_⟩
  exact congrArg List.ofFn next

theorem example_constant : ConstantInput K A := fun _ => rfl

theorem example_positive : 0 < (input K A fixed).steps.toNat := by
  change 0 < (1:UInt32).toNat
  decide

theorem example_budget : MixedBound A 853654 :=
  monoBudget _ (example_bound salt z) (by decide +kernel)

theorem example_obstruction (c : Profile) :
    MixedBound A 0 ∧ Accepted K A fixed ∧ (∃ out, Kind14Arguments.returnsHistory (sub) salt out) ∧
    pinnedRate (Failed K c A) = 1 ∧ pinnedRate (Reports K c A) = 0 ∧ pinnedRate (Lost K c (first)) = 1 :=
  ⟨example_bound salt z,example_accept salt z fixed,honest_history salt z,
    (failed_rates K c A (example_constant salt z) (example_accept salt z fixed) (example_positive salt z)).2,
    (silent_rates K c A (example_constant salt z)).2,
    pinned_loss_one K c A (example_constant salt z) (example_accept salt z fixed) (example_positive salt z)⟩

theorem example_gap :
    1 - 1/2^100 < pinnedRate (Lost K long (first)) - idealRate (Lost K long (first)) := by
  rw [pinned_loss_one K long A (example_constant salt z) (example_accept salt z fixed) (example_positive salt z)]
  exact sub_lt_sub_left (long_loss K A (example_budget salt z)) 1

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
