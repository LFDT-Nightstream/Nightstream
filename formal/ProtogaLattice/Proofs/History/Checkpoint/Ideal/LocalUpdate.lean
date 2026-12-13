import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalReplay

/-! # Public calls of the private replay extractor -/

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
open CheckpointReachedPath (embed embed_run)
open CheckpointReplayCache (initialCalls embedded record_bound)

variable (key : KeyInput) (c : Profile) (stage : Stage key) (i : Fin 64) (w : Word c.width)
local notation "obs" => observation key stage i

noncomputable def nextStage : Stage key :=
  embed ((fun r : CheckpointReachedPair.State key × Hist Block =>
    update key i r.1 (respond c key stage i r.2 w)) <$> CheckpointReplayCache.record (obs))

theorem next_budget (S : ℕ) (bound : MixedBound stage S) :
    MixedBound (nextStage key c stage i w) (S + 1989) :=
  CheckpointPairFuel.embed_bound (record_bound (observation_bound key stage i S bound)).map

variable (p : World)

theorem next_prefix :
    (initialCalls key stage).trace p <+: (initialCalls key (nextStage key c stage i w)).trace p := by
  rw [nextStage,initialCalls,initialCalls,embedded,RoK.OracleComp.trace_map,(CheckpointReplayCache.recorded p _).2]
  exact observation_prefix key stage i p

theorem next_value :
    stateAt key (nextStage key c stage i w) p =
      ⟨key,update key i (stateAt key stage p).2 (emitted c key stage i p w)⟩ := by
  apply congrArg (Sigma.mk key)
  unfold nextStage
  rw [(mixed key.app (List.ofFn key.seed) p _).1,embed_run,RoK.OracleComp.run_map,
    (CheckpointReplayCache.recorded p _).1,observation_value]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
