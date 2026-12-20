import ProtogaLattice.Proofs.History.Checkpoint.Ideal.OnePass

/-! # Observing one pending packet before completing the permutation in private -/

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
open CheckpointReplayCache (initialCalls initial_value)
open CheckpointPairOracle (Calls)
open HistoryCheckpointBytes

variable (key : KeyInput) (stage : Stage key) (i : Fin 64)
local notation "seed" => List.ofFn key.seed
local notation "a" => key.app
local notation "A" => atFold key stage i
local notation "P" => initialCalls key stage

def candidateRow (r : CheckpointReachedPair.State key) : Option (Submission a seed) :=
  ((StageProjection.split r).2.map (fun f => (f,f.witness))).filter (fun z => z.1.folds == i.val)

noncomputable def inspectRow (r : CheckpointReachedPair.State key) : Calls Unit :=
  match candidateRow key i r with
  | none => .pure ()
  | some v => onePass a seed v

noncomputable def observation :=
  (P).bind fun r => (fun _ => r) <$> inspectRow key i r

theorem observation_bound (S : ℕ) (budget : MixedBound stage S) :
    (observation key stage i).QueryBound (S+1989) := by
  have bound : (P).QueryBound S := (mixed_bound a seed stage S budget).mapQuery _
  apply bound.bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro r _
  apply RoK.OracleComp.QueryBound.map
  unfold inspectRow
  split
  · exact .pure _ _
  · exact onePass_bound a seed _

variable (p : World)
local notation "obs" => observation key stage i

theorem observation_value : (obs).run p = (stateAt key stage p).2 := by
  rw [observation,RoK.OracleComp.run_bind,RoK.OracleComp.run_map,initial_value]

theorem observation_prefix : (P).trace p <+: (obs).trace p := by
  rw [observation,RoK.OracleComp.trace_bind]
  exact List.prefix_append ..

theorem candidate_value :
    evalWithAnswerFn (CheckpointPermutation.answers p) (simulateQ (lower a seed) A) =
      candidateRow key i ((P).run p) := by
  have file := CheckpointPhysicalPacket.submitted (stateAt key stage p)
    (CheckpointReachedPair.packet key stage) p (emits key stage p)
  change evalWithAnswerFn (CheckpointPermutation.answers p) (simulateQ (lower a seed) (submit key stage)) =
    (StageProjection.split (stateAt key stage p).2).2.map _ at file
  rw [atFold,projection,pending,simulateQ_map,evalWithAnswerFn_map,simulateQ_map,evalWithAnswerFn_map,
    file,initial_value]
  rfl

theorem observed_result (q : World) (agree : RoK.Agrees q ((obs).trace p)) :
    result A (environment a seed p) = result A (environment a seed q) := by
  have old : RoK.Agrees q ((P).trace p) := fun e h =>
    agree e ((observation_prefix key stage i p).subset h)
  have same : (P).run q = (P).run p := congrArg Prod.fst (record_agrees (P) p q old)
  rw [original_result,original_result]
  apply Option.ext
  intro v
  refine (verified_row a seed p A v).trans (Iff.trans ?_ (verified_row a seed q A v).symm)
  rw [candidate_value,candidate_value,same]
  apply and_congr_right
  intro selected
  rw [observation,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map,inspectRow,selected] at agree
  exact onePass_agrees a seed v p q fun e h => agree e (List.mem_append_right _ h)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
