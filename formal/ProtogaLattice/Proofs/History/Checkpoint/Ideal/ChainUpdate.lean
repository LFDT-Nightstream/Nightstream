import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainRisk
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainObserve
import ProtogaLattice.Proofs.History.Checkpoint.Replay.CachedFrame

/-! # Updating the real pending state from an indexed packet and a capped replay -/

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

structure Limits where
  slack : ℕ
  inner : ℕ
  outer : ℕ
  allowance : ℕ
  draws : ℕ
  cap : ℕ
  queries : ℕ

def Limits.guarded (c : Limits) := c.allowance + 69615

variable (key : KeyInput) (c : Limits)
local notation "a" => key.app
local notation "seed" => List.ofFn key.seed
open CheckpointReachedPath (embed embed_run)

def active (i : Fin 64) (r : CheckpointReachedPair.State key) :=
  (StageProjection.split r).2.any (fun f => f.folds == i.val)

noncomputable def update (i : Fin 64) (r : CheckpointReachedPair.State key)
    (e : Option (ReturnProof a seed)) : CheckpointReachedPair.State key :=
  if active key i r then
    match e with
    | some (.inl o) => (advance (⟨key,r⟩,o)).2
    | _ => r
  else r

variable (stage : Stage key) (i : Fin 64) (u : Word c.cap)
local notation "A" => atFold key stage i

open CheckpointReplayCache (initialCalls initial_value embedded record_bound)
open CheckpointPairFuel (cutoff cutoff_bound cutoff_value)
local notation "base" => initialCalls key stage

noncomputable def extra (h : List (Block × Block)) :=
  freshPlan a seed A c.slack c.inner c.outer c.guarded c.draws u h

noncomputable def call (h : List (Block × Block)) :=
  cutoff c.queries (extra key c stage i u h)

noncomputable def step : Stage key :=
  embed ((CheckpointReplayCache.record (base)).bind fun r =>
    update key i r.1 <$> call key c stage i u r.2)

theorem step_budget (S : ℕ) (budget : MixedBound stage S) :
    MixedBound (step key c stage i u) (S + c.queries) := by
  apply CheckpointPairFuel.embed_bound
  have bound : (base).QueryBound S := (mixed_bound a seed stage S budget).mapQuery _
  apply (record_bound bound).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  exact fun _ _ => (cutoff_bound ..).map

variable (p : World)
noncomputable def saved := (base).trace p
local notation "h" => saved key stage p

theorem step_prefix :
    (base).trace p <+: (initialCalls key (step key c stage i u)).trace p := by
  unfold step
  rw [initialCalls,initialCalls,embedded,RoK.OracleComp.trace_bind,(CheckpointReplayCache.recorded p _).2]
  exact List.prefix_append ..

theorem step_value :
    stateAt key (step key c stage i u) p =
      ⟨key,update key i (stateAt key stage p).2 ((call key c stage i u h).run p)⟩ := by
  apply congrArg (Sigma.mk key)
  unfold step
  rw [(mixed a seed p _).1,embed_run,RoK.OracleComp.run_bind,(CheckpointReplayCache.recorded p _).1,initial_value,
    RoK.OracleComp.run_map]
  rfl

theorem call_value (fits : ((extra key c stage i u h).trace p).length ≤ c.queries) :
    (call key c stage i u h).run p =
      (singleTape a seed A c.slack c.inner c.outer c.guarded c.draws p c.cap u).join := by
  rw [call,cutoff_value p _ _ fits]
  exact fresh_value a seed A _ _ _ _ _ u _ p fun _ seen => (RoK.OracleComp.eq_of_mem_trace seen).symm

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
