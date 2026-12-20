import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainVerify

/-! # A pending file is advanced exactly at its reverse index -/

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
open HistoryChainSoundness

variable (key : KeyInput) (c : Limits) (stage : Stage key) (i : Fin 64) (p : World) (u : Word c.cap)
local notation "seed" => List.ofFn key.seed
local notation "R" => key.app.relation seed
local notation "s" => stateAt key stage p

theorem update_claim (r : CheckpointReachedPair.State key) (e : Option (ReturnProof key.app seed)) :
    (update key i r e).1 = r.1 := by
  unfold update
  split
  · rcases e with _ | (_ | _) <;> rfl
  · rfl

theorem skip_good (r : CheckpointReachedPair.State key) (prior : Invariant (i.val+1) ⟨key,r⟩)
    (skip : active key i r ≠ true) : Invariant i.val ⟨key,r⟩ := by
  obtain ⟨claim,state⟩ := r
  refine ⟨prior.1,?_⟩
  have good := prior.2
  change state.Good key.lane.scheme R (i.val+1) claim at good
  change state.Good key.lane.scheme R i.val claim
  cases state with
  | done => exact good
  | fold j z0 zi ws f =>
    have ne : f.folds ≠ i.val := fun eq => skip (show (f.folds == i.val) = true from beq_iff_eq.mpr eq)
    unfold Pending.Good at good ⊢
    have count := good.2.2.2.1
    have le := good.2.1
    exact ⟨good.1,by omega,good.2.2⟩

theorem active_file (r : CheckpointReachedPair.State key) (prior : Invariant (i.val+1) ⟨key,r⟩)
    (yes : active key i r = true) :
    ∃ f, (StageProjection.split r).2 = some f ∧ f.folds = i.val ∧ f.Accepted key.lane.scheme R := by
  obtain ⟨claim,state⟩ := r
  cases state with
  | done => exact Bool.false_ne_true yes |>.elim
  | fold j z0 zi ws f =>
    exact ⟨f,rfl,eq_of_beq (show (f.folds == i.val) = true from yes),prior.2.2.2.2.2.1⟩

theorem opens_file (r : CheckpointReachedPair.State key) (f : File key.app seed)
    (hit : (StageProjection.split r).2 = some f) (o : Opening (2^19)) (valid : f.Extracted R o) :
    HistoryChainSoundness.Opens ⟨key,r⟩ o := by
  obtain ⟨claim,state⟩ := r
  intro j x y w g h
  change state = .fold j x y w g at h
  rw [h] at hit
  change some g = some f at hit
  rw [Option.some.inj hit]
  exact valid

theorem update_good (r : CheckpointReachedPair.State key) (e : Option (ReturnProof key.app seed))
    (prior : Invariant (i.val+1) ⟨key,r⟩)
    (opens : ∀ f, (StageProjection.split r).2 = some f → f.folds = i.val →
      f.Accepted key.lane.scheme R → ∃ o, e = some (.inl o) ∧ f.Extracted R o) :
    Invariant i.val ⟨key,update key i r e⟩ := by
  unfold update
  by_cases same : active key i r = true
  · obtain ⟨f,hit,eq,ok⟩ := active_file key i r prior same
    obtain ⟨o,rfl,valid⟩ := opens f hit eq ok
    rw [ite_eq_left same]
    exact HistoryChainSoundness.next prior (opens_file key r f hit o valid)
  · rw [ite_eq_right same]
    exact skip_good key i r prior same

theorem step_good (prior : Invariant (i.val+1) (s))
    (checked : ¬Mismatch key stage i p) (within : ¬Overrun key c stage i p u)
    (same : ¬Collision key c stage i p u)
    (found : ¬Dropped key c.slack c.inner c.outer c.guarded c.draws c.cap (atFold key stage i) p u) :
    Invariant i.val (stateAt key (step key c stage i u) p) := by
  rw [step_value]
  apply update_good key i _ _ prior
  intro f hit eq ok
  have yes := Classical.byContradiction fun h => checked ⟨f,hit,eq,ok,h⟩
  exact call_opens key c stage i p u f yes within same found

theorem step_claim :
    (stateAt key (step key c stage i u) p).2.1 = (s).2.1 := by
  have h := eq_of_heq (Sigma.mk.inj (step_value key c stage i u p)).2
  exact (congrArg Prod.fst h).trans (update_claim key i _ _)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
