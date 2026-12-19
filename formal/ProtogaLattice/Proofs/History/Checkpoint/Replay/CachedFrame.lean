import ProtogaLattice.Proofs.History.Checkpoint.Replay.CachedLoss
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Targets.Collision

/-! # Saving the checked opening and physical replies in one cached history run -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayCache
open Protocols.IVC AdaptiveFoldGame CheckpointHistoryReplay CheckpointPermutation
  CheckpointReachedPair CheckpointBlockWork CheckpointCheckedStage CheckpointReachedPath
  HistoryChainSoundness LaneCost HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen
open CheckpointSavedOpening (Frame remembers update updated)
open CheckpointPairOracle (Calls)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world
variable (k : KeyInput) (c : Limits) (L : ℕ)

theorem embedded {α : Type} (a : Calls α) :
    CheckpointPairOracle.lower (CheckpointBlockExposure.forward
      (simulateQ (lower k.app (List.ofFn k.seed)) (embed a))) = a := by
  induction a with
  | pure => rfl
  | query x f ih =>
    exact congrArg (RoK.OracleComp.query x) (funext ih)

theorem appended (stage : Stage k) (b : Retry.Tape c.Tape 7) (p : World) :
    (initialCalls k (advance k stage c L 7 b)).trace p =
      (initialCalls k stage).trace p ++
        (select k stage c L 7 b (stateAt k stage p).2 ((initialCalls k stage).trace p)).trace p := by
  unfold advance
  rw [initialCalls,embedded,RoK.OracleComp.trace_bind,(recorded p _).1,(recorded p _).2,
    initial_value,RoK.OracleComp.trace_map]

noncomputable def collect : (d : ℕ) → Stage k → BatchTape c d → Frame k → List (Block × Block) →
    Calls (Frame k)
  | 0,_,_,r,_ => .pure r
  | d+1,stage,(b,rest),r,h =>
    (record (select k stage c L 7 b r.1 h)).bind fun answer =>
      collect d (advance k stage c L 7 b) rest (update k r answer.1) (h ++ answer.2)

theorem collect_bound (d : ℕ) (stage : Stage k) (t : BatchTape c d) (r : Frame k) (h) :
    (collect k c L d stage t r h).QueryBound (d * (7*L)) := by
  induction d generalizing stage r h with
  | zero => exact .pure _ _
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    rw [collect,Nat.succ_mul,add_comm]
    apply (record_bound (select_bound ..)).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    exact fun _ _ => ih ..

attribute [local irreducible] advance
theorem collect_value (d : ℕ) (stage : Stage k) (t : BatchTape c d) (r : Frame k)
    (state : r.1 = (stateAt k stage pinned).2) (inv : Invariant 64 (stateAt k stage pinned))
    (saved : remembers k r) :
    let v := (collect k c L d stage t r ((initialCalls k stage).trace pinned)).run pinned
    v.1 = (stateAt k (drive k c L d stage t) pinned).2 ∧ remembers k v := by
  induction d generalizing stage r with
  | zero => exact ⟨state,saved⟩
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    let limit := allowance k stage L pinned
    let out := output k stage c limit 7 b
    let child := advance k stage c L 7 b
    have same := advance_value k stage c L pinned 7 b
    have frame : (update k r out).1 = (stateAt k child pinned).2 := by
      have step := (eq_of_heq (Sigma.mk.inj same).2).trans
        (eq_of_heq (Sigma.mk.inj (CheckpointCheckedStage.value k stage c limit 7 b)).2)
      change applyOpening k r.1 out = _
      rw [state]
      exact step.symm
    have safe : Invariant 64 (stateAt k child pinned) := by
      unfold child
      rw [same]
      exact safe_step k stage c limit 64 7 b inv
    have keep : remembers k (update k r out) := by
      apply updated k r out saved
      · rw [state]; exact inv.2
      · intro o hit
        rw [state]
        exact opens k stage c limit 7 b o hit
    simp only [collect,drive,RoK.OracleComp.run_bind,(recorded pinned _).1,state]
    rw [←appended]
    erw [select_value k stage c L pinned 7 b (stateAt k stage pinned).2]
    exact ih child rest _ frame safe keep

variable (A : CheckpointClearHistory.Producer k)
local notation "first" => CheckpointClearHistory.start k A
local notation "claim" => CheckpointClearHistory.original k A pinned
local notation "seed" => List.ofFn k.seed

noncomputable def capture (t : BatchTape c 64) : Calls (Frame k) :=
  (record (initialCalls k first)).bind fun r => collect k c L 64 first t (r.1,none) r.2

theorem capture_bound (S : ℕ) (h : MixedBound A S) (t : BatchTape c 64) :
    (capture k c L A t).QueryBound (S + 448 * L) := by
  have bound : (initialCalls k first).QueryBound S :=
    (mixed_bound k.app seed _ S (CheckpointClearHistory.start_budget k A S h)).mapQuery _
  rw [show 448 * L = 64 * (7*L) by ring]
  apply (record_bound bound).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  exact fun _ _ => collect_bound ..

attribute [local irreducible] drive
theorem capture_value (accepted : clearAccepts k.app seed claim) (t : BatchTape c 64) :
    let v := (capture k c L A t).run pinned
    v.1 = (stateAt k (drive k c L 64 first t) pinned).2 ∧ remembers k v := by
  have init := CheckpointClearHistory.start_value k A pinned
  have inv : Invariant 64 (stateAt k first pinned) := by
    rw [init]
    exact initial _ (ClearVerifierDepth.accepted_steps _ _ _ accepted) accepted
  simp only [capture,RoK.OracleComp.run_bind,(recorded pinned _).1,initial_value]
  apply collect_value k c L 64 first t _ rfl inv
  have row := eq_of_heq (Sigma.mk.inj init).2
  change remembers k (evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed) first),none)
  rw [row]
  unfold remembers Pending.start
  cases h : (claim).proof with
  | none => trivial
  | some p =>
    dsimp only
    cases k.lane.scheme.verify k.lane.scheme.key ((claim).steps-1) p.running p.fresh p.proof <;> trivial

end ProtogaLattice.Exec.IVC.CheckpointReplayCache
