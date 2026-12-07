import ProtogaLattice.Proofs.History.Checkpoint.Deployed.DeployedMass

/-! # Repeating capped replay until the original pending file yields a checked opening or Module-SIS witness -/

namespace ProtogaLattice.Exec.IVC.CheckpointValidatedRetry
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes CheckpointBlockLeaf
  CheckpointBlockChosen CheckpointHistoryReplay CheckpointReachedPair LaneCost Protocols.IVC
  AdaptiveChildStage CheckpointPermutation Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1

variable (setup : KeyInput) (c : Limits) (stage : Stage setup)
local notation "p" => CheckpointDeployedWorld.world
abbrev Candidate := Opening (2^19)
variable (f : File setup.app (List.ofFn setup.seed)) (L : ℕ)

def valid : Candidate → Bool
  | .inl (W,w) => CheckpointPredecessor.checkOpening setup.app (List.ofFn setup.seed) f W w
  | .inr v => CheckpointKernelCheck.kernel setup.app (List.ofFn setup.seed) v

theorem valid_iff (o : Candidate) : valid setup f o = true ↔ f.Extracted (setup.app.relation (List.ofFn setup.seed)) o := by
  cases o with
  | inl v => exact CheckpointPredecessor.checkOpening_iff setup.app (List.ofFn setup.seed) f v.1 v.2
  | inr v => exact CheckpointKernelCheck.kernel_iff setup.app (List.ofFn setup.seed) v

def checked (o : Candidate) : Option Candidate := if valid setup f o then some o else none

noncomputable def proposal (bits : c.Tape) : RoK.OracleComp Block Block (Option Candidate) :=
  (fun row => checked setup f ((row.map Prod.snd).getD (.inl (fun _ => 0,fun _ => 0)))) <$>
    CheckpointPairFuel.cutoff L (CheckpointPairOpening.program setup.app (List.ofFn setup.seed) (submit setup stage) c.slack c.inner bits)

noncomputable def run : (k : ℕ) → Retry.Tape c.Tape k → RoK.OracleComp Block Block (Option Candidate)
  | 0,_ => .pure none
  | k+1,(b,bs) => (proposal setup c stage f L b).bind (fun o =>
      match o with
      | some v => .pure (some v)
      | none => run k bs)

theorem returned (k : ℕ) (bits : Retry.Tape c.Tape k) (o : Candidate)
    (hit : (run setup c stage f L k bits).run p = some o) : f.Extracted (setup.app.relation (List.ofFn setup.seed)) o := by
  induction k with
  | zero => cases hit
  | succ k ih =>
    obtain ⟨b,bs⟩ := bits
    rw [run,RoK.OracleComp.run_bind] at hit
    cases h : (proposal setup c stage f L b).run p with
    | none => exact ih bs (by simpa only [h] using hit)
    | some v =>
      simp only [h] at hit
      cases Option.some.inj hit
      rw [proposal,RoK.OracleComp.run_map] at h
      unfold checked at h
      split at h
      · cases Option.some.inj h
        exact (valid_iff ..).mp (by assumption)
      · cases h

theorem budget (k : ℕ) (bits : Retry.Tape c.Tape k) :
    (run setup c stage f L k bits).QueryBound (k*L) := by
  induction k with
  | zero => exact .pure _ _
  | succ k ih =>
    obtain ⟨b,bs⟩ := bits
    rw [run,Nat.succ_mul,Nat.add_comm]
    apply (CheckpointPairFuel.cutoff_bound L _).map.bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro o _
    cases o with
    | none => exact ih bs
    | some v => exact .pure _ _

theorem rejected (b : c.Tape)
    (pending : (StageProjection.split (stateAt setup stage p).2).2 = some f)
    (ok : checkedUnder setup.app (List.ofFn setup.seed) (LaneReplyFork.withOracle setup.lane.xof (leafOracle setup.app (List.ofFn setup.seed) p)) f f.witness) :
    ((proposal setup c stage f L b).run p).isNone = true ↔ CheckpointCappedStage.Miss setup c stage L b p := by
  rw [proposal,RoK.OracleComp.run_map]
  change (checked setup f (CheckpointCappedStage.answer setup c stage L b p)).isNone = true ↔ _
  have same : CheckpointCappedStage.Miss setup c stage L b p ↔
      ¬f.Extracted (setup.app.relation (List.ofFn setup.seed)) (CheckpointCappedStage.answer setup c stage L b p) := by
    constructor
    · rintro ⟨g,hg,_,invalid⟩
      cases Option.some.inj (pending.symm.trans hg)
      exact invalid
    · exact fun invalid => ⟨f,pending,ok,invalid⟩
  rw [same,←valid_iff]
  unfold checked
  split <;> simp_all

theorem miss_law (k : ℕ)
    (pending : (StageProjection.split (stateAt setup stage p).2).2 = some f)
    (ok : checkedUnder setup.app (List.ofFn setup.seed) (LaneReplyFork.withOracle setup.lane.xof (leafOracle setup.app (List.ofFn setup.seed) p)) f f.witness) :
    (𝔼 bits : Retry.Tape c.Tape k, if ((run setup c stage f L k bits).run p).isNone then (1:ℝ) else 0) =
      (CheckpointDeployedMass.stageMass setup c stage L)^k := by
  have single := fun b => rejected setup c stage f L b pending ok
  induction k with
  | zero => simp [run]
  | succ k ih =>
    rw [Retry.mean_step]
    have row (b : c.Tape) : (𝔼 bs : Retry.Tape c.Tape k,
        if ((run setup c stage f L (k+1) (b,bs)).run p).isNone then (1:ℝ) else 0) =
        (if CheckpointCappedStage.Miss setup c stage L b p then 1 else 0) * (CheckpointDeployedMass.stageMass setup c stage L)^k := by
      cases h : (proposal setup c stage f L b).run p with
      | none =>
        have miss := (single b).mp (by simp [h])
        simp only [run,RoK.OracleComp.run_bind,h,ite_eq_left miss,one_mul,ih]
      | some v =>
        have good := (single b).not.mp (by simp [h])
        simp only [run,RoK.OracleComp.run_bind,h,RoK.OracleComp.run_pure',Option.isNone_some,Bool.false_eq_true,ite_false,Fintype.expect_const,ite_eq_right good,zero_mul]
    simp only [row,←expect_mul,CheckpointDeployedMass.stage_exact,pow_succ']

theorem mean_queries (k : ℕ)
    (pending : (StageProjection.split (stateAt setup stage p).2).2 = some f)
    (ok : checkedUnder setup.app (List.ofFn setup.seed) (LaneReplyFork.withOracle setup.lane.xof (leafOracle setup.app (List.ofFn setup.seed) p)) f f.witness) :
    (𝔼 bs : Retry.Tape c.Tape k, (((run setup c stage f L k bs).trace p).length : ℝ)) =
      (𝔼 b : c.Tape, (((proposal setup c stage f L b).trace p).length : ℝ)) *
        Retry.calls (CheckpointDeployedMass.stageMass setup c stage L) k := by
  let trialCost := fun b : c.Tape => (((proposal setup c stage f L b).trace p).length : ℝ)
  let m := CheckpointDeployedMass.stageMass setup c stage L
  induction k with
  | zero => simp [run,Retry.calls]
  | succ k ih =>
    rw [Retry.mean_step]
    have row (b : c.Tape) : (𝔼 bs : Retry.Tape c.Tape k,
        (((run setup c stage f L (k+1) (b,bs)).trace p).length : ℝ)) =
        trialCost b + (if CheckpointCappedStage.Miss setup c stage L b p then (1:ℝ) else 0) *
          ((𝔼 t, trialCost t) * Retry.calls m k) := by
      cases hit : (proposal setup c stage f L b).run p with
      | none =>
        have miss := (rejected setup c stage f L b pending ok).mp (by simp [hit])
        simp only [run,RoK.OracleComp.trace_bind,hit,List.length_append,Nat.cast_add,expect_add_distrib,Fintype.expect_const,ih,ite_eq_left miss,one_mul,trialCost,m]
      | some v =>
        have good := (rejected setup c stage f L b pending ok).not.mp (by simp [hit])
        simp only [run,RoK.OracleComp.trace_bind,hit,RoK.OracleComp.trace,List.append_nil,Fintype.expect_const,ite_eq_right good,zero_mul,add_zero,trialCost]
    simp only [row,expect_add_distrib,←expect_mul,CheckpointDeployedMass.stage_exact,Retry.calls,m,trialCost]
    ring

open CheckpointBlockWork CheckpointReachedPath CheckpointVerifierBudget OracleComp OracleSpec

noncomputable def selected (k : ℕ) (bs : Retry.Tape c.Tape k) : OracleComp Mixed (Option Candidate) :=
  stage >>= fun record =>
    match (StageProjection.split record).2 with
    | none => pure none
    | some file => embed (run setup c stage file L k bs)

theorem selected_value (k : ℕ) (bs : Retry.Tape c.Tape k)
    (pending : (StageProjection.split (stateAt setup stage p).2).2 = some f) :
    evalWithAnswerFn (answers p) (simulateQ (lower setup.app (List.ofFn setup.seed)) (selected setup c stage L k bs)) =
      (run setup c stage f L k bs).run p := by
  unfold stateAt at pending
  rw [(mixed setup.app (List.ofFn setup.seed) p stage).1] at pending
  rw [(mixed setup.app (List.ofFn setup.seed) p _).1,selected,evalWithAnswerFn_bind]
  change (StageProjection.split _).2 = some f at pending
  rw [pending]
  exact embed_run ..

theorem selected_budget (S k : ℕ) (bs : Retry.Tape c.Tape k) (initial : MixedBound stage S) :
    MixedBound (selected setup c stage L k bs) (S+k*L) := by
  apply appendBudget initial
  intro record
  split
  · exact isQueryBound_pure ..
  · exact CheckpointPairFuel.embed_bound (budget ..)

variable (k : ℕ)
  (pending : (StageProjection.split (stateAt setup stage p).2).2 = some f)
  (accepted : f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)))

include pending accepted in
theorem selected_miss :
    (𝔼 bs : Retry.Tape c.Tape k, if (evalWithAnswerFn (answers p)
      (simulateQ (lower setup.app (List.ofFn setup.seed))
        (selected setup c stage L k bs))).isNone then (1:ℝ) else 0) =
      (CheckpointDeployedMass.stageMass setup c stage L)^k := by
  simp only [selected_value setup c stage f L k _ pending]
  exact miss_law setup c stage f L k pending (CheckpointDeployedWorld.checked _ _ f accepted)

include pending accepted in
theorem selected_work :
    (𝔼 bs : Retry.Tape c.Tape k, (((run setup c stage f L k bs).trace p).length : ℝ)) =
      (𝔼 b : c.Tape, (((proposal setup c stage f L b).trace p).length : ℝ)) *
        Retry.calls (CheckpointDeployedMass.stageMass setup c stage L) k :=
  mean_queries setup c stage f L k pending (CheckpointDeployedWorld.checked _ _ f accepted)

end ProtogaLattice.Exec.IVC.CheckpointValidatedRetry
