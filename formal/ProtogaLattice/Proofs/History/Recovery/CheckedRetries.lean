import ProtogaLattice.Proofs.History.Recovery.RetryProgram

/-! # Independent retries at a fixed reached fold with an executable stopping test -/

namespace ProtogaLattice.Exec.IVC.Kind14CheckedRetries
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile LaneCost Kind14RetryProgram
  Kind14ReplayRecovery CheckpointReachedPair CheckpointHistoryReplay Finset Fintype
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (key : KeyInput) (stage : Stage key) (c : Limits) (L : ℕ) (f : FoldClaim key.lane.types)
local notation "seed" => List.ofFn key.seed
local notation "world" => CheckpointDeployedWorld.world
local notation "answer" => CheckpointCappedStage.answer key c stage L

def keep (o : Opening (2^19)) : Option (Opening (2^19)) :=
  if check key f o then some o else none

noncomputable def probe (b : c.Tape) : Program (Option (Opening (2^19))) :=
  (fun found => keep key f ((found.map Prod.snd).getD (.inl (fun _ => 0,fun _ => 0)))) <$>
    CheckpointPairFuel.cutoff L (CheckpointPairOpening.program key.app seed (submit key stage) c.slack c.inner b)

theorem probe_value (b : c.Tape) : (probe key stage c L f b).run world = keep key f (answer b world) :=
  RoK.OracleComp.run_map ..

local notation "scan" => CheckpointPairOracle.first (probe key stage c L f)
local notation "passes" => fun b : c.Tape => check key f (answer b world)

noncomputable def rate := Retry.rejects passes

theorem scan_value (n : ℕ) (t : Retry.Tape c.Tape n) :
    (scan n t).run world = ((Retry.search passes n t).1.map (fun b => answer b world)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨b,t⟩ := t
    rw [CheckpointPairOracle.first,RoK.OracleComp.run_bind,probe_value]
    cases h : check key f (answer b world) <;> simp [keep,h,Retry.search,ih]

theorem scan_checked (n : ℕ) (t : Retry.Tape c.Tape n) (o : Opening (2^19))
    (hit : (scan n t).run world = some o) : check key f o = true := by
  induction n with
  | zero => contradiction
  | succ n ih =>
    obtain ⟨b,t⟩ := t
    rw [CheckpointPairOracle.first,RoK.OracleComp.run_bind,probe_value,keep] at hit
    cases h : check key f (answer b world) with
    | true => simp only [h,ite_true] at hit; cases Option.some.inj hit; exact h
    | false => simp only [h,Bool.false_eq_true,ite_false] at hit; exact ih t hit

theorem exhaustion (n : ℕ) :
    (𝔼 t : Retry.Tape c.Tape n, if ((scan n t).run world).isNone then (1:ℝ) else 0) = rate key stage c L f ^ n := by
  have eqn (t : Retry.Tape c.Tape n) : (if ((scan n t).run world).isNone then (1:ℝ) else 0) =
      Retry.miss (fun _ => false) (Retry.search passes n t).1 := by
    rw [scan_value]; cases (Retry.search passes n t).1 <;> rfl
  simp_rw [eqn]
  rw [Retry.failure]
  simp [Retry.badMass,Retry.miss,rate]

theorem rate_le (row : (StageProjection.split (stateAt key stage world).2).2 = some f)
    (accepted : f.Accepted key.lane.scheme (key.app.relation seed)) :
    rate key stage c L f ≤ CheckpointDeployedMass.stageMass key c stage L := by
  classical
  rw [← CheckpointDeployedMass.stage_exact]
  apply expect_le_expect
  intro b _
  change (if check key f (answer b world) then (0:ℝ) else 1) ≤ _
  cases h : check key f (answer b world) with
  | true => simp only [ite_true]; split <;> norm_num
  | false =>
    have miss : CheckpointCappedStage.Miss key c stage L b world :=
      ⟨f,row,CheckpointDeployedWorld.checked _ _ f accepted,fun ok => by
        rw [check_of_opened key f _ ok] at h; contradiction⟩
    simp [miss]

theorem trace_le (n : ℕ) (t : Retry.Tape c.Tape n) :
    ((scan n t).trace world).length ≤ (Retry.search passes n t).2 * L := by
  induction n with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    obtain ⟨b,t⟩ := t
    rw [CheckpointPairOracle.first,RoK.OracleComp.trace_bind,List.length_append,probe_value]
    have limit : ((probe key stage c L f b).trace world).length ≤ L := CheckpointPermutation.trace_bound world ((CheckpointPairFuel.cutoff_bound L _).map :
      (probe key stage c L f b).QueryBound L)
    cases h : check key f (answer b world) with
    | true => simpa only [keep,h,ite_true,Retry.search,RoK.OracleComp.trace,List.length_nil,Nat.add_zero,one_mul] using limit
    | false =>
      simp only [keep,h,Bool.false_eq_true,ite_false,Retry.search,Nat.add_mul,one_mul]
      exact (Nat.add_le_add limit (ih t)).trans_eq (Nat.add_comm ..)

theorem mean_calls (n : ℕ) :
    (𝔼 t : Retry.Tape c.Tape n, (((scan n t).trace world).length : ℝ)) ≤
      Retry.calls (rate key stage c L f) n * L := by
  have h := expect_le_expect (s := univ) (fun t _ => (Nat.cast_le (α := ℝ)).mpr (trace_le key stage c L f n t))
  simpa only [Nat.cast_mul,← expect_mul,Retry.cost,rate] using h

variable (start current : key.lane.types.State) (suffix : List key.lane.types.Witness)

noncomputable def recover (n : ℕ) (t : Retry.Tape c.Tape n) :=
  (scan n t).bind fun
  | none => pure none
  | some o => (Kind14RetryProgram.keyWords key).bind fun pp => some <$> Kind14RetryProgram.report key pp start current suffix f o

theorem recovered (n : ℕ) (t : Retry.Tape c.Tape n) :
    (recover key stage c L f start current suffix n t).run world =
      ((scan n t).run world).map (retryResult key start current suffix f) := by
  rw [recover,RoK.OracleComp.run_bind]
  cases (scan n t).run world with
  | none => rfl
  | some o => simp only [RoK.OracleComp.run_bind,key_value,RoK.OracleComp.run_map,Kind14RetryProgram.report_value key start current suffix f o,Option.map_some]

open scoped Classical in
theorem failure (claim : Claim key.lane.types key.lane.types.RunningWitness)
    (good : (Pending.fold 1 start current suffix f).Good key.lane.scheme (key.app.relation seed) 1 claim) (n : ℕ) :
    (𝔼 t : Retry.Tape c.Tape n, if ∃ v, (recover key stage c L f start current suffix n t).run world = some v ∧
      RetryValid key claim current v then (0:ℝ) else 1) = rate key stage c L f ^ n := by
  rw [←exhaustion]
  apply expect_congr rfl
  intro t _
  rw [recovered]
  cases got : (scan n t).run world with
  | none => simp
  | some o =>
    have ok := checked_valid key claim 1 start current suffix f o good (scan_checked key stage c L f n t o got)
    simp [ok]

theorem recover_calls (n : ℕ) (t : Retry.Tape c.Tape n) :
    ((recover key stage c L f start current suffix n t).trace world).length ≤
      (Retry.search passes n t).2 * L +
        (if ((scan n t).run world).isSome then keyCalls key + 330 else 0) := by
  rw [recover,RoK.OracleComp.trace_bind,List.length_append]
  apply Nat.add_le_add (trace_le key stage c L f n t)
  cases (scan n t).run world with
  | none => exact le_rfl
  | some o =>
    apply CheckpointPermutation.trace_bound
    apply (key_calls key).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    exact fun pp _ => (report_calls key pp start current suffix f o).map

theorem mean_recover_calls (n : ℕ) :
    (𝔼 t : Retry.Tape c.Tape n, (((recover key stage c L f start current suffix n t).trace world).length : ℝ)) ≤
      Retry.calls (rate key stage c L f) n * L + (1 - rate key stage c L f ^ n) * (keyCalls key + 330) := by
  have each (t : Retry.Tape c.Tape n) : (((recover key stage c L f start current suffix n t).trace world).length : ℝ) ≤
      ((Retry.search passes n t).2 : ℝ) * L + (1 - (if ((scan n t).run world).isNone then (1:ℝ) else 0)) * (keyCalls key + 330) := by
    have h := (Nat.cast_le (α := ℝ)).mpr (recover_calls key stage c L f start current suffix n t)
    cases hit : (scan n t).run world <;> simpa [hit] using h
  simpa only [expect_add_distrib,←expect_mul,expect_sub_distrib,Fintype.expect_const,Retry.cost,exhaustion,rate] using
    (expect_le_expect (s := univ) (fun t _ => each t))

open CheckpointBlockWork CheckpointPermutation CheckpointBlockExposure OracleComp OracleSpec
local notation "oracle" => RoK.PermQuery.answer world
local notation "loadStage" => forward (simulateQ (lower key.app seed) stage)

noncomputable def onPending (n : ℕ) (t : Retry.Tape c.Tape n) : Pending key.lane.types →
    Program (Option ((List key.lane.types.Witness ⊕ SpongePair) ⊕ key.lane.types.Break))
  | .fold 1 z0 zi ws file => recover key stage c L file z0 zi ws n t
  | _ => pure none

noncomputable def run (n : ℕ) (t : Retry.Tape c.Tape n) :=
  (loadStage).bind fun r => (onPending key stage c L n t r.2).mapQuery Sum.inl

theorem run_value (atBase : (stateAt key stage world).2.2 = .fold 1 start current suffix f)
    (n : ℕ) (t : Retry.Tape c.Tape n) :
    (run key stage c L n t).run oracle = (recover key stage c L f start current suffix n t).run world := by
  have pending : ((loadStage).run oracle).2 = .fold 1 start current suffix f := by
    rw [forward_run]; exact atBase
  rw [run,RoK.OracleComp.run_bind,pending,RoK.OracleComp.run_mapQuery]
  rfl

open scoped Classical in
theorem loss (claim : Claim key.lane.types key.lane.types.RunningWitness)
    (atBase : (stateAt key stage world).2.2 = .fold 1 start current suffix f)
    (good : (Pending.fold 1 start current suffix f).Good key.lane.scheme (key.app.relation seed) 1 claim) (n : ℕ) :
    (𝔼 t : Retry.Tape c.Tape n, if ∃ v, (run key stage c L n t).run oracle = some v ∧
      RetryValid key claim current v then (0:ℝ) else 1) ≤ CheckpointDeployedMass.stageMass key c stage L ^ n := by
  simp_rw [run_value key stage c L f start current suffix atBase]
  rw [failure key stage c L f start current suffix claim good]
  have row : (StageProjection.split (stateAt key stage world).2).2 = some f := by
    change (StageProjection.split (_, (stateAt key stage world).2.2)).2 = some f
    rw [atBase]; rfl
  exact pow_le_pow_left₀ (expect_nonneg (s := univ) fun b _ => by
    change 0 ≤ (if check key f (answer b world) then (0:ℝ) else 1); split <;> norm_num)
    (rate_le key stage c L f row good.2.2.2.2.1) n

theorem calls (atBase : (stateAt key stage world).2.2 = .fold 1 start current suffix f)
    (S : ℕ) (budget : MixedBound stage S) (n : ℕ) :
    (𝔼 t : Retry.Tape c.Tape n, (((run key stage c L n t).trace oracle).length : ℝ)) ≤
      S + (Retry.calls (rate key stage c L f) n * L + (1 - rate key stage c L f ^ n) * (keyCalls key + 330)) := by
  have pending : ((loadStage).run oracle).2 = .fold 1 start current suffix f := by
    rw [forward_run]; exact atBase
  have eqn (t : Retry.Tape c.Tape n) : ((run key stage c L n t).trace oracle).length =
      ((loadStage).trace oracle).length + ((recover key stage c L f start current suffix n t).trace world).length := by
    rw [run,RoK.OracleComp.trace_bind,pending,RoK.OracleComp.trace_mapQuery,List.length_append,List.length_map]
    rfl
  simp_rw [eqn,Nat.cast_add,expect_add_distrib,Fintype.expect_const]
  exact add_le_add (by exact_mod_cast trace_bound oracle (mixed_bound key.app seed stage S budget))
    (mean_recover_calls key stage c L f start current suffix n)

end ProtogaLattice.Exec.IVC.Kind14CheckedRetries
