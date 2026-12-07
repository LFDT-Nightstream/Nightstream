import ProtogaLattice.Proofs.History.Checkpoint.Replay.Restart.Reporter
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Setup.Fold

/-! # Deployed fold-target reports from the original run at an eligible history restart -/

namespace ProtogaLattice.Exec.IVC.CheckpointRestartTarget
open Protocols.IVC LaneCost AdaptiveFoldGame Kind14History HistoryChainSoundness CheckpointHistoryReplay
  CheckpointPermutation CheckpointChosenApplication CheckpointTargetCollision CheckpointPrimitiveReports
  CheckpointBlockExposure OracleComp OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1

variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (z : Seed) (A : Raw)
local notation "world" => CheckpointDeployedWorld.world
local notation "coins" => CheckpointCheckedSeeded.Coins limits tries

theorem reported (b : coins) (parent : CheckpointInnerPrefix.ready z (A.run world))
    (hit : CheckpointRestartChain.accumulator limits caps tries z A b) :
    wins z (evalWithAnswerFn (answers world) (CheckpointTargetCollision.program limits caps tries b z A)) := by
  obtain ⟨s,c,header,parsed,depth,accepted,absent⟩ := parent
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff ..).mp header
  have read := (Kind14Arguments.encoding.canonical ..).2 enc
  let k := s.key z
  let B := replay A v
  let P := CheckpointClearFileProducer.producer k B
  let root := CheckpointClearHistory.original k P world
  have original : root = c := CheckpointInnerPrefix.original_read z A v s c read checked parsed
  have inv : Invariant 64 (InitialHistoryRecord.record ⟨k,c⟩) :=
    ⟨.start,Pending.good_start (S := k.lane.scheme) (R := s.app.relation (List.ofFn z))
      (ext := fun _ _ w => w) accepted depth⟩
  have initial : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩) := original.symm ▸ inv
  have size : root.steps ≤ 64 := original.symm ▸ depth
  have term := CheckpointReachedAccumulator.accumulator_iff k B limits caps tries size initial b
  unfold CheckpointRestartChain.accumulator at hit
  simp only [CheckpointPrimitiveReports.program,RoK.OracleComp.run_map,forward_run,CheckpointCheckedSeeded.report,
    evalWithAnswerFn_bind,lift_value,CheckpointCheckedSeeded.selected,read,checked,evalWithAnswerFn_pure] at hit
  obtain ⟨r,found,win⟩ := CheckpointTargetCollision.reached_from k B limits caps tries b size initial (term.mp hit) (by
    intro x y ended
    by_contra early
    obtain ⟨f,W,w,_,src⟩ := CheckpointSavedOpening.captured k limits caps tries B initial b x y ended
    obtain ⟨a,d,h,path,_,domain⟩ := term.mp hit
    cases Option.some.inj (ended.symm.trans h)
    have safe := reachedCounterSafe s.app (List.ofFn z) root (size.trans_lt (by decide : 64 < Params.v1Modulus)) path
    have pos := src.1
    obtain ⟨ws,hist⟩ := CheckpointReachedAccumulator.base_opening k root x y ⟨f,W,w,src⟩ safe domain (by omega)
    rw [original] at hist
    obtain ⟨count,start,finish,_⟩ := (Kind14History.read_iff s z c).mp parsed
    exact absent ⟨ws,c.z0,start,hist.1.trans count.symm,hist.2.1,(congrArg List.ofFn hist.2.2).trans finish⟩)
  rw [CheckpointTargetCollision.program,evalWithAnswerFn_bind,lift_value]
  simp only [selectReport,read,checked,evalWithAnswerFn_map]
  rw [(mixed s.app (List.ofFn z) world _).1]
  change wins z (((evalWithAnswerFn (mixedAnswers (Duplex.oracle ⟨world⟩ (tag k.app (List.ofFn k.seed))) world) (reporter k B limits caps tries b)).map _).getD [])
  rw [found]
  exact ⟨A.run world,_,v,s,r,StageProjection.unframe_frame ..,read,checked,
    ((CanonicalStageWire.foldClaim s.app (List.ofFn z)).canonical ..).2 rfl,win⟩

open scoped Classical BigOperators
open Finset

def stopped (b : coins) : Prop :=
  CheckpointRestartChain.accumulator limits caps tries z A b ∧
      ¬CheckpointInnerPrefix.eligible z ((CheckpointPrefixDescent.child limits caps tries z A b).run world)

noncomputable def checkedBound (allowance queries : ℕ) : ℝ :=
    let n := queries + (queries + ∑ j ∈ range 64, tries j * caps j) + (allowance+330)
    let test := fun b p => evalWithAnswerFn (answers p) (CheckpointSetupFold.experiment z allowance limits caps tries b A)
    let ideal := fun b => ((univ.filter fun p : Equiv.Perm Block => test b p = true).card : ℚ) / (Fintype.card Block).factorial
    ((𝔼 b : coins, if test b world then (1:ℝ) else 0) - (𝔼 b : coins, (ideal b : ℝ))) +
    ((((n^2+n : ℕ) : ℚ) / (Params.v1Modulus^4-1 : ℕ) +
      RoK.permEscapeSum (fun i => i*Params.v1Modulus^12) (Fintype.card Block) 0 n : ℚ) : ℝ)

noncomputable def stopBound (allowance queries : ℕ) : ℝ :=
    (𝔼 b : coins, if stopped limits caps tries z A b ∧ CheckpointSetupFold.overBudget z allowance
      (evalWithAnswerFn (answers world) (CheckpointTargetCollision.program limits caps tries b z A)) then (1:ℝ) else 0) +
    checkedBound limits caps tries z A allowance queries

theorem checked_rate (allowance queries : ℕ) (budget : A.QueryBound queries)
    (room : queries + (queries + ∑ j ∈ range 64, tries j * caps j) + (allowance+330) ≤ Params.v1Modulus^12) :
    (𝔼 b : coins, if evalWithAnswerFn (answers world) (CheckpointSetupFold.experiment z allowance limits caps tries b A)
      then (1:ℝ) else 0) ≤ checkedBound limits caps tries z A allowance queries := by
  let n := queries + (queries + ∑ j ∈ range 64, tries j * caps j) + (allowance+330)
  let test := fun b p => evalWithAnswerFn (answers p) (CheckpointSetupFold.experiment z allowance limits caps tries b A)
  let ideal := fun b => ((univ.filter fun p : Equiv.Perm Block => test b p = true).card : ℚ) / (Fintype.card Block).factorial
  have price := fun b => CheckpointSetupFold.ideal z allowance limits caps tries b A queries budget room
  have bound : (𝔼 b : coins, (ideal b : ℝ)) ≤
      ((((n^2+n : ℕ) : ℚ) / (Params.v1Modulus^4-1 : ℕ) +
        RoK.permEscapeSum (fun i => i*Params.v1Modulus^12) (Fintype.card Block) 0 n : ℚ) : ℝ) := by
    apply le_trans (expect_le_expect (fun b _ => (Rat.cast_le (K := ℝ)).mpr (price b)))
    rw [Fintype.expect_const]
  unfold checkedBound
  dsimp only
  dsimp only [ideal,test,n] at bound
  linarith only [bound]

theorem stop_rate (allowance queries : ℕ) (parent : CheckpointInnerPrefix.ready z (A.run world))
    (budget : A.QueryBound queries)
    (room : queries + (queries + ∑ j ∈ range 64, tries j * caps j) + (allowance+330) ≤ Params.v1Modulus^12) :
    (𝔼 b : coins, if stopped limits caps tries z A b then (1:ℝ) else 0) ≤ stopBound limits caps tries z A allowance queries := by
  unfold stopBound
  let stop := stopped limits caps tries z A
  let test := fun b p => evalWithAnswerFn (answers p) (CheckpointSetupFold.experiment z allowance limits caps tries b A)
  let overflow := fun b => CheckpointSetupFold.overBudget z allowance (evalWithAnswerFn (answers world)
    (CheckpointTargetCollision.program limits caps tries b z A))
  have covered : (𝔼 b : coins, if stop b then (1:ℝ) else 0) ≤
      (𝔼 b : coins, if stop b ∧ overflow b then (1:ℝ) else 0) +
      (𝔼 b : coins, if test b world then (1:ℝ) else 0) := by
    rw [←expect_add_distrib]
    apply expect_le_expect
    intro b _
    by_cases stopped : stop b
    · have win := reported limits caps tries z A b parent stopped.1
      rcases (CheckpointSetupFold.retained z allowance limits caps tries b A).mp win with ok | over
      · change test b world = true at ok
        simp [ok,stopped]; split <;> norm_num
      · have h : overflow b := over.2
        simp [stopped,h]; split <;> norm_num
    · simp [stopped]; split <;> norm_num
  exact covered.trans (add_le_add_right (checked_rate limits caps tries z A allowance queries budget room) _)

private theorem continuation (parent : CheckpointInnerPrefix.ready z (A.run world)) (b : coins)
    (hit : CheckpointRestartChain.accumulator limits caps tries z A b) :
    let next := CheckpointPrefixDescent.child limits caps tries z A b
    CheckpointInnerPrefix.eligible z (next.run world) → CheckpointInnerPrefix.ready z (next.run world) := by
  intro next eligible
  obtain ⟨bytes,_,ch,_,_,_,_,_,_,emits,_,decoded,_,_,_,_,_,_,_,_,_,_,_,_,absent,_⟩ :=
    CheckpointPrefixProducer.emitted_inner limits caps tries z A b parent hit
  have out : next.run world = bytes := (CheckpointPrefixDescent.child_value limits caps tries z A b).trans
    (congrArg (fun o => o.getD []) emits)
  obtain ⟨s,c,header,read,bound,yes⟩ := eligible
  cases Option.some.inj (header.symm.trans (out.symm ▸ decoded))
  exact ⟨_,c,header,read,bound,yes,absent⟩

noncomputable def accumulate (price : Raw → ℕ → ℝ) : ℕ → Raw → ℕ → ℝ
  | 0,_,_ => 0
  | d+1,src,S =>
    let nextS := S + ∑ j ∈ range 64, tries j * caps j
    CheckpointRestartLoss.replayMass limits caps tries z src + price src S +
      CheckpointRestartReporter.visits limits caps tries z src (fun next => accumulate price d next nextS)

noncomputable abbrev residual (allowance : ℕ) :=
  accumulate limits caps tries z (fun src S => stopBound limits caps tries z src allowance S)

theorem residual_le (allowance d S : ℕ) (parent : CheckpointInnerPrefix.ready z (A.run world)) (budget : A.QueryBound S)
    (room : ∀ j < d, let q := S + j * ∑ i ∈ range 64, tries i * caps i
      q + (q + ∑ i ∈ range 64, tries i * caps i) + (allowance+330) ≤ Params.v1Modulus^12) :
    CheckpointRestartReporter.residual limits caps tries z d A ≤ residual limits caps tries z allowance d A S := by
  induction d generalizing A S with
  | zero => rfl
  | succ d ih =>
    have localRate := stop_rate limits caps tries z A allowance S parent budget (by simpa using room 0 (by omega))
    rw [CheckpointRestartReporter.residual,residual,accumulate,add_assoc]
    apply add_le_add_right
    apply le_trans _ (add_le_add_left localRate _)
    unfold CheckpointRestartReporter.visits
    rw [←expect_add_distrib]
    apply expect_le_expect
    intro b _
    dsimp only [stopped]
    by_cases hit : CheckpointRestartChain.accumulator limits caps tries z A b
    · by_cases ok : CheckpointInnerPrefix.eligible z ((CheckpointPrefixDescent.child limits caps tries z A b).run world)
      · simp only [hit,ok,not_true_eq_false,and_false,ite_false,ite_true,zero_add,and_self]
        apply ih _ _ (continuation limits caps tries z A parent b hit ok) (CheckpointPrefixDescent.child_calls limits caps tries z A b S budget)
        intro j hj
        simpa only [Nat.succ_mul,Nat.add_assoc,Nat.add_left_comm,Nat.add_comm] using room (j+1) (by omega)
      · simp [hit,ok]
    · simp [hit]

open CheckpointPrimitiveReports (hashBytes vectorBytes)
open CheckpointReachedAccumulator (atDomain)
open CheckpointRestartReporter (success)

theorem seeded {Tape : Type} [Fintype Tape] (family : Seed → Tape → Raw) (allowance S : ℕ)
    (budget : ∀ z t, (family z t).QueryBound S)
    (room : ∀ j < 64, let q := S + j * ∑ i ∈ range 64, tries i * caps i
      q + (q + ∑ i ∈ range 64, tries i * caps i) + (allowance+330) ≤ Params.v1Modulus^12) :
    (𝔼 u : Seed, 𝔼 t : Tape, if FalseFile u (family u t) then (1:ℝ) else 0) ≤
      𝔼 u : Seed, 𝔼 t : Tape, ((if FalseFile u (family u t) then min 1 (residual limits caps tries u allowance 64 (family u t) S) else 0) +
        CheckpointRestartReporter.success limits caps tries u hashBytes (atDomain .state) 64 (family u t) +
        CheckpointRestartReporter.success limits caps tries u vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS) 64 (family u t)) := by
  apply (CheckpointRestartReporter.seeded_false_residual limits caps tries family).trans
  apply expect_le_expect
  intro u _
  apply expect_le_expect
  intro t _
  apply add_le_add_left
  apply add_le_add_left
  unfold CheckpointRestartReporter.falseResidual
  by_cases bad : FalseFile u (family u t)
  · simp only [ite_eq_left bad]
    exact min_le_min_left _ (residual_le limits caps tries u (family u t) allowance 64 S
      (CheckpointRestartChain.false_ready u _ bad).1 (budget u t) room)
  · simp [bad]

end ProtogaLattice.Exec.IVC.CheckpointRestartTarget
