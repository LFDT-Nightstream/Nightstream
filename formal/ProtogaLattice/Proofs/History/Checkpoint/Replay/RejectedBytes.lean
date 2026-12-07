import ProtogaLattice.Proofs.History.Checkpoint.Replay.Parent.ReturnRate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Restart.Reporter

/-! # Failed-row prediction for the shorter kind-14 file emitted by a history restart -/

namespace ProtogaLattice.Exec.IVC.CheckpointRejectedBytes
open Protocols.IVC LaneCost AdaptiveFoldGame Kind14History HistoryChainSoundness CheckpointHistoryReplay
  CheckpointPermutation CheckpointBlockExposure CheckpointChosenApplication CheckpointFailedPrediction
  CheckpointPrefixProducer OracleSpec OracleComp
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1

variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (z : Seed) (A : Raw)
variable (v : Kind14Arguments.Arguments) (s : Submission) (bits : CheckpointCheckedSeeded.Coins limits tries)
local notation "k" => s.key z
local notation "B" => replay A v
local notation "pinned" => CheckpointDeployedWorld.world
local notation "root" => CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned
local notation "childBytes" => RoK.OracleComp.run (CheckpointPrefixDescent.child limits caps tries z A bits) pinned
local notation "frameAt" => frame k B limits caps tries bits

theorem classified (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (x y : HashInput (s.key z).lane.types)
    (hit : evalWithAnswerFn (answers pinned) (simulateQ (lower s.app (List.ofFn z))
      (CheckpointCheckedHistory.run k limits caps tries (CheckpointClearFileProducer.producer k B) bits)) =
        some (.collision x y))
    (domain : (spongePair (s.key z).lane x y).domain = .accumulator) (later : 2 ≤ x.iteration)
    (reject : ¬CheckpointInnerPrefix.eligible z childBytes) :
    ∃ (f : FoldClaim (s.key z).lane.types) (W : (s.key z).lane.types.RunningWitness) (w : (s.key z).lane.types.FreshWitness),
      let i := ((s.app.relation (List.ofFn z)).read w).1
      (frameAt).2 = some (f,W,w) ∧ childBytes = encode k v W w ∧
      (x.running.cm ≠ y.running.cm ∨ i.fresh.1 = 0 ∨ originalFailure k B limits caps tries bits) := by
  obtain ⟨f,W,w,src,saved,cover⟩ := restart_failure k B limits caps tries bits x y inv depth hit domain later
  have ended := (CheckpointSavedOpening.captured_at k limits caps tries B inv bits x y hit).1
  have output := emit_saved limits caps tries z A bits v s read checked x y f W w encode ended saved later
  have bytes : childBytes = encode k v W w := (CheckpointPrefixDescent.child_value limits caps tries z A bits).trans
    (congrArg (fun o => o.getD []) output)
  refine ⟨f,W,w,saved,bytes,cover (fun accepts => reject ?_)⟩
  let inp := ((s.app.relation (List.ofFn z)).read w).1
  let child := CheckpointCollisionPrefix.submission k inp W
  have header := CheckpointCollisionPrefix.decode v s child checked rfl
  have extent := resume_supported limits caps tries z A v s bits
  dsimp only at extent
  rw [resume_value limits caps tries z A v s bits read] at extent
  have live := CheckpointReplaySupport.mask_eq k W (extent f W w saved).1
  have safe := reachedCounterSafe s.app (List.ofFn z) _ (depth.trans_lt (by decide : 64 < Params.v1Modulus))
    (CheckpointCheckedHistory.returned_from k limits caps tries (CheckpointClearFileProducer.producer k B) inv bits _ hit).2
  have smaller := (CheckpointInnerPrefix.restart k root x y f W w src safe domain later).2.1.le.trans depth
  rw [bytes]
  exact ⟨child,CheckpointInnerPrefix.predecessor k W w,header,
    CheckpointInnerPrefix.read_predecessor k W w live (smaller.trans_lt (by decide)),smaller,accepts⟩

def unresolved (x y : HashInput (s.key z).lane.types) (w : (s.key z).lane.types.FreshWitness) : Prop :=
  x.running.cm ≠ y.running.cm ∨ ((s.app.relation (List.ofFn z)).read w).1.fresh.1 = 0

def rejected : Prop :=
  CheckpointRestartChain.accumulator limits caps tries z A bits ∧ ¬CheckpointInnerPrefix.eligible z childBytes

theorem restart_case (ready : CheckpointInnerPrefix.ready z (A.run pinned)) (bad : rejected limits caps tries z A bits) :
    ∃ (v : Kind14Arguments.Arguments) (s : Submission)
      (x y : HashInput (s.key z).lane.types) (f : FoldClaim (s.key z).lane.types)
      (W : (s.key z).lane.types.RunningWitness) (w : (s.key z).lane.types.FreshWitness),
      let key := s.key z
      let src := replay A v
      Kind14Arguments.encoding.decode (A.run pinned) = some v ∧ v.check = some s ∧
      (frame key src limits caps tries bits).1.2 = .done (.collision x y) ∧
      (frame key src limits caps tries bits).2 = some (f,W,w) ∧ childBytes = encode key v W w ∧
      evalWithAnswerFn (answers pinned) (simulateQ (lower s.app (List.ofFn z))
        (CheckpointCheckedHistory.run key limits caps tries (CheckpointClearFileProducer.producer key src) bits)) = some (.collision x y) ∧
      (unresolved z s x y w ∨ originalFailure key src limits caps tries bits) := by
  obtain ⟨s,c,header,parsed,depth,accepted,absent⟩ := ready
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff ..).mp header
  have read := (Kind14Arguments.encoding.canonical ..).2 enc
  let key := s.key z
  let B₀ := replay A v
  let P := CheckpointClearFileProducer.producer key B₀
  have original := CheckpointInnerPrefix.original_read z A v s c read checked parsed
  have inv : Invariant 64 (InitialHistoryRecord.record ⟨key,c⟩) :=
    ⟨.start,Pending.good_start (S := key.lane.scheme) (R := s.app.relation (List.ofFn z))
      (ext := fun _ _ w => w) accepted depth⟩
  have initial : Invariant 64 (InitialHistoryRecord.record ⟨key,CheckpointClearHistory.original key P pinned⟩) :=
    original.symm ▸ inv
  have size : (CheckpointClearHistory.original key P pinned).steps ≤ 64 := original.symm ▸ depth
  obtain ⟨atAcc,declined⟩ := bad
  have term := (CheckpointReachedAccumulator.accumulator_iff key B₀ limits caps tries size initial bits).mp
  unfold CheckpointRestartChain.accumulator at atAcc
  simp only [CheckpointPrimitiveReports.program,RoK.OracleComp.run_map,forward_run,CheckpointCheckedSeeded.report,
    evalWithAnswerFn_bind,lift_value,CheckpointCheckedSeeded.selected,read,checked,evalWithAnswerFn_pure] at atAcc
  obtain ⟨x,y,hit,_,_,domain⟩ := term atAcc
  obtain ⟨f,W,w,_,src⟩ := CheckpointSavedOpening.captured key limits caps tries B₀ initial bits x y hit
  have safe := reachedCounterSafe s.app (List.ofFn z) _ (size.trans_lt (by decide : 64 < Params.v1Modulus))
    (CheckpointCheckedHistory.returned_from key limits caps tries P initial bits _ hit).2
  have later : 2 ≤ x.iteration := by
    by_contra early
    have pos := src.1
    obtain ⟨ws,hist⟩ := CheckpointReachedAccumulator.base_opening key _ x y ⟨f,W,w,src⟩ safe domain (by omega)
    rw [original] at hist
    obtain ⟨count,start,finish,_⟩ := (Kind14History.read_iff s z c).mp parsed
    exact absent ⟨ws,c.z0,start,hist.1.trans count.symm,hist.2.1,(congrArg List.ofFn hist.2.2).trans finish⟩
  obtain ⟨g,V,u,saved,bytes,rest⟩ := classified limits caps tries z A v s bits read checked initial size x y hit domain later declined
  refine ⟨v,s,x,y,g,V,u,read,checked,(CheckpointSavedOpening.captured_at key limits caps tries B₀ initial bits x y hit).1,saved,bytes,hit,?_⟩
  rcases rest with different | zero | other
  · exact Or.inl (Or.inl different)
  · exact Or.inl (Or.inr zero)
  · exact Or.inr other

open scoped BigOperators
open Finset Fintype

noncomputable def stopCharge : ℝ :=
  match Kind14Arguments.encoding.decode (A.run pinned) with
  | none => 0
  | some v =>
    match v.check with
    | none => 0
    | some s =>
      let key := s.key z
      let src := replay A v
      let state := frame key src limits caps tries bits
      match state.1.2,state.2 with
      | .done (.collision x y),some (_,_,w) =>
        if unresolved z s x y w then 1
        else if originalFailure key src limits caps tries bits then 1 else 0
      | _,_ => 0

private theorem stopped (ready : CheckpointInnerPrefix.ready z (A.run pinned)) (bad : rejected limits caps tries z A bits) :
    stopCharge limits caps tries z A bits = 1 := by
  obtain ⟨v,s,x,y,f,W,w,orig,checked,ended,saved,_,_,rest⟩ := restart_case limits caps tries z A bits ready bad
  simp only [stopCharge,orig,checked,ended,saved]
  split
  · rfl
  · rename_i ok
    exact ite_eq_left (rest.resolve_left ok)

open HistoryAdaptiveFork.ChosenFile CheckpointPrefixProjection CheckpointSavedLine in
set_option maxRecDepth 5000 in
theorem zero_fresh_challenges (key : KeyInput) (f : FoldClaim key.lane.types)
    (W : key.lane.types.RunningWitness) (w : key.lane.types.FreshWitness)
    (opened : f.Extracted (key.app.relation (List.ofFn key.seed)) (.inl (W,w))) :
    let io := (key.app.relation (List.ofFn key.seed)).read w
    0 < io.1.iteration → f.running.cm = io.2.runningNext.cm → io.1.fresh.1 = 0 →
    ∀ c ∈ Params.nega64ChallengeSet.C, Bounded key.app (List.ofFn key.seed) (embeddedFile key io.1)
      (c,fun j => (W j).toRq) := by
  intro io pos cm zero c mem
  obtain ⟨_,eq,short⟩ := bounded key f W w opened pos cm
  refine ⟨mem,?_,short⟩
  have vanishes : (fun j => RqC.toRq ((embeddedFile key io.1).fresh.1 j)) = 0 := by
    funext j
    change RqC.toRq (io.1.fresh.1 j) = 0
    rw [zero]
    exact RqC.toRq_zero
  dsimp only [io] at vanishes ⊢
  simpa only [savedLeaf,vanishes,smul_zero,add_zero] using eq

def unresolvedAt : Prop :=
  ∃ x y f W w, frameAt.1.2 = .done (.collision x y) ∧ frameAt.2 = some (f,W,w) ∧ unresolved z s x y w

open CheckpointVerifierBudget in
set_option maxRecDepth 4000 in
theorem rejected_rate (S : ℕ) (budget : A.QueryBound S) (ready : CheckpointInnerPrefix.ready z (A.run pinned))
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s) :
    let T := S+∑ j ∈ range 64, tries j*caps j
    let test := CheckpointParentReturnRate.test k B limits caps tries
    let rate := fun t (p : Equiv.Perm Block) => if (test t).run p then (1:ℝ) else 0
    T < Params.v1Modulus^5 → T+2*rowCost s.app (List.ofFn z) ≤ Params.v1Modulus^12 →
    (𝔼 t, if rejected limits caps tries z A t then (1:ℝ) else 0) ≤
      (𝔼 t, if rejected limits caps tries z A t ∧ unresolvedAt limits caps tries z A v s t then (1:ℝ) else 0) +
      ((𝔼 t, rate t pinned) - (𝔼 t, 𝔼 p, rate t p) + CheckpointParentReturnRate.bound k T) := by
  intro T test rate room fits
  obtain ⟨s₀,c,header,parsed,depth,accepted,absent⟩ := ready
  have decoded := (Kind14Arguments.decode_iff _ _).2 ⟨v,(Kind14Arguments.encoding.canonical ..).1 read,checked⟩
  cases Option.some.inj (decoded.symm.trans header)
  have original := CheckpointInnerPrefix.original_read z A v s c read checked parsed
  have inv : Invariant 64 (InitialHistoryRecord.record ⟨k,c⟩) :=
    ⟨.start,Pending.good_start (S := (s.key z).lane.scheme) (R := s.app.relation (List.ofFn z))
      (ext := fun _ _ w => w) accepted depth⟩
  have bound := (CheckpointParentReturnRate.reached_loss k B limits caps tries S (replay_bound A v S budget)
    (original.symm ▸ inv) (original.symm ▸ depth) room fits).2
  apply le_trans _ (add_le_add (le_refl _) bound)
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro t _
  by_cases h : rejected limits caps tries z A t
  · obtain ⟨v',s',x,y,f,W,w,hv,hs,ended,saved,_,_,cases'⟩ :=
      restart_case limits caps tries z A t ⟨s,c,decoded,parsed,depth,accepted,absent⟩ h
    cases Option.some.inj (read.symm.trans hv)
    cases Option.some.inj (checked.symm.trans hs)
    rcases cases' with other | failed
    · have u : unresolvedAt limits caps tries z A v s t := ⟨x,y,f,W,w,ended,saved,other⟩
      simp only [h,u,true_and,ite_true]
      split <;> norm_num
    · simp only [h,failed,true_and,ite_true]
      split <;> norm_num
  · simp only [h,false_and,ite_false,zero_add]
    split <;> norm_num

noncomputable def residual : ℕ → Raw → ℝ
  | 0,_ => 0
  | d+1,src => CheckpointRestartLoss.replayMass limits caps tries z src +
      𝔼 b : CheckpointCheckedSeeded.Coins limits tries, if CheckpointRestartChain.accumulator limits caps tries z src b then
        let next := CheckpointPrefixDescent.child limits caps tries z src b
        if CheckpointInnerPrefix.eligible z (next.run pinned) then residual d next else stopCharge limits caps tries z src b
      else 0

theorem residual_eq (d : ℕ) (src : Raw) (ready : CheckpointInnerPrefix.ready z (src.run pinned)) :
    residual limits caps tries z d src = CheckpointRestartReporter.residual limits caps tries z d src := by
  induction d generalizing src with
  | zero => rfl
  | succ d ih =>
    rw [residual,CheckpointRestartReporter.residual]
    apply congrArg (CheckpointRestartLoss.replayMass limits caps tries z src + ·)
    apply expect_congr rfl
    intro b _
    dsimp only
    by_cases hit : CheckpointRestartChain.accumulator limits caps tries z src b
    · simp only [ite_eq_left hit]
      let next := CheckpointPrefixDescent.child limits caps tries z src b
      by_cases ok : CheckpointInnerPrefix.eligible z (next.run pinned)
      · rw [ite_eq_left ok,ite_eq_left ok]
        obtain ⟨bytes,_,ch,_,_,_,_,_,_,emit,_,parsed,_,_,_,_,_,_,_,_,_,_,_,_,absent,_⟩ :=
          CheckpointPrefixProducer.emitted_inner limits caps tries z src b ready hit
        have out : next.run pinned = bytes := (CheckpointPrefixDescent.child_value limits caps tries z src b).trans
          (congrArg (fun o => o.getD []) emit)
        obtain ⟨r,c,header,inner,bound,accept⟩ := ok
        cases Option.some.inj (header.symm.trans (out.symm ▸ parsed))
        exact ih next ⟨_,c,header,inner,bound,accept,absent⟩
      · rw [ite_eq_right ok,ite_eq_right ok]
        exact stopped limits caps tries z src b ready ⟨hit,ok⟩
    · simp only [ite_eq_right hit]

open CheckpointPrimitiveReports (hashBytes vectorBytes)
open CheckpointRestartReporter (success)
open CheckpointReachedAccumulator (atDomain)

noncomputable def falseResidual := if FalseFile z A then min 1 (residual limits caps tries z 64 A) else 0

private theorem false_eq : falseResidual limits caps tries z A = CheckpointRestartReporter.falseResidual limits caps tries z A := by
  unfold falseResidual CheckpointRestartReporter.falseResidual
  by_cases bad : FalseFile z A
  · rw [ite_eq_left bad,ite_eq_left bad,residual_eq limits caps tries z 64 A (CheckpointRestartChain.false_ready z A bad).1]
  · rw [ite_eq_right bad,ite_eq_right bad]

theorem seeded {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 u : Seed, 𝔼 t : Tape, if FalseFile u (attack u t) then (1:ℝ) else 0) ≤
      𝔼 u : Seed, 𝔼 t : Tape, (falseResidual limits caps tries u (attack u t) +
        success limits caps tries u hashBytes (atDomain .state) 64 (attack u t) +
        success limits caps tries u vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS) 64 (attack u t)) := by
  simp_rw [false_eq]
  exact CheckpointRestartReporter.seeded_false_residual limits caps tries attack

end ProtogaLattice.Exec.IVC.CheckpointRejectedBytes
