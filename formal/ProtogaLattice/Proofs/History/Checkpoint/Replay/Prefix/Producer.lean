import ProtogaLattice.Proofs.History.Checkpoint.Replay.InnerPrefix

/-! # Emitting the shorter kind-14 file during a checked seeded replay -/

namespace ProtogaLattice.Exec.IVC.CheckpointPrefixProducer
open Protocols.IVC AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointHistoryReplay LaneCost
  CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockExposure OracleComp OracleSpec
open CheckpointChosenApplication (Raw replay FalseFile)
open CheckpointCollisionPrefix (submission arguments liveWitness)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world
variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts

def encode (k : KeyInput) (v : Kind14Arguments.Arguments) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness) :=
  let inp := ((k.app.relation (List.ofFn k.seed)).read w).1
  Kind14Arguments.encoding.encode (arguments v (submission k inp W))

abbrev Encoder := (k : KeyInput) → Kind14Arguments.Arguments → k.lane.types.RunningWitness → k.lane.types.FreshWitness → List Bool

def candidate (emit : Encoder) (k : KeyInput) (v : Kind14Arguments.Arguments) (frame : CheckpointSavedOpening.Frame k) : Option (List Bool) :=
  match frame.1.2,frame.2 with
  | .done (.collision x _),some (_,W,w) => if 2 ≤ x.iteration then some (emit k v W w) else none
  | _,_ => none

variable (z : Seed) (A : Raw)
noncomputable def resume (v : Kind14Arguments.Arguments) (s : Submission) (bits : coins) :=
  let k := s.key z
  let P := CheckpointClearFileProducer.producer k (replay A v)
  let original := CheckpointClearFileProducer.claim k (CheckpointChosenApplication.args v)
  CheckpointSavedOpening.drive k schedule cap attempts 64 (CheckpointClearHistory.start k P) bits
    ((InitialHistoryRecord.record ⟨k,original⟩).2,none)

theorem resume_supported (v : Kind14Arguments.Arguments) (s : Submission) (bits : coins) :
    let M := mixedAnswers (Duplex.oracle ⟨pinned⟩ (tag s.app (List.ofFn z))) pinned
    CheckpointReplaySupport.savedLive (s.key z) (evalWithAnswerFn M (resume schedule cap attempts z A v s bits)) :=
  CheckpointReplaySupport.drive (s.key z) schedule cap attempts 64 _ (CheckpointReplaySupport.initial _ _) bits _ (by
    intro f W w h; cases h) pinned

theorem resume_value (v : Kind14Arguments.Arguments) (s : Submission) (bits : coins)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) :
    let k := s.key z
    let P := CheckpointClearFileProducer.producer k (replay A v)
    let M := mixedAnswers (Duplex.oracle ⟨pinned⟩ (tag s.app (List.ofFn z))) pinned
    evalWithAnswerFn M (resume schedule cap attempts z A v s bits) =
      evalWithAnswerFn M (CheckpointSavedOpening.run k schedule cap attempts P bits) := by
  intro k P M
  simp only [CheckpointSavedOpening.run,evalWithAnswerFn_bind]
  have orig := (CheckpointClearFileProducer.original_claim k (replay A v)).trans
    (congrArg (CheckpointClearFileProducer.claim k) (CheckpointChosenApplication.replay_value k A v read))
  have start : evalWithAnswerFn M (CheckpointClearHistory.start k P) =
      (InitialHistoryRecord.record ⟨k,CheckpointClearFileProducer.claim k (CheckpointChosenApplication.args v)⟩).2 := by
    unfold CheckpointClearHistory.start
    let initial (c : Claim k.lane.types k.lane.types.RunningWitness) : CheckpointReachedPair.State k :=
      (InitialHistoryRecord.record ⟨k,c⟩).2
    exact (evalWithAnswerFn_map M initial P).trans (congrArg initial orig)
  rw [start]
  rfl

noncomputable def selected (emit : Encoder) (raw : List Bool) (bits : coins) : OracleComp PermSpec (Option (List Bool)) := do
  let some v := Kind14Arguments.encoding.decode raw | return none
  let some s := v.check | return none
  let k := s.key z
  simulateQ (lower s.app (List.ofFn z))
    (candidate emit k v <$> resume schedule cap attempts z A v s bits)

noncomputable def program (bits : coins) (emit : Encoder := encode) :=
  forward (CheckpointPermutation.lift A >>= fun bytes => selected schedule cap attempts z A emit bytes bits)

attribute [local irreducible] CheckpointSavedOpening.run in
theorem calls (bits : coins) (S : ℕ) (budget : A.QueryBound S) (emit : Encoder := encode) :
    (program schedule cap attempts z A bits emit).QueryBound (S + ∑ j ∈ Finset.range 64, attempts j * cap j) := by
  rw [program,forward_bind,forward_lift]
  apply RoK.OracleComp.QueryBound.bind (budget.mapQuery _) (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro bytes _
  unfold selected
  split
  · rename_i v _
    split
    · rename_i s _
      apply mixed_bound
      apply (mapBudget ..).2
      exact CheckpointSavedOpening.drive_calls ..
    · exact .pure _ _
  · exact .pure _ _

theorem emit_saved (bits : coins) (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (x y : HashInput (s.key z).lane.types) (f : FoldClaim (s.key z).lane.types)
    (W : (s.key z).lane.types.RunningWitness) (w : (s.key z).lane.types.FreshWitness) (emit : Encoder) :
    let k := s.key z
    let P := CheckpointClearFileProducer.producer k (replay A v)
    let M := mixedAnswers (Duplex.oracle ⟨pinned⟩ (tag s.app (List.ofFn z))) pinned
    let frame := evalWithAnswerFn M (CheckpointSavedOpening.run k schedule cap attempts P bits)
    frame.1.2 = .done (.collision x y) → frame.2 = some (f,W,w) → 2 ≤ x.iteration →
      (program schedule cap attempts z A bits emit).run (RoK.PermQuery.answer pinned) = some (emit k v W w) := by
  intro k P M frame ended saved later
  rw [program,forward_run,evalWithAnswerFn_bind,lift_value]
  simp only [selected,read,checked,(mixed s.app (List.ofFn z) pinned _).1,evalWithAnswerFn_map]
  rw [resume_value schedule cap attempts z A v s bits read]
  change candidate emit k v frame = _
  simp only [candidate,ended,saved,ite_eq_left later]

def report (bits : coins) : Prop :=
    ∃ (bytes : List Bool) (s child : Submission) (v : Kind14Arguments.Arguments) (x y : HashInput (s.key z).lane.types)
      (f : FoldClaim (s.key z).lane.types) (W : (s.key z).lane.types.RunningWitness) (w : (s.key z).lane.types.FreshWitness),
      (program schedule cap attempts z A bits).run (RoK.PermQuery.answer pinned) = some bytes ∧
      Kind14Arguments.decode (A.run pinned) = some s ∧ Kind14Arguments.decode bytes = some child ∧
      Kind14Arguments.encoding.decode (A.run pinned) = some v ∧ v.check = some s ∧
      evalWithAnswerFn (answers pinned) (simulateQ (lower s.app (List.ofFn z))
        (CheckpointCheckedHistory.run (s.key z) schedule cap attempts (CheckpointClearFileProducer.producer (s.key z) (replay A v)) bits)) = some (.collision x y) ∧
      f.running = x.running ∧ f.Extracted (s.app.relation (List.ofFn z)) (.inl (W,w)) ∧ bytes = encode (s.key z) v W w ∧
      (∀ emit, (program schedule cap attempts z A bits emit).run (RoK.PermQuery.answer pinned) = some (emit (s.key z) v W w)) ∧
      (liveWitness (s.key z) W = W ∧ liveWitness (s.key z) w = w) ∧
      ((x.running.cm = y.running.cm ∧ CheckpointInnerPrefix.rowSum (s.key z) y.running W = y.running.e) ↔
        CheckpointInnerPrefix.eligible z bytes) ∧
      child.app = s.app ∧ 0 < child.steps.toNat ∧ child.steps.toNat < s.steps.toNat ∧ ¬Kind14Work.hasRun child z ∧
      (Kind14Work.falseFile (List.ofFn z) bytes ↔
        (s.key z).lane.finalCheck child.steps.toNat y.running (liveWitness (s.key z) W))

theorem emitted_from (bits : coins) (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (parsed : s.read z = some c) (depth : c.steps ≤ 64)
    (inv : HistoryChainSoundness.Invariant 64 (InitialHistoryRecord.record ⟨s.key z,c⟩))
    (absent : ¬Kind14Work.hasRun s z)
    (term : CheckpointReachedAccumulator.terminal (s.key z) (replay A v) schedule cap attempts bits) : report schedule cap attempts z A bits := by
  have orig := (Kind14Arguments.decode_iff ..).2 ⟨v,(Kind14Arguments.encoding.canonical ..).1 read,checked⟩
  let k := s.key z
  let B := replay A v
  let P := CheckpointClearFileProducer.producer k B
  have root := CheckpointInnerPrefix.original_read z A v s c read checked parsed
  have initial : HistoryChainSoundness.Invariant 64 (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k P pinned⟩) :=
    root.symm ▸ inv
  obtain ⟨count,start,finish,_⟩ := (Kind14History.read_iff s z c).mp parsed
  obtain ⟨x,y,returned,_,_,domain⟩ := term
  obtain ⟨ended,f,W,w,saved,source⟩ := CheckpointSavedOpening.captured_at k schedule cap attempts B initial bits x y returned
  have safe := reachedCounterSafe k.app (List.ofFn z) _
    ((root.symm ▸ depth : (CheckpointClearHistory.original k P pinned).steps ≤ 64).trans_lt (by decide : 64 < Params.v1Modulus))
    (CheckpointCheckedHistory.returned_from k schedule cap attempts P initial bits _ returned).2
  have later : 2 ≤ x.iteration := by
    have pos := source.1
    by_contra early
    obtain ⟨ws,hist⟩ := CheckpointReachedAccumulator.base_opening k _ x y ⟨f,W,w,source⟩ safe domain (by omega)
    rw [root] at hist
    exact absent ⟨ws,c.z0,start,hist.1.trans count.symm,hist.2.1,(congrArg List.ofFn hist.2.2).trans finish⟩
  obtain ⟨suffix,runLeft,_,opened,fit,_,pos,shorter,verify,extend⟩ :=
    CheckpointCollisionPrefix.extend_opening k B (root.symm ▸ depth) x y safe domain later f W w source
  let inp := ((k.app.relation (List.ofFn z)).read w).1
  let child := submission k inp W
  have childRead := CheckpointCollisionPrefix.decode v s child checked rfl
  have length := (congrArg Claim.steps root).trans count.symm
  have noRun : ¬Kind14Work.hasRun child z := by
    rintro ⟨prior,st,stEq,len,steps,last⟩
    change List.ofFn st = List.ofFn inp.z0 at stEq
    cases List.ofFn_injective stEq
    have hist := extend prior len steps (List.ofFn_injective last)
    rw [root] at hist
    obtain ⟨n,run,endState⟩ := hist
    apply absent
    exact ⟨_,_,start,n.trans count.symm,run,(congrArg List.ofFn endState).trans finish⟩
  have emits (emit : Encoder) : (program schedule cap attempts z A bits emit).run (RoK.PermQuery.answer pinned) = some (emit k v W w) :=
    emit_saved schedule cap attempts z A bits v s read checked x y f W w emit ended saved later
  have extent := resume_supported schedule cap attempts z A v s bits
  dsimp only at extent
  rw [resume_value schedule cap attempts z A v s bits read] at extent
  obtain ⟨left,right⟩ := extent f W w saved
  obtain ⟨_,less,inner⟩ := CheckpointInnerPrefix.restart k _ x y f W w source safe domain later
  have upper := less.le.trans (root.symm ▸ depth)
  have readInner := CheckpointInnerPrefix.read_predecessor k W w (CheckpointReplaySupport.mask_eq k W left)
    (upper.trans_lt (by decide : 64 < 2^32))
  have eligible := (CheckpointInnerPrefix.eligible_read z _ child _ childRead readInner upper).symm
  refine ⟨encode k v W w,s,child,v,x,y,f,W,w,emits encode,orig,childRead,read,checked,returned,runLeft,opened,rfl,emits,⟨CheckpointReplaySupport.mask_eq k W left,CheckpointReplaySupport.mask_eq k w right⟩,inner.trans eligible,rfl,pos,shorter.trans_eq length,noRun,?_,?_⟩
  · rintro ⟨u,r,hu,hr,passes,_⟩
    cases List.ofFn_injective hu
    cases Option.some.inj (childRead.symm.trans hr)
    exact fit.symm ▸ (verify W).mp passes
  · intro passes
    exact ⟨z,child,rfl,childRead,(verify W).mpr (fit ▸ passes),noRun⟩

attribute [local irreducible] CheckpointCheckedFiles.report CheckpointReachedAccumulator.terminal in
theorem emitted_inner (bits : coins) (ready : CheckpointInnerPrefix.ready z (A.run pinned))
    (collision : CheckpointReachedAccumulator.atDomain .accumulator (List.ofFn z)
      ((CheckpointPrimitiveReports.program schedule cap attempts z A CheckpointPrimitiveReports.hashBytes bits).run (RoK.PermQuery.answer pinned))) :
    report schedule cap attempts z A bits := by
  obtain ⟨s,c,parsed,inner,depth,accepted,absent⟩ := ready
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff ..).mp parsed
  have read := (Kind14Arguments.encoding.canonical ..).2 enc
  let k := s.key z
  have root := CheckpointInnerPrefix.original_read z A v s c read checked inner
  have inv : HistoryChainSoundness.Invariant 64 (InitialHistoryRecord.record ⟨k,c⟩) :=
    ⟨.start,Pending.good_start (S := k.lane.scheme) (R := s.app.relation (List.ofFn z))
      (ext := fun _ _ w => w) accepted depth⟩
  apply emitted_from schedule cap attempts z A bits v s read checked c inner depth inv absent
  apply (CheckpointReachedAccumulator.accumulator_iff k (replay A v) schedule cap attempts (root.symm ▸ depth) (root.symm ▸ inv) bits).mp
  simp only [CheckpointPrimitiveReports.program,RoK.OracleComp.run_map,forward_run,
    CheckpointCheckedSeeded.report,evalWithAnswerFn_bind,lift_value,CheckpointCheckedSeeded.selected,read,checked,evalWithAnswerFn_pure] at collision
  exact collision

theorem emitted (bits : coins) (bad : FalseFile z A) (collision : CheckpointReachedAccumulator.reached schedule cap attempts z A 2 bits) :
    report schedule cap attempts z A bits := by
  obtain ⟨v,s,read,checked,ok,term,_⟩ := collision
  obtain ⟨u,s',hz,hc,_,absent⟩ := bad
  cases List.ofFn_injective hz
  have orig := (Kind14Arguments.decode_iff ..).2 ⟨v,(Kind14Arguments.encoding.canonical ..).1 read,checked⟩
  cases Option.some.inj (orig.symm.trans hc)
  obtain ⟨z0,zn,p,start,finish,file,ok'⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
  let c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness := ⟨s.steps.toNat,z0,zn,p⟩
  have parsed := (Kind14History.read_iff s z c).mpr ⟨rfl,start,finish,file⟩
  have accepted : clearAccepts s.app (List.ofFn z) c := ((s.key z).lane.verifyAccepts ..).mpr ok'
  have depth := ClearVerifierDepth.accepted_steps s.app (List.ofFn z) c accepted
  exact emitted_from schedule cap attempts z A bits v s read checked c parsed depth
    (HistoryChainSoundness.initial ⟨s.key z,c⟩ depth accepted) absent term

end ProtogaLattice.Exec.IVC.CheckpointPrefixProducer
