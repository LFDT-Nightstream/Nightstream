import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Root

/-! # Accumulator digest collisions with a target computed by the seeded fold verifier -/

namespace ProtogaLattice.Exec.IVC.CheckpointTargetCollision
open Math Protocols Protocols.IVC LaneCost AdaptiveFoldGame CheckpointHistoryReplay CheckpointPermutation
  CheckpointBlockWork CheckpointSavedOpening CheckpointReachedAccumulator HistoryChainSoundness OracleComp OracleSpec
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "pinned" => CheckpointDeployedWorld.world

def Wins (r : FoldClaim k.lane.types) : Prop :=
  (k.app.relation seed).running (r.folds+1) r.folded r.witness ∧
  ∃ V, k.lane.scheme.verify k.lane.scheme.key r.folds r.running r.fresh r.proof = some V ∧
    r.folded ≠ V ∧ Circuit.laneAccDigest 2 Params.v1.words r.folded = Circuit.laneAccDigest 2 Params.v1.words V

def ofSaved (a : Saved k) : FoldClaim k.lane.types :=
  let i := ((k.app.relation seed).read a.2.2).1
  ⟨i.iteration-1,i.running,i.fresh,i.proof,a.1.running,a.2.1⟩

variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (history : CheckpointCheckedSeeded.Coins limits tries)
local notation "P" => CheckpointClearFileProducer.producer k B
local notation "root" => CheckpointClearHistory.original k P pinned

noncomputable def reporter := (fun fr => fr.2.map (ofSaved k)) <$> run k limits caps tries P history

theorem calls (S : ℕ) (budget : MixedBound B S) :
    MixedBound (reporter k B limits caps tries history) (S + ∑ j ∈ Finset.range 64, tries j * caps j) :=
  (CheckpointVerifierBudget.mapBudget ..).2 (CheckpointSavedOpening.calls k limits caps tries P history S
    (CheckpointClearFileProducer.budget k B S budget))

theorem saved_wins (claim : Claim k.lane.types k.lane.types.RunningWitness)
    (x y : HashInput k.lane.types) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (src : fromOpening k claim x y f W w)
    (safe : counterSafe (.done (.collision x y)))
    (valid : (Extraction.collision x y).Valid k.lane.scheme (k.app.relation seed) claim)
    (domain : (spongePair k.lane x y).domain = .accumulator) (late : 2 ≤ x.iteration) :
    Wins k (ofSaved k (f,W,w)) := by
  have win := spongePair_wins k.lane rfl rfl rfl rfl x y safe.1 safe.2 valid.1 valid.2
  have states : k.lane.stateElems x = k.lane.stateElems y := by
    by_contra no
    rw [spongePair,ite_eq_right no] at domain
    cases domain
  rw [spongePair,ite_eq_left states] at win
  have ne : x.running ≠ y.running := fun eq => win.1 (congrArg (Circuit.laneAccElems 2) eq)
  have eq : Circuit.laneAccDigest 2 Params.v1.words x.running = Circuit.laneAccDigest 2 Params.v1.words y.running := win.2
  have pos := (CheckpointInnerPrefix.restart k claim x y f W w src safe domain late).1
  obtain ⟨keys,counts,_,_,_⟩ := k.lane.stateElems_eq safe.1 safe.2 states
  let io := (k.app.relation seed).read w
  have next := src.2.2.2.2.2.2.2.2.1
  rw [next] at keys counts ne eq
  change x.key = io.1.key at keys
  change x.iteration = io.1.iteration+1 at counts
  have key := keys.symm.trans src.2.2.1
  have fold := src.2.2.2.2.2.1
  change 0 < io.1.iteration at pos
  have index : io.1.iteration-1+1 = f.folds := by omega
  have opened := src.2.2.2.2.2.2.2.1
  have tr := (ReachableTerminal.circuit k.app seed f.fresh w opened.2).1
  change k.lane.scheme.Transition io.1 io.2 at tr
  obtain ⟨base,_,_⟩ | ⟨_,_,verify⟩ := tr.2.2.2
  · exact (pos.ne' base).elim
  rw [key] at verify
  refine ⟨?_,io.2.runningNext,verify,?_,?_⟩
  · change (k.app.relation seed).running (io.1.iteration-1+1) f.running W
    rw [index]
    exact opened.1
  · rw [src.2.2.2.2.1] at ne
    exact ne
  · rw [src.2.2.2.2.1] at eq
    exact eq

theorem reached_from (depth : (root).steps ≤ 64) (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (hit : terminal k B limits caps tries history)
    (later : ∀ x y, evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k limits caps tries P history)) = some (.collision x y) → 2 ≤ x.iteration) :
    ∃ r, evalWithAnswerFn (mixedAnswers (Duplex.oracle ⟨pinned⟩ (tag k.app seed)) pinned)
      (reporter k B limits caps tries history) = some r ∧ Wins k r := by
  obtain ⟨x,y,out,path,valid,domain⟩ := hit
  have safe := reachedCounterSafe k.app seed _ (depth.trans_lt (by decide : 64 < Params.v1Modulus)) path
  obtain ⟨f,W,w,saved,src⟩ := CheckpointSavedOpening.captured k limits caps tries B inv history x y out
  have late := later x y out
  refine ⟨ofSaved k (f,W,w),?_,saved_wins k root x y f W w src safe valid domain late⟩
  simp only [reporter,evalWithAnswerFn_map,saved,Option.map_some]

theorem reached (accepted : clearAccepts k.app seed root) (hit : terminal k B limits caps tries history)
    (later : ∀ x y, evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k limits caps tries P history)) = some (.collision x y) → 2 ≤ x.iteration) :
    ∃ r, evalWithAnswerFn (mixedAnswers (Duplex.oracle ⟨pinned⟩ (tag k.app seed)) pinned)
      (reporter k B limits caps tries history) = some r ∧ Wins k r := by
  have depth := ClearVerifierDepth.accepted_steps k.app seed _ accepted
  exact reached_from k B limits caps tries history depth (HistoryChainSoundness.initial ⟨k,_⟩ depth accepted) hit later

open Kind14History CheckpointChosenApplication CheckpointBlockExposure CheckpointPrimitiveReports

def wins (z : Seed) (bits : List Bool) : Prop :=
  ∃ (header tail : List Bool) (v : Kind14Arguments.Arguments) (s : Kind14History.Submission) (r : FoldClaim (s.key z).lane.types),
    StageProjection.unframe bits = some (header,tail) ∧ Kind14Arguments.encoding.decode header = some v ∧
    v.check = some s ∧ (CanonicalStageWire.foldClaim s.app (List.ofFn z)).decode tail = some r ∧ Wins (s.key z) r

variable (z : Seed) (attack : Raw)

noncomputable def selectReport (bytes : List Bool) : OracleComp PermSpec (List Bool) := do
  let some v := Kind14Arguments.encoding.decode bytes | return []
  let some s := v.check | return []
  let encode := fun r => FoldProjectionMachine.frame bytes ((CanonicalStageWire.foldClaim s.app (List.ofFn z)).encode r)
  (fun out => (out.map encode).getD []) <$> simulateQ (lower s.app (List.ofFn z))
    (reporter (s.key z) (replay attack v) limits caps tries history)

noncomputable def program := CheckpointPermutation.lift attack >>= fun bytes => selectReport limits caps tries history z attack bytes

attribute [local irreducible] reporter in
theorem program_calls (S : ℕ) (budget : attack.QueryBound S) :
    (forward (program limits caps tries history z attack)).QueryBound (S + (S + ∑ j ∈ Finset.range 64, tries j * caps j)) := by
  rw [program,forward_bind,forward_lift]
  apply RoK.OracleComp.QueryBound.bind (budget.mapQuery _) (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro bytes _
  unfold selectReport
  split
  next v _ =>
    split
    next s _ =>
      rw [CheckpointBlockWork.forward_map]
      exact (mixed_bound s.app (List.ofFn z) _ _ (calls (s.key z) (replay attack v) limits caps tries history S (replay_bound attack v S budget))).map
    next => exact .pure _ _
  next => exact .pure _ _

noncomputable def rate : ℝ := 𝔼 h : CheckpointCheckedSeeded.Coins limits tries,
  if wins z (evalWithAnswerFn (answers pinned) (program limits caps tries h z attack)) then 1 else 0

def acceptedHeader (z : Seed) (header out : List Bool) : Prop :=
  ∃ tail s, StageProjection.unframe out = some (header,tail) ∧
    Kind14Arguments.decode header = some s ∧
    Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()

theorem reached_report (h : CheckpointCheckedSeeded.Coins limits tries)
    (event : CheckpointReachedAccumulator.reached limits caps tries z attack 2 h) :
    let out := evalWithAnswerFn (answers pinned) (program limits caps tries h z attack)
    wins z out ∧ acceptedHeader z (attack.run pinned) out := by
  dsimp only
  obtain ⟨v,s,read,checked,ok,term,later⟩ := event
  let key := s.key z
  let src := replay attack v
  obtain ⟨_,valid⟩ := submission_value z attack v s read checked ok
  have accepted := (CheckpointClearFileProducer.original_claim key src).symm ▸ CheckpointClearFileProducer.accepted key _ valid
  obtain ⟨r,found,win⟩ := reached key src limits caps tries h accepted term later
  rw [program,evalWithAnswerFn_bind,lift_value]
  simp only [selectReport,read,checked,evalWithAnswerFn_map]
  rw [(mixed s.app (List.ofFn z) pinned _).1]
  erw [found]
  refine ⟨?_,_,s,StageProjection.unframe_frame ..,?_,ok⟩
  · exact ⟨attack.run pinned,_,v,s,r,StageProjection.unframe_frame ..,read,checked,
      ((CanonicalStageWire.foldClaim s.app (List.ofFn z)).canonical ..).2 rfl,win⟩
  · exact (Kind14Arguments.decode_iff ..).2 ⟨v,(Kind14Arguments.encoding.canonical ..).1 read,checked⟩

theorem frequency_le : frequency limits caps tries z attack 2 ≤ rate limits caps tries z attack := by
  apply Finset.expect_le_expect
  intro h _
  split
  next event =>
    rw [ite_eq_left (reached_report limits caps tries z attack h event).1]
  next => split <;> norm_num

theorem seeded {Tape : Type} [Fintype Tape] (family : Seed → Tape → Raw) :
    (𝔼 z : Seed, 𝔼 t : Tape, if FalseFile z (family z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Seed, 𝔼 t : Tape, CheckpointCheckedSeeded.replayLoss z limits caps tries (family z t)) +
      (𝔼 z : Seed, 𝔼 t : Tape, chance limits caps tries z (family z t) hashBytes (atDomain .state)) +
      (𝔼 z : Seed, 𝔼 t : Tape, rate limits caps tries z (family z t)) +
      𝔼 z : Seed, 𝔼 t : Tape, chance limits caps tries z (family z t) vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS) := by
  apply (CheckpointReachedAccumulator.seeded limits caps tries family).trans
  apply add_le_add_left
  apply add_le_add_right
  exact Finset.expect_le_expect fun z _ => Finset.expect_le_expect fun t _ => frequency_le limits caps tries z (family z t)

end ProtogaLattice.Exec.IVC.CheckpointTargetCollision
