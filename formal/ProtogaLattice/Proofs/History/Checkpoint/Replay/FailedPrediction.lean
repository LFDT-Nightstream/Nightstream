import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Prediction

/-! # Predicting an unread final challenge on a reached predecessor row failure -/

namespace ProtogaLattice.Exec.IVC.CheckpointFailedPrediction
open Protocols.IVC AdaptiveFoldGame LaneCost CheckpointPermutation CheckpointHistoryReplay HistoryChainSoundness
  CheckpointSavedPrediction CheckpointBlockWork CheckpointFinalBlock CheckpointSavedPair CheckpointPrefixProjection
  CheckpointEmbeddedSite CheckpointBlockMatch HistoryAdaptiveFork.ChosenFile OracleComp OracleSpec
open scoped Classical BigOperators
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "pinned" => CheckpointDeployedWorld.world
attribute [local instance] Circuit.fact_nonSquare_v1

def failed (x y : HashInput k.lane.types) (saved : CheckpointSavedOpening.Saved k) : Prop :=
  let io := (k.app.relation seed).read saved.2.2
  (x.key = y.key ∧ x.iteration = y.iteration) ∧ 0 < io.1.iteration ∧
    saved.1.running.cm = io.2.runningNext.cm ∧ io.1.fresh.1 ≠ 0 ∧
    CheckpointInnerPrefix.rowSum k io.2.runningNext saved.2.1 ≠ io.2.runningNext.e

noncomputable def report (frame : CheckpointSavedOpening.Frame k) : Option (Submission k.app seed) :=
  match frame.1.2,frame.2 with
  | .done (.collision x y), some saved =>
    if failed k x y saved then some (CheckpointSavedSite.submission k saved) else none
  | _,_ => none

variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ)
local notation "P" => CheckpointClearFileProducer.producer k B
local notation "root" => CheckpointClearHistory.original k P pinned
variable (bits : CheckpointCheckedSeeded.Coins limits tries)
noncomputable def producer := report k <$> CheckpointSavedOpening.run k limits caps tries P bits
local notation "A" => producer k B limits caps tries bits

theorem cost (S : ℕ) (bound : MixedBound B S) :
    (game k A).QueryBound (S + ∑ j ∈ Finset.range 64, tries j * caps j +
      CheckpointVerifierBudget.rowCost k.app seed + 1) :=
  game_cost k A _ ((CheckpointVerifierBudget.mapBudget ..).2
    (CheckpointSavedOpening.calls k limits caps tries P bits S (CheckpointClearFileProducer.budget k B S bound)))

noncomputable def frame := evalWithAnswerFn (mixedAnswers (Duplex.oracle ⟨pinned⟩ (tag k.app seed)) pinned)
  (CheckpointSavedOpening.run k limits caps tries P bits)

def repeated : Prop :=
  ∃ r, (raw k A).run pinned = some r ∧
    finalInput k.app seed r.1 pinned ∈ (prefixLog k.app seed r.1 pinned (raw k A)).map Prod.fst

def originalFailure : Prop :=
  ∃ x y : HashInput k.lane.types,
    evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k limits caps tries P bits)) = some (.collision x y) ∧
    (report k (frame k B limits caps tries bits)).isSome

theorem reached_checked (x y : HashInput k.lane.types)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (hit : evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k limits caps tries P bits)) = some (.collision x y)) :
    ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
      CheckpointReachedAccumulator.fromOpening k root x y f W w ∧
      (frame k B limits caps tries bits).2 = some (f,W,w) ∧
      (failed k x y (f,W,w) →
        let r := CheckpointSavedSite.submission k (f,W,w)
        (raw k A).run pinned = some r ∧ r.1.folds < 64 ∧ predicts k r (finalWords (pinned (finalInput k.app seed r.1 pinned)))) := by
  obtain ⟨ended,f,W,w,saved,src⟩ := CheckpointSavedOpening.captured_at k limits caps tries B inv bits x y hit
  refine ⟨f,W,w,src,saved,fun bad => ?_⟩
  have returned : (raw k A).run pinned = some (CheckpointSavedSite.submission k (f,W,w)) := by
    rw [raw_value,(mixed k.app seed pinned _).1,producer,evalWithAnswerFn_map]
    simp only [report,ended,saved,ite_eq_left bad]
  obtain ⟨keys,counts⟩ := bad.1
  rw [src.2.2.2.2.2.2.2.2.1] at keys counts
  let i := ((k.app.relation seed).read w).1
  change x.key = i.key at keys
  change x.iteration = i.iteration + 1 at counts
  have small : x.iteration ≤ 64 := src.2.1.trans depth
  let r := CheckpointSavedSite.submission k (f,W,w)
  let addr := finalInput k.app seed r.1 pinned
  refine ⟨returned,show i.iteration-1 < 64 by omega,?_⟩
  refine ⟨bad.2.2.2.1,?_⟩
  let h := (absorbProgram (tag k.app seed) (beforeF k.app seed r.1) (RqC.encodeVec i.proof.F)).trace pinned
  have site : atSite k h addr i pinned :=
    ⟨keys.symm.trans src.2.2.1,show i.iteration-1 < 64 by omega,rfl,fun _ mem => mem⟩
  change Bounded k.app seed (embeddedFile k i) (leaf k (finalWords (pinned (finalInput k.app seed (embeddedFile k i) pinned))) W)
  rw [←original_leaf k i W h site]
  exact CheckpointSavedLine.bounded k f W w src.2.2.2.2.2.2.2.1 bad.2.1 bad.2.2.1

theorem reached (x y : HashInput k.lane.types)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (hit : evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k limits caps tries P bits)) = some (.collision x y)) :
    ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
      CheckpointReachedAccumulator.fromOpening k root x y f W w ∧
      (frame k B limits caps tries bits).2 = some (f,W,w) ∧
      (failed k x y (f,W,w) →
        repeated k B limits caps tries bits ∨ win k A pinned = 1) := by
  obtain ⟨f,W,w,src,saved,checked⟩ := reached_checked k B limits caps tries bits x y inv depth hit
  refine ⟨f,W,w,src,saved,fun bad => ?_⟩
  obtain ⟨returned,_,good⟩ := checked bad
  let r := CheckpointSavedSite.submission k (f,W,w)
  by_cases seen : finalInput k.app seed r.1 pinned ∈ (prefixLog k.app seed r.1 pinned (raw k A)).map Prod.fst
  · exact Or.inl ⟨r,returned,seen⟩
  · exact Or.inr ((returned_value k A pinned r returned).trans (ite_eq_left ⟨seen,good⟩))

theorem covered (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (bad : originalFailure k B limits caps tries bits) :
    repeated k B limits caps tries bits ∨ win k A pinned = 1 := by
  obtain ⟨x,y,hit,gate⟩ := bad
  obtain ⟨f,W,w,_,saved,cover⟩ := reached k B limits caps tries bits x y inv depth hit
  have ended := (CheckpointSavedOpening.captured_at k limits caps tries B inv bits x y hit).1
  change (frame k B limits caps tries bits).1.2 = _ at ended
  apply cover
  by_contra no
  simp only [report,ended,saved,ite_eq_right no,Option.isSome_none,Bool.false_eq_true] at gate

theorem restart_failure (x y : HashInput k.lane.types)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (hit : evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k limits caps tries P bits)) = some (.collision x y))
    (domain : (spongePair k.lane x y).domain = .accumulator) (later : 2 ≤ x.iteration) :
    ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
      let i := ((k.app.relation seed).read w).1
      CheckpointReachedAccumulator.fromOpening k root x y f W w ∧
      (frame k B limits caps tries bits).2 = some (f,W,w) ∧
      (¬k.lane.scheme.Accepts (k.app.relation seed).running (CheckpointInnerPrefix.predecessor k W w) →
        x.running.cm ≠ y.running.cm ∨ i.fresh.1 = 0 ∨
        originalFailure k B limits caps tries bits) := by
  obtain ⟨f,W,w,src,saved,_⟩ := reached_checked k B limits caps tries bits x y inv depth hit
  refine ⟨f,W,w,src,saved,fun reject => ?_⟩
  by_cases same : x.running.cm = y.running.cm
  swap
  · exact Or.inl same
  apply Or.inr
  let io := (k.app.relation seed).read w
  by_cases zero : io.1.fresh.1 = 0
  · exact Or.inl zero
  apply Or.inr
  have safe := reachedCounterSafe k.app seed _ (depth.trans_lt (by decide : 64 < Params.v1Modulus))
    (CheckpointCheckedHistory.returned_from k limits caps tries P inv bits _ hit).2
  obtain ⟨positive,_,restart⟩ := CheckpointInnerPrefix.restart k root x y f W w src safe domain later
  have row : CheckpointInnerPrefix.rowSum k y.running W ≠ y.running.e := fun eqn => reject (restart.mp ⟨same,eqn⟩)
  have states : k.lane.stateElems x = k.lane.stateElems y := by
    by_contra ne
    rw [spongePair,ite_eq_right ne] at domain
    cases domain
  obtain ⟨keys,counts,_,_,_⟩ := k.lane.stateElems_eq safe.1 safe.2 states
  have next : y = io.1.next io.2 := src.2.2.2.2.2.2.2.2.1
  have right := congrArg (fun h : HashInput k.lane.types => h.running) next
  change y.running = io.2.runningNext at right
  rw [right,src.2.2.2.2.1] at same
  rw [right] at row
  have bad : failed k x y (f,W,w) := ⟨⟨keys,counts⟩,positive,same,zero,row⟩
  have ended := (CheckpointSavedOpening.captured_at k limits caps tries B inv bits x y hit).1
  change (frame k B limits caps tries bits).1.2 = _ at ended
  exact ⟨x,y,hit,by simp only [report,ended,saved,ite_eq_left bad,Option.isSome_some]⟩

theorem rejected_restart (x y : HashInput k.lane.types)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (hit : evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k limits caps tries P bits)) = some (.collision x y))
    (domain : (spongePair k.lane x y).domain = .accumulator) (later : 2 ≤ x.iteration) :
    ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
      let i := ((k.app.relation seed).read w).1
      CheckpointReachedAccumulator.fromOpening k root x y f W w ∧
      (frame k B limits caps tries bits).2 = some (f,W,w) ∧
      (¬k.lane.scheme.Accepts (k.app.relation seed).running (CheckpointInnerPrefix.predecessor k W w) →
        x.running.cm ≠ y.running.cm ∨ i.fresh.1 = 0 ∨
        repeated k B limits caps tries bits ∨ win k A pinned = 1) := by
  obtain ⟨f,W,w,src,saved,loss⟩ := restart_failure k B limits caps tries bits x y inv depth hit domain later
  exact ⟨f,W,w,src,saved,fun reject => (loss reject).imp_right fun h =>
    h.imp_right (covered k B limits caps tries bits inv depth)⟩

private theorem returned_report :
    (raw k A).run pinned = report k (frame k B limits caps tries bits) := by
  rw [raw_value,(mixed k.app seed pinned _).1,producer,evalWithAnswerFn_map]
  rfl

private theorem failure_of_return (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩))
    (r : Submission k.app seed) (returned : (raw k A).run pinned = some r) :
    originalFailure k B limits caps tries bits := by
  rw [returned_report] at returned
  let v := frame k B limits caps tries bits
  have ended : ∃ x y, v.1.2 = .done (.collision x y) := by
    change report k v = some r at returned
    unfold report at returned
    split at returned
    next x y saved last _ => exact ⟨x,y,last⟩
    next => contradiction
  obtain ⟨x,y,last⟩ := ended
  have state := (CheckpointSavedOpening.result k limits caps tries P inv bits).1
  refine ⟨x,y,?_,Option.isSome_iff_exists.mpr ⟨r,returned⟩⟩
  rw [CheckpointCheckedHistory.run_value,←state]
  change CheckpointCheckedHistory.result v.1.2 = _
  rw [last]
  rfl

theorem checked_short (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (r : Submission k.app seed) (returned : (raw k A).run pinned = some r) :
    r.1.folds < 64 ∧ predicts k r (finalWords (pinned (finalInput k.app seed r.1 pinned))) ∧
      (Math.negaNorm Params.v1Modulus 64).vecNorm (fun j => (r.2 j).toRq) ≤ v1LaneGamma (r.1.folds+1) := by
  obtain ⟨x,y,hit,gate⟩ := failure_of_return k B limits caps tries bits inv r returned
  obtain ⟨f,W,w,src,saved,checked⟩ := reached_checked k B limits caps tries bits x y inv depth hit
  have ended := (CheckpointSavedOpening.captured_at k limits caps tries B inv bits x y hit).1
  change (frame k B limits caps tries bits).1.2 = _ at ended
  have bad : failed k x y (f,W,w) := by
    by_contra no
    simp only [report,ended,saved,ite_eq_right no,Option.isSome_none,Bool.false_eq_true] at gate
  obtain ⟨sent,small,good⟩ := checked bad
  cases Option.some.inj (sent.symm.trans returned)
  refine ⟨small,good,?_⟩
  let i := ((k.app.relation seed).read w).1
  have counts := bad.1.2
  rw [src.2.2.2.2.2.2.2.2.1] at counts
  change x.iteration = i.iteration+1 at counts
  have folds := src.2.2.2.2.2.1
  have pos : 0 < i.iteration := bad.2.1
  have eq : i.iteration - 1 + 1 = f.folds := by omega
  change _ ≤ v1LaneGamma (i.iteration - 1 + 1)
  rw [eq]
  exact ((laneDecide_iff k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key _ _ _).mp
    src.2.2.2.2.2.2.2.1.1).2.1

theorem checked_return (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (r : Submission k.app seed) (returned : (raw k A).run pinned = some r) :
    r.1.folds < 64 ∧ predicts k r (finalWords (pinned (finalInput k.app seed r.1 pinned))) := by
  have ready := checked_short k B limits caps tries bits inv depth r returned
  exact ⟨ready.1,ready.2.1⟩

theorem partition (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64) :
    (if originalFailure k B limits caps tries bits then (1:ℝ) else 0) =
    (if repeated k B limits caps tries bits then 1 else 0) + win k A pinned := by
  cases returned : (raw k A).run pinned with
  | none =>
    have no : ¬originalFailure k B limits caps tries bits := by
      rintro ⟨x,y,hit,gate⟩
      rw [←returned_report,returned] at gate
      cases gate
    have miss : ¬repeated k B limits caps tries bits := by
      rintro ⟨r,seen,_⟩
      rw [returned] at seen
      cases seen
    simp only [ite_eq_right no,ite_eq_right miss,missing_value k A pinned returned,add_zero]
  | some r =>
    have bad := failure_of_return k B limits caps tries bits inv r returned
    rw [ite_eq_left bad]
    by_cases seen : repeated k B limits caps tries bits
    · obtain ⟨u,hu,used⟩ := seen
      cases Option.some.inj (returned.symm.trans hu)
      rw [ite_eq_left (show repeated k B limits caps tries bits from ⟨r,returned,used⟩),returned_value k A pinned r returned,
        ite_eq_right (fun fresh => fresh.1 used),add_zero]
    · rw [ite_eq_right seen,zero_add,(covered k B limits caps tries bits inv depth bad).resolve_left seen]

open Finset Fintype CheckpointVerifierBudget

theorem loss (S : ℕ) (budget : MixedBound B S)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64) :
    let n := S + ∑ j ∈ Finset.range 64, tries j * caps j
    let N := n + rowCost k.app seed
    let realWin := 𝔼 b, win k (producer k B limits caps tries b) pinned
    let idealWin := 𝔼 b, 𝔼 p : Equiv.Perm Block, win k (producer k B limits caps tries b) p
    N < Params.v1Modulus^16 →
      (𝔼 b, if originalFailure k B limits caps tries b then (1:ℝ) else 0) ≤
        (𝔼 b, if repeated k B limits caps tries b then (1:ℝ) else 0) + (realWin - idealWin) +
        ((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-N : ℕ)) := by
  intro n N realWin idealWin room
  have concrete : (𝔼 b, if originalFailure k B limits caps tries b then (1:ℝ) else 0) =
      (𝔼 b, if repeated k B limits caps tries b then (1:ℝ) else 0) + realWin := by
    simp_rw [partition k B limits caps tries _ inv depth]
    exact expect_add_distrib ..
  have ideal : idealWin ≤ _ := (expect_le_expect (fun b (_ : b ∈ (Finset.univ : Finset (CheckpointCheckedSeeded.Coins limits tries))) =>
    ideal_win k (producer k B limits caps tries b) n
      ((mapBudget ..).2 (CheckpointSavedOpening.calls k limits caps tries P b S
        (CheckpointClearFileProducer.budget k B S budget))) room)).trans_eq (Fintype.expect_const _)
  linarith

end ProtogaLattice.Exec.IVC.CheckpointFailedPrediction
