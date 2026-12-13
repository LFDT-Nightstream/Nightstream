import ProtogaLattice.Proofs.History.Checkpoint.Replay.CachedReports
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Sites

/-! # Cached reports bound to the original seeded clear-file submission -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Cached
open Protocols.IVC Kind14History CheckpointChosenApplication CheckpointReachedAccumulator
  CheckpointReplayCache CheckpointHistoryReplay CheckpointBlockWork CheckpointReachedPair
  CheckpointTargetCollision CheckpointPairOracle
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

variable (Q L : ℕ) (z : Seed) (raw : Raw)
abbrev Coins := BatchTape single 64

def calls (br : Branch) : ℕ := Q + (448 * L + br.extra)

open CheckpointPermutation LaneCost OracleComp CheckpointBlockExposure

noncomputable def initialState (k : KeyInput) (v : Kind14Arguments.Arguments) (header : List Bool) : State k :=
  (InitialHistoryRecord.record ⟨k,CheckpointClearFileProducer.claim k (project v header)⟩).2

theorem initial_log (k : KeyInput) (v : Kind14Arguments.Arguments) (p : CheckpointBlockChosen.World) :
    let P := CheckpointClearFileProducer.producer k (replay raw v)
    let a := initialCalls k (CheckpointClearHistory.start k P)
    (a.run p, a.trace p) = (initialState k v (raw.run p), raw.trace p) := by
  dsimp only
  have start := CheckpointClearHistory.start_value k
    (CheckpointClearFileProducer.producer k (replay raw v)) p
  refine Prod.ext ?_ ?_
  · simp only [initial_value]
    have same := eq_of_heq (Sigma.mk.inj start).2
    apply same.trans
    unfold CheckpointClearHistory.original CheckpointClearFileProducer.producer replay
    rw [evalWithAnswerFn_map,evalWithAnswerFn_map,evalWithAnswerFn_simulateQ]
    change (InitialHistoryRecord.record ⟨k,CheckpointClearFileProducer.claim k
      (project v (evalWithAnswerFn (answers p) (CheckpointPermutation.lift raw)))⟩).2 = _
    rw [lift_value]
    rfl
  · change (initialCalls k _).trace p = _
    unfold initialCalls CheckpointClearHistory.start CheckpointClearFileProducer.producer replay
    erw [simulateQ_map,CheckpointBlockWork.forward_map,simulateQ_map,CheckpointBlockWork.forward_map,simulateQ_map,CheckpointBlockWork.forward_map]
    erw [CheckpointPairOracle.lower,RoK.OracleComp.trace_mapQuery,RoK.OracleComp.trace_map,
      RoK.OracleComp.trace_map,RoK.OracleComp.trace_map,← RoK.OracleComp.trace_mapQuery]
    change (CheckpointPairOracle.lower (forward (simulateQ (CheckpointPermutation.lower k.app
      (List.ofFn k.seed)) (CheckpointReachedPath.embed raw)))).trace p = _
    rw [embedded]

noncomputable def selected (bits : Coins) (br : Branch) (input : List Bool × List (Block × Block)) :
    Calls (List Bool) :=
  match Kind14Arguments.encoding.decode input.1 with
  | none => .pure []
  | some v =>
    match v.check with
    | none => .pure []
    | some s =>
      let k := s.key z
      let P := CheckpointClearFileProducer.producer k (replay raw v)
      let start := CheckpointClearHistory.start k P
      (collect k single L 64 start bits (initialState k v input.1,none) input.2).bind
        fun fr => render k input.1 fr br

noncomputable def program (bits : Coins) (br : Branch) : Calls (List Bool) :=
  (CheckpointReplayCache.record raw).bind (selected L z raw bits br)

theorem program_calls (bits : Coins) (br : Branch) (h : raw.QueryBound Q) :
    (program L z raw bits br).QueryBound (calls Q L br) := by
  apply (record_bound h).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro input _
  unfold selected
  split
  · exact .pure _ _
  next v _ =>
    split
    · exact .pure _ _
    next s _ =>
      rw [show 448 * L = 64 * (7*L) by ring]
      apply (collect_bound ..).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
      exact fun _ _ => render_bound ..

theorem program_value (bits : Coins) (br : Branch) (p : CheckpointBlockChosen.World)
    (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (raw.run p) = some v) (checked : v.check = some s) :
    let k := s.key z
    let P := CheckpointClearFileProducer.producer k (replay raw v)
    (program L z raw bits br).run p =
      (CheckpointReplayCache.report k P single L bits (raw.run p) br).run p := by
  simp only [program,RoK.OracleComp.run_bind,(CheckpointReplayCache.recorded p _).1,selected,read,checked,
    CheckpointReplayCache.report,capture]
  have h := initial_log raw (s.key z) v p
  dsimp only at h
  have hv := congrArg Prod.fst h
  have ht := congrArg Prod.snd h
  dsimp only at hv ht
  erw [hv,ht]

noncomputable def fileLoss (header : List Bool) : ℝ := Id.run do
  let some v := Kind14Arguments.encoding.decode header | return 0
  let some s := v.check | return 0
  let k := s.key z
  let P := CheckpointClearFileProducer.producer k (replay raw v)
  return cachedExcess k single L 64 (CheckpointClearHistory.start k P)

def boundTarget (out : List Bool) : Prop :=
  wins z out ∧ acceptedHeader z (raw.run pinned) out

theorem target (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (raw.run pinned) = some v) (checked : v.check = some s)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ())
    (out : List Bool) (hit : ReportsTarget (s.key z) (raw.run pinned) out) :
    boundTarget z raw out := by
  obtain ⟨r,rfl,win⟩ := hit
  refine ⟨⟨_,_,v,s,r,StageProjection.unframe_frame ..,read,checked,
    ((CanonicalStageWire.foldClaim s.app (List.ofFn z)).canonical ..).2 rfl,win⟩,
    _,s,StageProjection.unframe_frame ..,?_,ok⟩
  exact (Kind14Arguments.decode_iff ..).2 ⟨v,(Kind14Arguments.encoding.canonical ..).1 read,checked⟩

noncomputable def output (bits : Coins) (br : Branch) := (program L z raw bits br).run pinned

theorem false_outcome (h : raw.QueryBound Q) (bad : FalseFile z raw) :
    ∃ (v : Kind14Arguments.Arguments) (s : Submission),
      Kind14Arguments.encoding.decode (raw.run pinned) = some v ∧ v.check = some s ∧
      let k := s.key z
      let P := CheckpointClearFileProducer.producer k (replay raw v)
      clearAccepts k.app (List.ofFn k.seed) (CheckpointClearHistory.original k P pinned) ∧
      ∀ bits : Coins,
        (CheckpointCheckedStage.fileOf k (stateAt k
          (drive k single L 64 (CheckpointClearHistory.start k P) bits) pinned).2).isSome ∨
        stateTest z (output L z raw bits .state) ∨
        boundTarget z raw (output L z raw bits .accumulator) ∨
        kernelTest z (output L z raw bits .kernel) := by
  obtain ⟨_,s,hz,decoded,ok,absent⟩ := bad
  cases List.ofFn_injective hz
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
  have read := (Kind14Arguments.encoding.canonical _ v).2 enc
  let k := s.key z
  let B := replay raw v
  let P := CheckpointClearFileProducer.producer k B
  obtain ⟨same,valid⟩ := submission_value z raw v s read checked ok
  have root := CheckpointClearFileProducer.original_claim k B
  have accepted := root.symm ▸ CheckpointClearFileProducer.accepted k _ valid
  refine ⟨v,s,read,checked,accepted,?_⟩
  intro bits
  have none : ∀ ws, ¬(Extraction.history ws).Valid k.lane.scheme (k.app.relation (List.ofFn k.seed))
      (CheckpointClearHistory.original k P pinned) := by
    rw [root]
    have noRun : ¬hasRun (CheckpointClearFileProducer.submission k.app
        (CheckpointClearFileProducer.original k B)) z := same.symm ▸ absent
    rintro ws ⟨len,steps,last⟩
    obtain ⟨count,start,finish⟩ := CheckpointClearFileProducer.endpoints k _ valid
    exact noRun ⟨ws,_,start,len.trans count,steps,(congrArg List.ofFn last).trans finish⟩
  have budget := CheckpointClearFileProducer.budget k _ Q (replay_bound raw v Q h)
  have cases' := outcome k P single L bits (raw.run pinned) Q budget accepted none
  simp only [output,program_value L z raw bits _ pinned v s read checked]
  exact cases'.imp_right (fun rest => rest.imp_right
    (fun two => two.imp_left (target z raw v s read checked ok _)))

open Finset Fintype
def test : Branch → Test
  | .state => stateTest
  | .accumulator => accumulatorTest
  | .kernel => kernelTest

noncomputable def rate (br : Branch) : ℝ :=
  𝔼 bits : Coins, if test br z (output L z raw bits br) then (1:ℝ) else 0

noncomputable def excess : ℝ := if FalseFile z raw then fileLoss L z raw (raw.run pinned) else 0

theorem rate_nonneg (br : Branch) : 0 ≤ rate L z raw br :=
  expect_nonneg fun _ _ => by split <;> norm_num

attribute [local irreducible] output drive
theorem file_bound (h : raw.QueryBound Q) :
    (3/5:ℝ) * (if FalseFile z raw then 1 else 0) ≤ excess L z raw + rate L z raw .state +
      rate L z raw .accumulator + rate L z raw .kernel := by
  unfold excess
  by_cases bad : FalseFile z raw
  swap
  · rw [ite_eq_right bad,ite_eq_right bad,mul_zero]
    exact add_nonneg (add_nonneg (add_nonneg le_rfl (rate_nonneg ..)) (rate_nonneg ..)) (rate_nonneg ..)
  obtain ⟨v,s,read,checked,accepted,cases'⟩ := false_outcome Q L z raw h bad
  let k := s.key z
  let P := CheckpointClearFileProducer.producer k (replay raw v)
  let start := CheckpointClearHistory.start k P
  have split : 1 ≤ pendingRate k single L 64 start + rate L z raw .state +
      rate L z raw .accumulator + rate L z raw .kernel := by
    unfold pendingRate rate
    rw [←expect_add_distrib,←expect_add_distrib,←expect_add_distrib,←Fintype.expect_const (ι := Coins) (1:ℝ)]
    apply expect_le_expect
    intro bits _
    simp only [Fintype.expect_const]
    rcases cases' bits with pending | state | acc | kernel
    · rw [ite_eq_left pending]
      split <;> split <;> split <;> norm_num
    · rw [ite_eq_left (show test .state z (output L z raw bits .state) from state)]
      split <;> split <;> split <;> norm_num
    · have win : test .accumulator z (output L z raw bits .accumulator) := ⟨acc.1,_,acc.2⟩
      rw [ite_eq_left win]
      split <;> split <;> split <;> norm_num
    · rw [ite_eq_left (show test .kernel z (output L z raw bits .kernel) from kernel)]
      split <;> split <;> split <;> norm_num
  have miss : pendingRate k single L 64 start ≤ 2/5 + fileLoss L z raw (raw.run pinned) := by
    simp only [fileLoss,read,checked,Id.run]
    exact history_loss k single L rfl P accepted
  rw [ite_eq_left bad,ite_eq_left bad,mul_one]
  linarith only [miss,split]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Cached
