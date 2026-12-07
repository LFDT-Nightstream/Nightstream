import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Clear.FileProducer

/-! # Replaying a physical byte producer that selects its application after its queries -/

namespace ProtogaLattice.Exec.IVC.CheckpointChosenApplication
open AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointBlockWork CheckpointHistoryReplay
  CheckpointReachedPair CheckpointVerifierBudget LaneCost OracleSpec OracleComp
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world
abbrev Raw := RoK.OracleComp CheckpointPermutation.Block CheckpointPermutation.Block (List Bool)

def args (v : Kind14Arguments.Arguments) : CheckpointClearFileProducer.Arguments :=
  ⟨v.steps,v.start,v.finish,v.file⟩

def project (v : Kind14Arguments.Arguments) (bytes : List Bool) : CheckpointClearFileProducer.Arguments :=
  ((Kind14Arguments.encoding.decode bytes).bind fun w =>
    if Kind14Arguments.cells.encode w.block = Kind14Arguments.cells.encode v.block ∧ w.spans = v.spans then
      some (args w) else none).getD ⟨1,[],[],none⟩

theorem rejected_application (v w : Kind14Arguments.Arguments) (bytes : List Bool)
    (read : Kind14Arguments.encoding.decode bytes = some w) (different : w.block ≠ v.block ∨ w.spans ≠ v.spans) :
    project v bytes = ⟨1,[],[],none⟩ := by
  have differentTag : ¬(Kind14Arguments.cells.encode w.block = Kind14Arguments.cells.encode v.block ∧ w.spans = v.spans) := by
    rintro ⟨same,spans⟩
    have hw := (Kind14Arguments.cells.canonical _ w.block).2 same
    have hv := (Kind14Arguments.cells.canonical _ v.block).2 rfl
    exact different.elim (fun ne => ne (Option.some.inj (hw.symm.trans hv))) (fun ne => ne spans)
  simp only [project,read,Option.bind_some,ite_eq_right differentTag,Option.getD_none]

noncomputable def replay (A : Raw) (v : Kind14Arguments.Arguments) :=
  project v <$> simulateQ direct (CheckpointPermutation.lift A)

theorem replay_bound (A : Raw) (v : Kind14Arguments.Arguments) (S : ℕ) (h : A.QueryBound S) :
    MixedBound (replay A v) S := (mapBudget ..).2 (CheckpointPairFuel.embed_bound h)

theorem replay_value (setup : KeyInput) (A : Raw) (v : Kind14Arguments.Arguments)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) :
    CheckpointClearFileProducer.original setup (replay A v) = args v := by
  let M := mixedAnswers (Duplex.oracle ⟨pinned⟩ (tag setup.app (List.ofFn setup.seed))) pinned
  change evalWithAnswerFn M (project v <$> simulateQ direct (CheckpointPermutation.lift A)) = _
  rw [evalWithAnswerFn_map,evalWithAnswerFn_simulateQ]
  change project v (evalWithAnswerFn (answers pinned) (CheckpointPermutation.lift A)) = _
  rw [lift_value,project,read,Option.bind_some,ite_eq_left ⟨rfl,rfl⟩]
  rfl

theorem same_submission (v : Kind14Arguments.Arguments) (s : Submission) (ok : v.check = some s) :
    CheckpointClearFileProducer.submission s.app (args v) = s := by
  obtain ⟨_,_,_,_,_,count,start,last,file⟩ := (Kind14Arguments.check_iff v s).mp ok
  cases s
  simp_all [CheckpointClearFileProducer.submission,args]

variable (z : Seed) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
abbrev Evidence := (s : KeyInput) × (SpongePair ⊕ s.lane.types.Break)

noncomputable def selected (A : Raw) (bytes : List Bool) (bits : CheckpointBaseDriver.Coins schedule) :
    OracleComp PermSpec (Option Evidence) := do
  let some v := Kind14Arguments.encoding.decode bytes | return none
  let some s := v.check | return none
  let setup := s.key z
  let out ← simulateQ (lower s.app (List.ofFn z)) (CheckpointClearFileProducer.report setup (replay A v) schedule cap bits)
  return out.map fun e => ⟨setup,e⟩

noncomputable def report (A : Raw) (bits : CheckpointBaseDriver.Coins schedule) :=
  CheckpointPermutation.lift A >>= fun bytes => selected z schedule cap A bytes bits

def wins (out : Option Evidence) := ∃ (k : KeyInput) (e : SpongePair ⊕ k.lane.types.Break), out = some ⟨k,e⟩ ∧ k.seed = z ∧
  CheckpointClearFileProducer.wins k (some e)

theorem wins_tagged (s : Submission) (out : Option (SpongePair ⊕ (s.key z).lane.types.Break)) :
    wins z (out.map (fun e => ⟨s.key z,e⟩)) ↔ CheckpointClearFileProducer.wins (s.key z) out := by
  cases out with
  | none => simp [wins,CheckpointClearFileProducer.wins]
  | some e =>
    change (∃ k v, some (⟨s.key z,e⟩ : Evidence) = some ⟨k,v⟩ ∧ k.seed = z ∧ _) ↔ _
    constructor
    · rintro ⟨k,v,h,_,win⟩
      cases Option.some.inj h
      exact win
    · exact fun win => ⟨_,e,rfl,rfl,win⟩

theorem selected_value (A : Raw) (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (bits : CheckpointBaseDriver.Coins schedule) :
    wins z (evalWithAnswerFn (answers pinned) (report z schedule cap A bits)) ↔
      CheckpointClearFileProducer.wins (s.key z) (evalWithAnswerFn (answers pinned)
        (simulateQ (lower s.app (List.ofFn z)) (CheckpointClearFileProducer.report (s.key z) (replay A v) schedule cap bits))) := by
  rw [report,evalWithAnswerFn_bind,lift_value]
  simp only [selected,read,checked]
  simp only [evalWithAnswerFn_bind,evalWithAnswerFn_pure]
  exact wins_tagged z s _

noncomputable def replayLoss (A : Raw) : ℝ := Id.run do
  let some v := Kind14Arguments.encoding.decode (A.run pinned) | return 0
  let some s := v.check | return 0
  let setup := s.key z
  let P := CheckpointClearFileProducer.producer setup (replay A v)
  return CheckpointDeployedMass.mass setup schedule cap (CheckpointBaseDriver.depth s.steps.toNat)
    (CheckpointClearHistory.start setup P) +
    𝔼 bits : CheckpointBaseDriver.Coins schedule, if CheckpointBaseDriver.BaseFailure setup schedule cap P bits then (1:ℝ) else 0

def FalseFile (A : Raw) : Prop := Kind14Work.falseFile (List.ofFn z) (A.run pinned)

noncomputable def success (A : Raw) : ℝ := 𝔼 bits : CheckpointBaseDriver.Coins schedule,
  if wins z (evalWithAnswerFn (answers pinned) (report z schedule cap A bits)) then 1 else 0

theorem false_file (A : Raw) (bad : FalseFile z A) :
    1 ≤ replayLoss z schedule cap A + success z schedule cap A := by
  obtain ⟨z',s,key,decoded,ok,absent⟩ := bad
  cases List.ofFn_injective key
  obtain ⟨v,enc,check⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
  have read := (Kind14Arguments.encoding.canonical _ v).2 enc
  let B := replay A v
  let k := s.key z
  have original := replay_value k A v read
  have same : CheckpointClearFileProducer.submission s.app (CheckpointClearFileProducer.original k B) = s :=
    (congrArg (CheckpointClearFileProducer.submission s.app) original).trans (same_submission v s check)
  have count := congrArg Submission.steps same
  have start := congrArg Submission.start same
  have finish := congrArg Submission.finish same
  have file := congrArg Submission.file same
  dsimp only [CheckpointClearFileProducer.submission] at count start finish file
  have valid : Kind14Verifier.verifyV1 k (CheckpointClearFileProducer.original k B).steps
      (CheckpointClearFileProducer.original k B).start (CheckpointClearFileProducer.original k B).finish
      (CheckpointClearFileProducer.original k B).file = some () := by rw [count,start,finish,file]; exact ok
  have noHistory : ¬Kind14Work.hasRun (CheckpointClearFileProducer.submission s.app
      (CheckpointClearFileProducer.original k B)) z := same.symm ▸ absent
  have bound := CheckpointClearFileProducer.false_submission k B schedule cap valid noHistory
  dsimp only at bound
  rw [count] at bound
  simp only [replayLoss,read,check,Id.run,success,selected_value z schedule cap A v s read check]
  exact bound

theorem charge_nonneg (A : Raw) : 0 ≤ replayLoss z schedule cap A + success z schedule cap A := by
  apply add_nonneg
  · unfold replayLoss
    cases h : Kind14Arguments.encoding.decode (A.run pinned) with
    | none => exact le_rfl
    | some v =>
      dsimp only
      cases eqn : v.check with
      | none => exact le_rfl
      | some s =>
        change 0 ≤ CheckpointDeployedMass.mass _ _ _ _ _ + _
        rw [←CheckpointDeployedMass.reached_exact]
        apply add_nonneg <;> apply Finset.expect_nonneg <;> intro _ _ <;> split <;> norm_num
  · exact Finset.expect_nonneg fun _ _ => by split <;> norm_num

theorem seeded {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 z : Seed, 𝔼 t : Tape, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Seed, 𝔼 t : Tape, replayLoss z schedule cap (attack z t)) +
      𝔼 z : Seed, 𝔼 t : Tape, success z schedule cap (attack z t) := by
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro seed _
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro t _
  by_cases bad : FalseFile seed (attack seed t)
  · exact (ite_eq_left bad).trans_le (false_file seed schedule cap _ bad)
  · exact (ite_eq_right bad).trans_le (charge_nonneg seed schedule cap _)

open CheckpointBlockExposure in
theorem calls (A : Raw) (S : ℕ) (bound : A.QueryBound S) (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (bits : CheckpointBaseDriver.Coins schedule) :
    ((forward (report z schedule cap A bits)).trace (RoK.PermQuery.answer pinned)).length ≤
      S + (S + ((S + ∑ j ∈ Finset.range 63, cap j) + rowCost s.app (List.ofFn z))) := by
  rw [report,forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value,List.length_append]
  apply Nat.add_le_add
  · rw [forward_lift]
    exact trace_bound _ (bound.mapQuery _)
  · simp only [selected,read,checked]
    rw [forward_bind,RoK.OracleComp.trace_bind,List.length_append]
    apply Nat.le_trans (Nat.le_of_eq (Nat.add_zero _))
    exact trace_bound _ (mixed_bound s.app (List.ofFn z) _ _
      (CheckpointClearFileProducer.report_calls (s.key z) (replay A v) schedule cap S (replay_bound A v S bound) bits))

end ProtogaLattice.Exec.IVC.CheckpointChosenApplication
