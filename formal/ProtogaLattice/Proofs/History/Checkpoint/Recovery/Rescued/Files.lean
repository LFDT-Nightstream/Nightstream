import ProtogaLattice.Proofs.History.Checkpoint.Selection.Application
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Rescued.History

/-! # Seeded false-file reduction with a final retry on the reached base opening -/

namespace ProtogaLattice.Exec.IVC.CheckpointRescuedFiles
open AdaptiveFoldGame Kind14History LaneCost CheckpointBlockWork CheckpointPermutation CheckpointVerifierBudget
  CheckpointReachedPair CheckpointHistoryReplay CheckpointChosenApplication CheckpointBaseDriver
  Protocols.IVC OracleComp OracleSpec Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world
variable (schedule : ℕ → Limits) (cap : ℕ → ℕ)
abbrev Tape := Coins schedule × (schedule 63).Tape

def evidence (k : KeyInput) : Option (Extraction k.lane.types) → Option Evidence
  | some (.collision x y) => some ⟨k,.inl (spongePair k.lane x y)⟩
  | some (.broken b) => some ⟨k,.inr b⟩
  | _ => none

noncomputable def emit (z : Seed) (s : Submission) (A : Raw) (v : Kind14Arguments.Arguments) (bits : Tape schedule) :=
  let k := s.key z
  let P := CheckpointClearFileProducer.producer k (replay A v)
  evidence k <$> CheckpointRescuedHistory.run k schedule cap P (schedule 63) (cap 63) bits.1 bits.2

noncomputable def selected (z : Seed) (A : Raw) (bytes : List Bool) (bits : Tape schedule) :
    OracleComp PermSpec (Option Evidence) := do
  let some v := Kind14Arguments.encoding.decode bytes | return none
  let some s := v.check | return none
  simulateQ (lower s.app (List.ofFn z)) (emit schedule cap z s A v bits)

noncomputable def report (z : Seed) (A : Raw) (bits : Tape schedule) :=
  CheckpointPermutation.lift A >>= fun bytes => selected schedule cap z A bytes bits

theorem captured (z : Seed) (s : Submission) (A : Raw) (v : Kind14Arguments.Arguments)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s) :
    let k := s.key z
    let B := replay A v
    let P := CheckpointClearFileProducer.producer k B
    let args := CheckpointClearFileProducer.original k B
    CheckpointClearFileProducer.submission s.app args = s ∧
      CheckpointClearHistory.original k P pinned = CheckpointClearFileProducer.claim k args :=
  ⟨(congrArg (CheckpointClearFileProducer.submission s.app) (replay_value (s.key z) A v read)).trans
    (same_submission v s checked),CheckpointClearFileProducer.original_claim ..⟩

theorem reported (z : Seed) (s : Submission) (A : Raw) (v : Kind14Arguments.Arguments)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ())
    (absent : ¬Kind14Work.hasRun s z) (bits : Tape schedule) :
    let k := s.key z
    let B := replay A v
    let P := CheckpointClearFileProducer.producer k B
    CheckpointRescuedHistory.Valid k schedule cap P (schedule 63) (cap 63) bits.1 bits.2 →
    wins z (evalWithAnswerFn (answers pinned) (report schedule cap z A bits)) := by
  intro k B P valid
  obtain ⟨e,hit,verified,safe⟩ := valid
  obtain ⟨same,root⟩ := captured z s A v read checked
  let args := CheckpointClearFileProducer.original k B
  have accepts : Kind14Verifier.verifyV1 k args.steps args.start args.finish args.file = some () := by
    exact (congrArg (fun u : Submission => Kind14Verifier.verifyV1 k u.steps u.start u.finish u.file) same).trans ok
  have ends := CheckpointClearFileProducer.endpoints k args accepts
  rw [root] at verified
  rw [report,evalWithAnswerFn_bind,lift_value]
  simp only [selected,read,checked,emit,simulateQ_map,evalWithAnswerFn_map]
  change wins z (evidence k (evalWithAnswerFn (answers pinned) (simulateQ (lower k.app (List.ofFn k.seed)) (CheckpointRescuedHistory.run k schedule cap P _ _ bits.1 bits.2))))
  rw [hit]
  cases e with
  | history ws =>
    obtain ⟨len,steps,last⟩ := verified
    have run : Kind14Work.hasRun (CheckpointClearFileProducer.submission s.app args) z :=
      ⟨ws,_,ends.2.1,len.trans ends.1,steps,(congrArg List.ofFn last).trans ends.2.2⟩
    exact (absent (same ▸ run)).elim
  | broken b => exact ⟨k,.inr b,rfl,rfl,verified⟩
  | collision x y => exact ⟨k,.inl (spongePair k.lane x y),rfl,rfl,
      spongePair_wins k.lane rfl rfl rfl rfl x y safe.1 safe.2 verified.1 verified.2⟩

noncomputable def charge (z : Seed) (s : Submission) (A : Raw) (v : Kind14Arguments.Arguments) : ℝ :=
  let k := s.key z
  let P := CheckpointClearFileProducer.producer k (replay A v)
  CheckpointDeployedMass.mass k schedule cap (depth (CheckpointClearHistory.original k P pinned).steps)
    (CheckpointClearHistory.start k P) +
    𝔼 bits : Coins schedule, CheckpointRescuedHistory.tailLoss k schedule cap P (schedule 63) (cap 63) bits

noncomputable def replayLoss (z : Seed) (A : Raw) : ℝ :=
  ((Kind14Arguments.encoding.decode (A.run pinned)).bind fun v => v.check.map fun s => charge schedule cap z s A v).getD 0

noncomputable def success (z : Seed) (A : Raw) : ℝ :=
  𝔼 bits : Coins schedule, 𝔼 b : (schedule 63).Tape,
    if wins z (evalWithAnswerFn (answers pinned) (report schedule cap z A (bits,b))) then 1 else 0

theorem false_file (z : Seed) (A : Raw) (bad : FalseFile z A) :
    1 ≤ replayLoss schedule cap z A + success schedule cap z A := by
  obtain ⟨z',s,key,decoded,ok,absent⟩ := bad
  cases List.ofFn_injective key
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
  have read := (Kind14Arguments.encoding.canonical _ v).2 enc
  let k := s.key z
  let P := CheckpointClearFileProducer.producer k (replay A v)
  have pair := captured z s A v read checked
  let args := CheckpointClearFileProducer.original k (replay A v)
  have accept : Kind14Verifier.verifyV1 k args.steps args.start args.finish args.file = some () :=
    (congrArg (fun u : Submission => Kind14Verifier.verifyV1 k u.steps u.start u.finish u.file) pair.1).trans ok
  have original := CheckpointClearFileProducer.accepted k args accept
  have bound := CheckpointRescuedHistory.loss k schedule cap P (schedule 63) (cap 63) (pair.2.symm ▸ original)
  simp only [replayLoss,read,checked,Option.bind_some,Option.map_some,Option.getD_some]
  apply le_trans _ (add_le_add bound (le_refl _))
  unfold success
  rw [←expect_add_distrib]
  apply (Fintype.expect_const (ι := Coins schedule) (1:ℝ)).symm.trans_le
  apply expect_le_expect
  intro bits _
  rw [←expect_add_distrib]
  apply (Fintype.expect_const (ι := (schedule 63).Tape) (1:ℝ)).symm.trans_le
  apply expect_le_expect
  intro b _
  by_cases valid : CheckpointRescuedHistory.Valid k schedule cap P (schedule 63) (cap 63) bits b
  · rw [ite_eq_left valid,ite_eq_left (reported schedule cap z s A v read checked ok absent (bits,b) valid)]
    norm_num
  · rw [ite_eq_right valid]; split <;> norm_num

theorem nonneg (z : Seed) (A : Raw) : 0 ≤ replayLoss schedule cap z A + success schedule cap z A := by
  apply add_nonneg
  · unfold replayLoss
    cases h : Kind14Arguments.encoding.decode (A.run pinned) with
    | none => exact le_rfl
    | some v =>
      simp only [Option.bind_some]
      cases eqn : v.check with
      | none => exact le_rfl
      | some s =>
        change 0 ≤ CheckpointDeployedMass.mass _ _ _ _ _ + _
        rw [←CheckpointDeployedMass.reached_exact]
        apply add_nonneg
        · exact expect_nonneg fun _ _ => by split <;> norm_num
        · apply expect_nonneg
          intro bits _
          unfold CheckpointRescuedHistory.tailLoss
          split
          · exact le_rfl
          split
          · rw [←CheckpointDeployedMass.stage_exact]
            exact expect_nonneg fun _ _ => by split <;> norm_num
          · exact le_rfl
  · exact expect_nonneg fun _ _ => expect_nonneg fun _ _ => by split <;> norm_num

theorem seeded {T : Type} [Fintype T] (attack : Seed → T → Raw) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Seed, 𝔼 t : T, replayLoss schedule cap z (attack z t)) +
      𝔼 z : Seed, 𝔼 t : T, success schedule cap z (attack z t) := by
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro z _
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro t _
  by_cases bad : FalseFile z (attack z t)
  · exact (ite_eq_left bad).trans_le (false_file schedule cap z _ bad)
  · exact (ite_eq_right bad).trans_le (nonneg schedule cap z _)

open CheckpointBlockExposure in
theorem calls (z : Seed) (A : Raw) (S : ℕ) (bound : A.QueryBound S) (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (bits : Tape schedule) :
    ((forward (report schedule cap z A bits)).trace (RoK.PermQuery.answer pinned)).length ≤
      S + (S + ((S + ∑ j ∈ range 63, cap j) + (rowCost s.app (List.ofFn z) + cap 63))) := by
  rw [report,forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value,List.length_append]
  apply Nat.add_le_add
  · rw [forward_lift]
    exact trace_bound _ (bound.mapQuery _)
  · simp only [selected,read,checked]
    apply trace_bound
    apply mixed_bound
    apply (mapBudget ..).2
    exact CheckpointRescuedHistory.calls (s.key z) schedule cap _ _ _ bits.1 bits.2 S
      (CheckpointClearFileProducer.budget (s.key z) _ S (replay_bound A v S bound))

end ProtogaLattice.Exec.IVC.CheckpointRescuedFiles
