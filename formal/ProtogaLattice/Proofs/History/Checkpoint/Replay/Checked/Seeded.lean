import ProtogaLattice.Proofs.History.Checkpoint.Replay.Checked.Files
import ProtogaLattice.Proofs.History.Checkpoint.Selection.Application

/-! # Checked history extraction from a seeded raw kind-14 submission -/

namespace ProtogaLattice.Exec.IVC.CheckpointCheckedSeeded
open AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointBlockWork CheckpointHistoryReplay
  CheckpointReachedPair CheckpointVerifierBudget LaneCost OracleSpec OracleComp
open CheckpointChosenApplication (Raw Evidence wins replay replay_value replay_bound same_submission FalseFile)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world
variable (z : Seed) (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
abbrev Coins := CheckpointCheckedHistory.Coins schedule attempts 64

noncomputable def selected (A : Raw) (bytes : List Bool) (bits : Coins schedule attempts) :
    OracleComp PermSpec (Option Evidence) := do
  let some v := Kind14Arguments.encoding.decode bytes | return none
  let some s := v.check | return none
  let setup := s.key z
  let out ← simulateQ (lower s.app (List.ofFn z)) (CheckpointCheckedFiles.report setup (replay A v) schedule cap attempts bits)
  return out.map fun e => ⟨setup,e⟩

noncomputable def report (A : Raw) (bits : Coins schedule attempts) :=
  CheckpointPermutation.lift A >>= fun bytes => selected z schedule cap attempts A bytes bits

theorem selected_value (A : Raw) (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (bits : Coins schedule attempts) :
    wins z (evalWithAnswerFn (answers pinned) (report z schedule cap attempts A bits)) ↔
      CheckpointClearFileProducer.wins (s.key z) (evalWithAnswerFn (answers pinned)
        (simulateQ (lower s.app (List.ofFn z)) (CheckpointCheckedFiles.report (s.key z) (replay A v) schedule cap attempts bits))) := by
  rw [report,evalWithAnswerFn_bind,lift_value]
  simp only [selected,read,checked]
  simp only [evalWithAnswerFn_bind,evalWithAnswerFn_pure]
  exact CheckpointChosenApplication.wins_tagged z s _

noncomputable def replayLoss (A : Raw) : ℝ := Id.run do
  let some v := Kind14Arguments.encoding.decode (A.run pinned) | return 0
  let some s := v.check | return 0
  let setup := s.key z
  if Kind14Verifier.verifyV1 setup s.steps s.start s.finish s.file ≠ some () then return 0
  let P := CheckpointClearFileProducer.producer setup (replay A v)
  let start := CheckpointClearHistory.start setup P
  return min (CheckpointCheckedHistory.mass setup schedule cap attempts 64 start)
    (CheckpointMissCount.meanMisses setup schedule cap attempts 64 start / (65 - s.steps.toNat : ℕ))

noncomputable def success (A : Raw) : ℝ := 𝔼 bits : Coins schedule attempts,
  if wins z (evalWithAnswerFn (answers pinned) (report z schedule cap attempts A bits)) then 1 else 0

theorem false_file (A : Raw) (bad : FalseFile z A) :
    1 ≤ replayLoss z schedule cap attempts A + success z schedule cap attempts A := by
  obtain ⟨z',s,key,decoded,ok,absent⟩ := bad
  cases List.ofFn_injective key
  obtain ⟨v,enc,check⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
  have read := (Kind14Arguments.encoding.canonical _ v).2 enc
  let B := replay A v
  let k := s.key z
  have original := replay_value k A v read
  have same : CheckpointClearFileProducer.submission s.app (CheckpointClearFileProducer.original k B) = s :=
    (congrArg (CheckpointClearFileProducer.submission s.app) original).trans (same_submission v s check)
  have valid := (congrArg (fun u : Submission => Kind14Verifier.verifyV1 k u.steps u.start u.finish u.file) same).trans ok
  have noHistory : ¬Kind14Work.hasRun (CheckpointClearFileProducer.submission s.app
      (CheckpointClearFileProducer.original k B)) z := same.symm ▸ absent
  have bound := CheckpointCheckedFiles.false_file_by_length k B schedule cap attempts valid noHistory
  dsimp only at bound
  rw [show (CheckpointClearFileProducer.original k B).steps = s.steps from congrArg Submission.steps same] at bound
  simp only [replayLoss,read,check,ok,ne_eq,not_true_eq_false,ite_false,Id.run,success,selected_value z schedule cap attempts A v s read check]
  exact bound

theorem loss_nonneg (A : Raw) : 0 ≤ replayLoss z schedule cap attempts A := by
  unfold replayLoss
  cases h : Kind14Arguments.encoding.decode (A.run pinned) with
  | none => exact le_rfl
  | some v =>
    dsimp only
    cases eqn : v.check with
    | none => exact le_rfl
    | some s =>
      dsimp only
      split
      · exact le_rfl
      apply le_min
      · rw [←CheckpointCheckedHistory.mass_exact]
        apply Finset.expect_nonneg; intro _ _; split <;> norm_num
      · apply div_nonneg _ (Nat.cast_nonneg _)
        rw [←CheckpointMissCount.mean]
        exact Finset.expect_nonneg fun _ _ => Nat.cast_nonneg _

theorem charge_nonneg (A : Raw) : 0 ≤ replayLoss z schedule cap attempts A + success z schedule cap attempts A := by
  exact add_nonneg (loss_nonneg z schedule cap attempts A) (Finset.expect_nonneg fun _ _ => by split <;> norm_num)

theorem seeded {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 z : Seed, 𝔼 t : Tape, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Seed, 𝔼 t : Tape, replayLoss z schedule cap attempts (attack z t)) +
      𝔼 z : Seed, 𝔼 t : Tape, success z schedule cap attempts (attack z t) := by
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro seed _
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro t _
  by_cases bad : FalseFile seed (attack seed t)
  · exact (ite_eq_left bad).trans_le (false_file seed schedule cap attempts _ bad)
  · exact (ite_eq_right bad).trans_le (charge_nonneg seed schedule cap attempts _)

attribute [local irreducible] CheckpointCheckedFiles.report in
open CheckpointBlockExposure in
theorem calls (A : Raw) (S : ℕ) (bound : A.QueryBound S) (bits : Coins schedule attempts) :
    (forward (report z schedule cap attempts A bits)).QueryBound
      (S + ((S + ∑ j ∈ Finset.range 64, attempts j * cap j) + 330)) := by
  rw [report,forward_bind,forward_lift]
  apply RoK.OracleComp.QueryBound.bind (bound.mapQuery _) (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro bytes _
  unfold selected
  split
  · rename_i v hv
    split
    · rw [forward_bind]
      rename_i s hs
      have h := mixed_bound s.app (List.ofFn z) _ _ (CheckpointCheckedFiles.calls (s.key z) (replay A v) schedule cap attempts S (replay_bound A v S bound) bits)
      apply RoK.OracleComp.QueryBound.bind (Q' := 0) h (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
      intro _ _; exact .pure _ _
    · exact .pure _ _
  · exact .pure _ _

end ProtogaLattice.Exec.IVC.CheckpointCheckedSeeded
