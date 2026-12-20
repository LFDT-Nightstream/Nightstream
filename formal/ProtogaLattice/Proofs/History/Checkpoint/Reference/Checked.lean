import ProtogaLattice.Proofs.History.Checkpoint.Reference.Sampled

/-! # Testing collision evidence before falling back to capped history recovery -/

namespace ProtogaLattice.Exec.IVC.CheckpointCheckedReference
open AdaptiveFoldGame Kind14History CheckpointChosenApplication CheckpointPermutation CheckpointHistoryReplay
  CheckpointBlockWork CheckpointBlockExposure CheckpointReferenceReporter OracleComp OracleSpec Finset Fintype
open scoped BigOperators
variable (schedule : ℕ → Limits) (cap : ℕ → ℕ)
local notation "world" => CheckpointDeployedWorld.world

private instance decidableWin (s : Submission) (z : Seed) (e : CheckpointSeedBinding.Evidence) : Decidable (CheckpointSeedBinding.wins s z e) := by
  cases e with
  | inl pair => unfold CheckpointSeedBinding.wins; infer_instance
  | inr pair => unfold CheckpointSeedBinding.wins SpongePair.AtDomainWidth SpongePair.Wins; infer_instance

def check (s : Submission) (z : Seed) (e : CheckpointSeedBinding.Evidence) : Bool :=
  decide (CheckpointSeedBinding.wins s z e)

theorem check_iff (s : Submission) (z : Seed) (e : CheckpointSeedBinding.Evidence) :
    check s z e ↔ CheckpointSeedBinding.wins s z e := decide_eq_true_iff


def collision (z w : Seed) (bytes refBytes : List Bool) : Option Result := do
  let s ← Kind14Arguments.decode bytes
  let t ← Kind14Arguments.decode refBytes
  let e ← CheckpointCrossApplication.report s t z w
  if check s z e then some (.inl (s,z,e)) else none

theorem checked (z w : Seed) (bytes refBytes : List Bool) (out : Result)
    (hit : collision z w bytes refBytes = some out) : Wins z (some out) := by
  unfold collision at hit
  simp only [Option.bind_eq_bind,Option.bind_eq_some_iff] at hit
  obtain ⟨s,_,t,_,e,_,ok⟩ := hit
  split at ok
  next h => cases Option.some.inj ok; exact (check_iff s z e).mp h
  next => cases ok

theorem matched (s t : Submission) (z w : Seed) (bytes refBytes : List Bool)
    (read : Kind14Arguments.decode bytes = some s) (refRead : Kind14Arguments.decode refBytes = some t)
    (distinct : z ≠ w) (v : CheckpointCrossApplication.Label)
    (left : CheckpointCrossApplication.label s z = some v) (right : CheckpointCrossApplication.label t w = some v)
    (ok : CheckpointReferenceFiles.accepted s z) (refOK : CheckpointReferenceFiles.accepted t w) :
    (collision z w bytes refBytes).isSome := by
  obtain ⟨e,hit,win⟩ := CheckpointCrossApplication.reports s t z w distinct v left right ok refOK
  simp only [collision,read,refRead,Option.bind_eq_bind,Option.bind_some,hit,ite_eq_left ((check_iff s z e).mpr win),Option.isSome_some]

noncomputable def run (z w : Seed) (A B : Raw) (bits : CheckpointRescuedFiles.Tape schedule) :
    OracleComp PermSpec (Option Result) := do
  let bytes ← lift A
  let refBytes ← lift B
  match collision z w bytes refBytes with
  | some e => return some e
  | none => return (← CheckpointRescuedFiles.selected schedule cap z A bytes bits).map Sum.inr

open scoped Classical in
noncomputable def success (z w : Seed) (A B : Raw) : ℝ :=
  𝔼 t : CheckpointBaseDriver.Coins schedule, 𝔼 b : (schedule 63).Tape,
    if Wins z (evalWithAnswerFn (answers world) (run schedule cap z w A B (t,b))) then 1 else 0

noncomputable def uncovered (z w : Seed) (A B : Raw) : ℝ :=
  if (collision z w (A.run world) (B.run world)).isNone then 1 else 0

open scoped Classical in
theorem point (z w : Seed) (A B : Raw) :
    (if FalseFile z A then (1:ℝ) else 0) ≤ uncovered z w A B * CheckpointRescuedFiles.replayLoss schedule cap z A +
      success schedule cap z w A B := by
  cases hit : collision z w (A.run world) (B.run world) with
  | some e =>
    have win := checked z w _ _ e hit
    simp only [uncovered,hit,Option.isNone_some,Bool.false_eq_true,ite_false,zero_mul,zero_add,success,run,
      evalWithAnswerFn_bind,lift_value,evalWithAnswerFn_pure,ite_eq_left win,Fintype.expect_const]
    split <;> norm_num
  | none =>
    have same : success schedule cap z w A B = CheckpointRescuedFiles.success schedule cap z A := by
      unfold success CheckpointRescuedFiles.success
      simp only [run,CheckpointRescuedFiles.report,evalWithAnswerFn_bind,lift_value,hit,evalWithAnswerFn_pure,fallback_win]
    simp only [uncovered,hit,Option.isNone_none,ite_true,one_mul,same]
    split
    next bad => exact CheckpointRescuedFiles.false_file schedule cap z A bad
    next => exact CheckpointRescuedFiles.nonneg schedule cap z A

open scoped Classical in
theorem seeded {T : Type} [Fintype T] [Nonempty T] (attack : Seed → T → Raw) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Seed, 𝔼 t : T, (𝔼 w : Seed, uncovered z w (attack z t) (attack w t)) *
        CheckpointRescuedFiles.replayLoss schedule cap z (attack z t)) +
      𝔼 z : Seed, 𝔼 t : T, 𝔼 w : Seed, success schedule cap z w (attack z t) (attack w t) := by
  have avg := expect_le_expect (s := univ) fun z _ => expect_le_expect (s := univ) fun t _ =>
    expect_le_expect (s := univ) fun w _ => point schedule cap z w (attack z t) (attack w t)
  simpa only [Fintype.expect_const,expect_add_distrib,←expect_mul] using avg

theorem trace (z w : Seed) (A B : Raw) (bits : CheckpointRescuedFiles.Tape schedule) :
    let O := RoK.PermQuery.answer world
    ((forward (run schedule cap z w A B bits)).trace O).length = ((forward (lift B)).trace O).length +
      (if (collision z w (A.run world) (B.run world)).isSome then ((forward (lift A)).trace O).length
       else ((forward (CheckpointRescuedFiles.report schedule cap z A bits)).trace O).length) := by
  intro O
  dsimp only [O]
  unfold run CheckpointRescuedFiles.report
  simp only [forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value,List.length_append]
  cases hit : collision z w (A.run world) (B.run world) with
  | some e =>
    simp only [Option.isSome_some,ite_true]
    change _ + (_ + 0) = _
    omega
  | none =>
    simp only [Option.isSome_none,Bool.false_eq_true,ite_false,forward_bind,RoK.OracleComp.trace_bind,List.length_append]
    change _ + (_ + (_ + 0)) = _
    omega

end ProtogaLattice.Exec.IVC.CheckpointCheckedReference
