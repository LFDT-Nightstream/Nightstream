import ProtogaLattice.Proofs.History.Checkpoint.Reference.Reporter

/-! # Forward permutation calls by the selected reference or replay reporter -/

namespace ProtogaLattice.Exec.IVC.CheckpointReferenceWork
open AdaptiveFoldGame Kind14History CheckpointChosenApplication CheckpointPermutation CheckpointHistoryReplay
  CheckpointBlockWork CheckpointBlockExposure CheckpointVerifierBudget CheckpointReferenceReporter
  OracleComp OracleSpec Finset
open scoped Classical BigOperators
variable (files : Finset (List Bool)) (reference : List Bool → Seed)
  (schedule : ℕ → Limits) (cap : ℕ → ℕ) (z : Seed) (A : Raw) (bits : CheckpointRescuedFiles.Tape schedule)
local notation "world" => CheckpointDeployedWorld.world
local notation "O" => RoK.PermQuery.answer world
local notation "bs" => A.run world
local notation "lookupResult" => lookup files reference bs

theorem trace :
    (forward (CheckpointReferenceReporter.report files reference schedule cap z A bits)).trace O =
      if (lookupResult).isSome then (forward (lift A)).trace O else
        (forward (CheckpointRescuedFiles.report schedule cap z A bits)).trace O := by
  unfold CheckpointReferenceReporter.report CheckpointRescuedFiles.report
  simp only [forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value]
  cases hit : lookupResult with
  | some s => simp only [Option.isSome_some,ite_true]; exact List.append_nil _
  | none =>
    simp only [Option.isSome_none,Bool.false_eq_true,ite_false]
    congr 1
    rw [forward_bind,RoK.OracleComp.trace_bind]
    exact List.append_nil _

def limit (S : ℕ) (bytes : List Bool) : ℕ :=
  if (lookup files reference bytes).isSome then S else
    match Kind14Arguments.decode bytes with
    | none => S
    | some s => S + (S + ((S + ∑ j ∈ range 63, cap j) + (rowCost s.app (List.ofFn z) + cap 63)))

theorem calls (S : ℕ) (bound : A.QueryBound S) :
    ((forward (CheckpointReferenceReporter.report files reference schedule cap z A bits)).trace O).length ≤
      limit files reference cap z S bs := by
  rw [trace,limit]
  have first : ((forward (lift A)).trace O).length ≤ S := by
    rw [forward_lift]
    exact trace_bound _ (bound.mapQuery _)
  split
  next => exact first
  next =>
    cases dec : Kind14Arguments.decode bs with
    | some s =>
      obtain ⟨v,read,check⟩ := (Kind14Arguments.decode_iff _ _).mp dec
      exact CheckpointRescuedFiles.calls schedule cap z A S bound v s ((Kind14Arguments.encoding.canonical _ v).2 read) check bits
    | none =>
      rw [CheckpointRescuedFiles.report,forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value]
      suffices empty : CheckpointRescuedFiles.selected schedule cap z A bs bits = pure none by
        rw [empty]
        change (((forward (lift A)).trace O) ++ []).length ≤ S
        simpa only [List.append_nil] using first
      unfold CheckpointRescuedFiles.selected
      cases raw : Kind14Arguments.encoding.decode bs with
      | none => rfl
      | some v =>
        dsimp only
        cases checked : v.check with
        | none => rfl
        | some s =>
          have ok := (Kind14Arguments.decode_iff _ _).2 ⟨v,(Kind14Arguments.encoding.canonical _ v).1 raw,checked⟩
          simp [dec] at ok

end ProtogaLattice.Exec.IVC.CheckpointReferenceWork
