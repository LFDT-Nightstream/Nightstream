import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gamma.Run

/-! # Validation and first-accepting search for byte-oracle reports -/

namespace ProtogaLattice.Exec.IVC.CheckpointReportFork

open AdaptiveFoldGame HistoryByteSubmission HistoryAddressResume HistoryJointOracle CheckpointSupport OracleComp OracleSpec
open HistoryAdaptiveFork.ChosenFile (Submission)
open CheckpointGamma (E)

abbrev Reports (B : Type) := Program (Option B)
variable {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B)

def submit : Submitter a seed := Option.map row <$> A

noncomputable def validate : Program (Option B) := do
  let some r ← A | return none
  if ← check a seed (row r) then return some r else return none

theorem projected (H : Oracle) :
    (evalWithAnswerFn (answer H) (validate a seed row A)).map row =
      evalWithAnswerFn (answer H) (checked a seed (submit a seed row A)) := by
  simp only [validate,submit,checked,evalWithAnswerFn_bind,evalWithAnswerFn_map]
  cases evalWithAnswerFn (answer H) A with
  | none => rfl
  | some r =>
    simp only [Option.map_some,evalWithAnswerFn_bind]
    cases evalWithAnswerFn (answer H) (check a seed (row r)) <;> rfl

theorem validation (H : Oracle) (r : B) :
    evalWithAnswerFn (answer H) (validate a seed row A) = some r ↔
      evalWithAnswerFn (answer H) A = some r ∧ evalWithAnswerFn (answer H) (check a seed (row r)) = true := by
  simp only [validate,evalWithAnswerFn_bind]
  cases evalWithAnswerFn (answer H) A with
  | none => simp
  | some x =>
    cases ok : evalWithAnswerFn (answer H) (check a seed (row x)) <;>
      simp [ok,evalWithAnswerFn_bind] <;> grind

def firstChecked {S : Type} (probe : S → Reports B) :
    (n : ℕ) → HistoryAdaptiveFork.ChosenFile.Retry.Tape S n → Program (Option (S × B) × ℕ)
  | 0,_ => pure (none,0)
  | n+1,(x,xs) => do
    if let some r ← probe x then return (some (x,r),1)
    let (result,calls) ← firstChecked probe n xs
    return (result,calls+1)

theorem search_result {S : Type} (probe : S → Reports B) (H : Oracle) (n : ℕ)
    (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n) :
    let out := evalWithAnswerFn (answer H) (firstChecked probe n xs)
    (out.1.map Prod.fst,out.2) = HistoryAdaptiveFork.ChosenFile.Retry.search
      (fun x => (evalWithAnswerFn (answer H) (probe x)).isSome) n xs := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rcases xs with ⟨x,xs⟩
    simp only [firstChecked,evalWithAnswerFn_bind]
    cases hit : evalWithAnswerFn (answer H) (probe x) <;>
      simp [HistoryAdaptiveFork.ChosenFile.Retry.search,hit,← ih xs]

theorem search_report {S : Type} (probe : S → Reports B) (H : Oracle) (n : ℕ)
    (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n) (x : S) (r : B)
    (got : (evalWithAnswerFn (answer H) (firstChecked probe n xs)).1 = some (x,r)) :
    evalWithAnswerFn (answer H) (probe x) = some r := by
  induction n with
  | zero => contradiction
  | succ n ih =>
    rcases xs with ⟨y,xs⟩
    simp only [firstChecked,evalWithAnswerFn_bind] at got
    cases hit : evalWithAnswerFn (answer H) (probe y) with
    | none => exact ih xs (by simpa [hit] using got)
    | some z =>
      simp [hit] at got
      obtain ⟨rfl,rfl⟩ := got
      exact hit

theorem log_eq (H : Oracle) :
    runLog (answer H) (validate a seed row A) = runLog (answer H) (checked a seed (submit a seed row A)) := by
  simp only [validate,checked,submit,runLog_bind,runLog_map,evalWithAnswerFn_map]
  cases evalWithAnswerFn (answer H) A with
  | none => rfl
  | some r =>
    simp only [Option.map_some,runLog_bind]
    cases evalWithAnswerFn (answer H) (check a seed (row r)) <;> rfl

end ProtogaLattice.Exec.IVC.CheckpointReportFork
