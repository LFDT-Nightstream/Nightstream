import ProtogaLattice.Proofs.History.Checkpoint.Replay.Reports.ReportFork

/-! # Reconstructing the first matching retry with the selected round entry erased -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlindRetry

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointReportFork OracleComp
open CheckpointGamma (E)

namespace Stage

variable {B S D : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B) (st : CheckpointForkStage.Stage a seed S D)

noncomputable def attempts (H : Oracle) (addr : Transcript) (n : ℕ) (xs : Retry.Tape S n) :=
  let rest := (checkpoint H addr (validate a seed row A)).2
  evalWithAnswerFn (answer H) (firstChecked (CheckpointForkStage.probe a seed row st addr rest) n xs)

theorem insensitive (H G : Oracle) (addr : Transcript) (away : ∀ tr m, tr ≠ addr → H tr m = G tr m)
    (n : ℕ) (xs : Retry.Tape S n) : attempts a seed row A st H addr n xs = attempts a seed row A st G addr n xs := by
  let probe (O : Oracle) := CheckpointForkStage.probe a seed row st addr (checkpoint O addr (validate a seed row A)).2
  have same (x : S) : evalWithAnswerFn (answer H) (probe H x) = evalWithAnswerFn (answer G) (probe G x) := by
    simp only [probe,CheckpointForkStage.attempt]
    have eq : CheckpointForkStage.replace a seed st H addr x = CheckpointForkStage.replace a seed st G addr x := by
      funext tr m
      by_cases h : tr = addr <;> simp [CheckpointForkStage.replace,CheckpointEntryRetry.replaceEntry,h,away]
    rw [eq]
  change evalWithAnswerFn (answer H) (firstChecked (probe H) n xs) = evalWithAnswerFn (answer G) (firstChecked (probe G) n xs)
  induction n with
  | zero => rfl
  | succ n ih =>
    rcases xs with ⟨x,xs⟩
    simp only [firstChecked,evalWithAnswerFn_bind,same]
    cases evalWithAnswerFn (answer G) (probe G x) <;> simp [ih xs]

theorem retained [DecidableEq D] (erased : S) (H : Oracle) (n : ℕ) (xs : Retry.Tape S n) (l r : B) (y : S)
    (got : (evalWithAnswerFn (answer H) (CheckpointForkStage.fork a seed row A st n xs)).1 = some (l,y,r)) :
    let addr := st.val.address (row l).1
    let Z := CheckpointForkStage.replace a seed st H addr erased
    (attempts a seed row A st Z addr n xs).1 = some (y,r) ∧
      (attempts a seed row A st Z addr n xs).2 = (evalWithAnswerFn (answer H) (CheckpointForkStage.fork a seed row A st n xs)).2 := by
  intro addr Z
  have ok := (CheckpointForkStage.retained a seed row A st H n xs l r y got).1
  have form := CheckpointForkStage.from_first a seed row A st H l n xs ok
  change evalWithAnswerFn (answer H) (CheckpointForkStage.fork a seed row A st n xs) =
    ((attempts a seed row A st H addr n xs).1.bind _,(attempts a seed row A st H addr n xs).2) at form
  have blind := insensitive a seed row A st H Z addr (fun tr m ne => by simp [Z,CheckpointForkStage.replace,CheckpointEntryRetry.replaceEntry,ne]) n xs
  rw [← blind,form]
  rw [form] at got
  change ((attempts a seed row A st H addr n xs).1.bind _) = some (l,y,r) at got
  refine ⟨?_,rfl⟩
  cases h : (attempts a seed row A st H addr n xs).1 with
  | none => simp [h] at got
  | some p =>
    simp only [h,Option.bind_some] at got
    split at got
    · contradiction
    · exact congrArg some (congrArg Prod.snd (Option.some.inj got))

end Stage

variable {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B) (j : Fin 25)

noncomputable def attempts (H : Oracle) (addr : Transcript) (n : ℕ) (xs : Retry.Tape E n) :=
  Stage.attempts a seed row A (stage a seed j) H addr n xs

theorem insensitive (H G : Oracle) (addr : Transcript) (away : ∀ tr m, tr ≠ addr → H tr m = G tr m)
    (n : ℕ) (xs : Retry.Tape E n) : attempts a seed row A j H addr n xs = attempts a seed row A j G addr n xs :=
  Stage.insensitive a seed row A (stage a seed j) H G addr away n xs

theorem retained (H : Oracle) (n : ℕ) (xs : Retry.Tape E n) (l r : B) (y : E)
    (got : (evalWithAnswerFn (answer H) (fork a seed row A j n xs)).1 = some (l,y,r)) :
    let addr := CheckpointRound.addr a seed (row l).1 j
    let Z := replace H addr 0
    (attempts a seed row A j Z addr n xs).1 = some (y,r) ∧
      (attempts a seed row A j Z addr n xs).2 = (evalWithAnswerFn (answer H) (fork a seed row A j n xs)).2 :=
  Stage.retained a seed row A (stage a seed j) 0 H n xs l r y got

end ProtogaLattice.Exec.IVC.CheckpointBlindRetry
