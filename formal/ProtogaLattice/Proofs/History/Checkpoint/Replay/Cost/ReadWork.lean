import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Predecessor

/-! # Expected byte-oracle cost of a checked fold and its resumed retries -/

namespace ProtogaLattice.Exec.IVC.CheckpointReadWork
open AdaptiveFoldGame HistoryAddressResume HistoryByteSubmission CheckpointSupport CheckpointReportFork OracleSpec OracleComp Finset Fintype
open HistoryAdaptiveFork.ChosenFile hiding Spec Report check
open scoped BigOperators

def charge (price : Spec.Domain → List UInt8 → ℕ) (log : QueryLog Spec) : ℕ :=
  (log.map fun e => price e.1 e.2).sum

variable (price : Spec.Domain → List UInt8 → ℕ) (H : Oracle)
noncomputable abbrev cost {α : Type} (P : Program α) : ℕ := charge price (runLog (answer H) P)

theorem charge_append (l r : QueryLog Spec) : charge price (l ++ r) = charge price l + charge price r := by
  simp [charge]

theorem search_mean {B S : Type} [Fintype S] [Nonempty S] (P : S → Reports B) (n : ℕ) :
    let hit := fun s => (evalWithAnswerFn (answer H) (P s)).isSome
    (𝔼 xs : Retry.Tape S n, (cost price H (firstChecked P n xs) : ℝ)) =
      (𝔼 s, (cost price H (P s) : ℝ)) * Retry.calls (Retry.rejects hit) n := by
  intro hit
  induction n with
  | zero => simp [cost,charge,firstChecked,Retry.calls]
  | succ n ih =>
    rw [Retry.mean_step]
    have one (x : S) : (𝔼 xs : Retry.Tape S n, (cost price H (firstChecked P (n+1) (x,xs)) : ℝ)) =
        (cost price H (P x) : ℝ) + (if hit x then (0:ℝ) else 1) * (𝔼 xs, (cost price H (firstChecked P n xs) : ℝ)) := by
      cases h : evalWithAnswerFn (answer H) (P x) <;>
        simp [hit,h,cost,firstChecked,runLog_bind,charge_append,expect_add_distrib]
    simp_rw [one]
    rw [expect_add_distrib,← expect_mul,ih]
    change _ + Retry.rejects hit * _ = _
    rw [Retry.calls]
    ring

variable {B S D : Type} (a : Application) (seed : List UInt8) (row : B → HistoryAdaptiveFork.ChosenFile.Submission a seed)
  (A : Reports B) (st : CheckpointForkStage.Stage a seed S D)
open CheckpointForkStage

theorem probe_log (addr : Transcript) (rest : Reports B) (y : S) :
    runLog (answer H) (probe a seed row st addr rest y) =
      (runLog (answer (replace a seed st H addr y)) rest).filter (fun e => e.1.1 != addr) := by
  have sim {α : Type} (P : Program α) :
      runLog (answer H) (simulateQ (handler a seed st addr y) P) =
        (runLog (answer (replace a seed st H addr y)) P).filter (fun e => e.1.1 != addr) := by
    induction P using OracleComp.inductionOn with
    | pure x => simp
    | query_bind q next ih =>
      simp only [simulateQ_bind,simulateQ_spec_query,runLog_bind]
      by_cases hit : q.1 = addr
      · simpa [CheckpointForkStage.handler,hit,CheckpointForkStage.replace,CheckpointEntryRetry.replaceEntry,answer] using ih ((st.val.encode y).take q.2)
      · simpa [CheckpointForkStage.handler,hit,CheckpointForkStage.replace,CheckpointEntryRetry.replaceEntry,answer] using ih (H q.1 q.2)
  rw [probe,runLog_bind,sim]
  cases evalWithAnswerFn (answer H) (simulateQ (handler a seed st addr y) rest) <;> simp

noncomputable def retryCharge [Fintype S] [Nonempty S] (n : ℕ) (r : B) : ℝ :=
  let addr := st.val.address (row r).1
  let rest := (checkpoint H addr (validate a seed row A)).2
  let branch := fun y => replace a seed st H addr y
  let hit := fun y => (evalWithAnswerFn (answer H) (probe a seed row st addr rest y)).isSome
  let suffix := fun y => charge price ((runLog (answer (branch y)) rest).filter (fun e => e.1.1 != addr))
  (𝔼 y, (suffix y : ℝ)) * Retry.calls (Retry.rejects hit) n

theorem fork_mean [DecidableEq D] [Fintype S] [Nonempty S] (n : ℕ) :
    (𝔼 xs : Retry.Tape S n, (cost price H (fork a seed row A st n xs) : ℝ)) =
      (cost price H (validate a seed row A) : ℝ) +
        ((evalWithAnswerFn (answer H) (validate a seed row A)).map (retryCharge price H a seed row A st n)).getD 0 := by
  cases h : evalWithAnswerFn (answer H) (validate a seed row A) with
  | none =>
    simp [cost,CheckpointForkStage.fork,CheckpointForkStage.resume,runLog_bind,runLog_withQueryLog,evalWithAnswerFn_withQueryLog,h]
  | some r =>
    let addr := st.val.address (row r).1
    let rest := (checkpoint H addr (validate a seed row A)).2
    let P := probe a seed row st addr rest
    have per (xs : Retry.Tape S n) : cost price H (fork a seed row A st n xs) =
        cost price H (validate a seed row A) + cost price H (firstChecked P n xs) := by
      simp only [cost,CheckpointForkStage.fork,CheckpointForkStage.resume,runLog_bind,evalWithAnswerFn_withQueryLog,runLog_withQueryLog,h,logged a seed row A st H r h,
        CheckpointCapture.resumeLog_eq,runLog_pure,List.append_nil,charge_append]
      rfl
    simp_rw [per,Nat.cast_add]
    rw [expect_add_distrib,Fintype.expect_const,search_mean]
    simp only [Option.map_some,Option.getD_some,retryCharge,P,cost,probe_log,addr,rest]

open CheckpointFinalEntry (Words)
variable (submitter : Submitter a seed) (blocks : HistoryRawPath.Blocks)

noncomputable def lastRead (pair : Option (CheckpointPredecessor.Pair a seed)) : ℕ :=
  match pair with
  | none => 0
  | some (r,_,_) =>
    let addr := HistoryAdaptiveFork.checkpoint a seed r.1
    price (addr,40) (H addr 40)

theorem extractor_mean (n : ℕ) :
    let first := validate a seed id submitter
    let pair := fun xs => (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id submitter n xs)).1
    (𝔼 xs : Retry.Tape Words n,
      (cost price H (CheckpointPredecessor.extract a seed submitter blocks n xs 0 0 PUnit.unit) : ℝ)) =
      (cost price H first : ℝ) + ((evalWithAnswerFn (answer H) first).map
        (retryCharge price H a seed id submitter (CheckpointFinalFork.stage a seed) n)).getD 0 +
        𝔼 xs, (lastRead price H a seed (pair xs) : ℝ) := by
  intro first pair
  have per (xs : Retry.Tape Words n) :
      cost price H (CheckpointPredecessor.extract a seed submitter blocks n xs 0 0 PUnit.unit) =
        cost price H (CheckpointFinalFork.fork a seed id submitter n xs) + lastRead price H a seed (pair xs) := by
    cases h : evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id submitter n xs) with
    | mk found count =>
      cases found with
      | none => simp [cost,CheckpointPredecessor.extract,runLog_bind,pair,h,lastRead]
      | some p =>
        obtain ⟨r,x,s⟩ := p
        simp [cost,CheckpointPredecessor.extract,runLog_bind,pair,h,lastRead,charge]
        rfl
  simp_rw [per,Nat.cast_add]
  rw [expect_add_distrib]
  exact congrArg (· + _) (fork_mean price H a seed id submitter (CheckpointFinalFork.stage a seed) n)

end ProtogaLattice.Exec.IVC.CheckpointReadWork
