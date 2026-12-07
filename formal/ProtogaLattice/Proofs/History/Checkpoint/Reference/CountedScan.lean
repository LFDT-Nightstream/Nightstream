import ProtogaLattice.Proofs.History.Checkpoint.Reference.EvidenceCost
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Label

/-! # Forward permutation calls through the first checked reference collision -/

namespace ProtogaLattice.Exec.IVC.CheckpointCountedReferenceScan
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Kind14History CheckpointChosenApplication
  CheckpointPermutation CheckpointHistoryReplay CheckpointReferenceReporter CheckpointBlockExposure
  CheckpointBlockWork OracleComp OracleSpec Finset Fintype CheckpointReferenceRetry
open scoped Classical BigOperators
local notation "world" => CheckpointDeployedWorld.world
variable (z : Seed) (B : Seed → Raw) (bytes : List Bool)
noncomputable def attempt (w : Seed) : OracleComp PermSpec (Option Result) := do
  let refBytes ← lift (B w)
  lift (CheckpointEvidenceCost.collision z w bytes refBytes)

theorem attempt_value (w : Seed) : evalWithAnswerFn (answers world) (attempt z B bytes w) =
    CheckpointCheckedReference.collision z w bytes ((B w).run world) := by
  simp only [attempt,evalWithAnswerFn_bind,lift_value]
  exact CheckpointEvidenceCost.collision_value ..

noncomputable def attemptBound (w : Seed) : ℝ :=
  cost (lift (B w)) + (((CheckpointEvidenceCost.candidate z w bytes ((B w).run world)).map
    (fun p => CheckpointEvidenceCost.evidenceCalls p.2)).getD 0 : ℕ)

theorem attempt_cost (w : Seed) : cost (attempt z B bytes w) ≤ attemptBound z B bytes w := by
  simp only [attemptBound,cost,attempt,forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value,List.length_append,Nat.cast_add]
  apply add_le_add_right
  rw [forward_lift]
  exact_mod_cast trace_bound _ ((CheckpointEvidenceCost.collision_calls ..).mapQuery _)

noncomputable def run (fallback : OracleComp PermSpec (Option Result)) :
    (n : ℕ) → Retry.Tape Seed n → OracleComp PermSpec (Option Result)
  | 0,_ => fallback
  | n+1,(w,ws) => do
    match ← attempt z B bytes w with
    | some e => return some e
    | none => run fallback n ws

theorem value (P : OracleComp PermSpec (Option Result)) (n : ℕ) (ws : Retry.Tape Seed n) :
    evalWithAnswerFn (answers world) (run z B bytes P n ws) =
      evalWithAnswerFn (answers world) (scan z B bytes P n ws) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨w,ws⟩ := ws
    simp only [run,scan,evalWithAnswerFn_bind,attempt_value,lift_value]
    cases CheckpointCheckedReference.collision z w bytes ((B w).run world) with
    | none => exact ih ws
    | some e => rfl

local notation "hit" => fun w => CheckpointCheckedReference.collision z w bytes (RoK.OracleComp.run (B w) world)

theorem scan_cost (P : OracleComp PermSpec (Option Result)) (n : ℕ) :
    (𝔼 ws : Retry.Tape Seed n, cost (run z B bytes P n ws)) =
      (𝔼 w : Seed, cost (attempt z B bytes w)) * Retry.calls (rate z B bytes) n + rate z B bytes ^ n * cost P := by
  induction n with
  | zero => simp [run,Retry.calls]
  | succ n ih =>
    rw [Retry.mean_step]
    have each (w : Seed) : (𝔼 ws : Retry.Tape Seed n, cost (run z B bytes P (n+1) (w,ws))) =
        cost (attempt z B bytes w) + (if (hit w).isNone then (1:ℝ) else 0) *
          ((𝔼 u : Seed, cost (attempt z B bytes u)) * Retry.calls (rate z B bytes) n + rate z B bytes ^ n * cost P) := by
      rw [←ih]
      cases h : hit w with
      | none => simp only [cost,run,forward_bind,RoK.OracleComp.trace_bind,forward_run,attempt_value,h,
          List.length_append,Nat.cast_add,expect_add_distrib,Fintype.expect_const,Option.isNone_none,ite_true,one_mul]
      | some e =>
        simp only [cost,run,forward_bind,RoK.OracleComp.trace_bind,forward_run,attempt_value,h,
          Option.isNone_some,Bool.false_eq_true,ite_false,zero_mul,add_zero,Fintype.expect_const]
        rw [List.length_append]; rfl
    simp_rw [each,expect_add_distrib,←expect_mul]
    change _ + rate z B bytes * _ = _
    rw [Retry.calls,pow_succ]
    ring

variable (schedule : ℕ → Limits) (cap : ℕ → ℕ) (A : Raw)
local notation "original" => RoK.OracleComp.run A world

noncomputable def report (n : ℕ) (ws : Retry.Tape Seed n) (bits : CheckpointRescuedFiles.Tape schedule) :
    OracleComp PermSpec (Option Result) := lift A >>= fun data =>
  run z B data (fallback z schedule cap A data bits) n ws

theorem report_value (n : ℕ) (ws : Retry.Tape Seed n) (bits : CheckpointRescuedFiles.Tape schedule) :
    evalWithAnswerFn (answers world) (report z B schedule cap A n ws bits) =
      evalWithAnswerFn (answers world) (CheckpointReferenceRetry.report z B schedule cap A n ws bits) := by
  simp only [report,CheckpointReferenceRetry.report,evalWithAnswerFn_bind,lift_value,value]

theorem report_calls (n : ℕ) (bits : CheckpointRescuedFiles.Tape schedule) :
    (𝔼 ws : Retry.Tape Seed n, cost (report z B schedule cap A n ws bits)) = cost (lift A) +
      ((𝔼 w : Seed, cost (attempt z B original w)) * Retry.calls (rate z B original) n +
        rate z B original ^ n * cost (fallback z schedule cap A original bits)) := by
  rw [←scan_cost]
  unfold report cost
  simp only [forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value,List.length_append,Nat.cast_add,
    expect_add_distrib,Fintype.expect_const]

theorem report_bound (n : ℕ) (bits : CheckpointRescuedFiles.Tape schedule) :
    (𝔼 ws : Retry.Tape Seed n, cost (report z B schedule cap A n ws bits)) ≤ cost (lift A) +
      ((𝔼 w : Seed, attemptBound z B original w) * Retry.calls (rate z B original) n +
        rate z B original ^ n * cost (fallback z schedule cap A original bits)) := by
  rw [report_calls]
  apply add_le_add_right
  apply add_le_add_left
  exact mul_le_mul_of_nonneg_right (expect_le_expect fun w _ => attempt_cost z B original w)
    (Retry.calls_nonneg (expect_nonneg fun _ _ => by split <;> norm_num) n)

noncomputable def success (n : ℕ) : ℝ :=
  𝔼 t : CheckpointBaseDriver.Coins schedule, 𝔼 b : (schedule 63).Tape, 𝔼 ws : Retry.Tape Seed n,
    win z (report z B schedule cap A n ws (t,b))

theorem success_eq (n : ℕ) :
    success z B schedule cap A n = CheckpointReferenceRetry.success z B schedule cap A n := by
  simp only [success,CheckpointReferenceRetry.success,win,report_value]

theorem seeded {T : Type} [Fintype T] (attack : Seed → T → Raw) (n : ℕ) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 t : T, ∑ d ∈ CheckpointChosenOutputMass.targets (fun z => (attack z t).run world),
        CheckpointLabelReplay.charge schedule cap (fun z => attack z t) n d) +
      𝔼 t : T, 𝔼 z : Seed, success z (fun w => attack w t) schedule cap (attack z t) n := by
  simpa only [success_eq] using CheckpointLabelReplay.seeded schedule cap n attack

end ProtogaLattice.Exec.IVC.CheckpointCountedReferenceScan
