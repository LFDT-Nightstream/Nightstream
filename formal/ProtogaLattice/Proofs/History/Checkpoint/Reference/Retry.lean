import ProtogaLattice.Proofs.History.Checkpoint.Reference.Checked

/-! # Stopping at the first checked collision among independent reference seeds -/

namespace ProtogaLattice.Exec.IVC.CheckpointReferenceRetry
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Kind14History CheckpointChosenApplication
  CheckpointPermutation CheckpointHistoryReplay CheckpointReferenceReporter CheckpointBlockExposure
  CheckpointBlockWork OracleComp OracleSpec Finset Fintype
open scoped Classical BigOperators
local notation "world" => CheckpointDeployedWorld.world
local notation "O" => RoK.PermQuery.answer world
variable (z : Seed) (B : Seed → Raw) (bytes : List Bool)

noncomputable def scan (fallback : OracleComp PermSpec (Option Result)) :
    (n : ℕ) → Retry.Tape Seed n → OracleComp PermSpec (Option Result)
  | 0,_ => fallback
  | n+1,(w,ws) => do
    let refBytes ← lift (B w)
    match CheckpointCheckedReference.collision z w bytes refBytes with
    | some e => return some e
    | none => scan fallback n ws

local notation "hit" => fun w => CheckpointCheckedReference.collision z w bytes (RoK.OracleComp.run (B w) world)

noncomputable def rate : ℝ := 𝔼 w : Seed, if (hit w).isNone then (1:ℝ) else 0

def verifiedLabel (z : Seed) (bytes : List Bool) : Option CheckpointCrossApplication.Label := do
  let s ← Kind14Arguments.decode bytes
  if Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () then CheckpointCrossApplication.label s z
  else none

theorem label_rate (v : CheckpointCrossApplication.Label) (original : verifiedLabel z bytes = some v) :
    rate z B bytes ≤ 1 - (𝔼 w : Seed, if verifiedLabel w ((B w).run world) = some v then (1:ℝ) else 0) +
      1/2^256 := by
  have decode (w : Seed) (data : List Bool) (ok : verifiedLabel w data = some v) :
      ∃ s, Kind14Arguments.decode data = some s ∧ CheckpointReferenceFiles.accepted s w ∧
        CheckpointCrossApplication.label s w = some v := by
    unfold verifiedLabel at ok
    obtain ⟨s,read,h⟩ := Option.bind_eq_some_iff.mp ok
    split at h
    next valid => exact ⟨s,read,valid,h⟩
    next => cases h
  obtain ⟨s,read,ok,label⟩ := decode z bytes original
  have each (w : Seed) : (if (hit w).isNone then (1:ℝ) else 0) ≤
      1 - (if verifiedLabel w ((B w).run world) = some v then 1 else 0) + (if z = w then 1 else 0) := by
    by_cases other : verifiedLabel w ((B w).run world) = some v
    · rw [ite_eq_left other]
      by_cases eqn : z = w
      · rw [ite_eq_left eqn]; split <;> norm_num
      · obtain ⟨t,refRead,refOK,otherLabel⟩ := decode w _ other
        have found := CheckpointCheckedReference.matched s t z w bytes _ read refRead eqn v label otherLabel ok refOK
        cases res : hit w <;> simp [res,eqn] at found ⊢
    · rw [ite_eq_right other]; split <;> split <;> norm_num
  have avg := expect_le_expect (s := univ) fun w _ => each w
  simpa only [rate,expect_add_distrib,expect_sub_distrib,Fintype.expect_const,CheckpointSeedBinding.seed_atom] using avg

noncomputable def win (P : OracleComp PermSpec (Option Result)) : ℝ :=
  if Wins z (evalWithAnswerFn (answers world) P) then 1 else 0

theorem scan_success (P : OracleComp PermSpec (Option Result)) (n : ℕ) :
    (𝔼 ws : Retry.Tape Seed n, win z (scan z B bytes P n ws)) =
      1 - rate z B bytes ^ n + rate z B bytes ^ n * win z P := by
  induction n with
  | zero => simp [scan]
  | succ n ih =>
    rw [Retry.mean_step]
    have each (w : Seed) : (𝔼 ws : Retry.Tape Seed n, win z (scan z B bytes P (n+1) (w,ws))) =
        1 - (if (hit w).isNone then (1:ℝ) else 0) +
        (if (hit w).isNone then (1:ℝ) else 0) * (1 - rate z B bytes ^ n + rate z B bytes ^ n * win z P) := by
      cases h : hit w with
      | none => simpa only [win,scan,evalWithAnswerFn_bind,lift_value,h,Option.isNone_none,ite_true,sub_self,zero_add,one_mul] using ih
      | some e =>
        have ok := CheckpointCheckedReference.checked z w bytes _ e h
        simp [win,scan,evalWithAnswerFn_bind,lift_value,h,ok]
    simp_rw [each,expect_add_distrib,expect_sub_distrib,←expect_mul,Fintype.expect_const]
    change 1 - rate z B bytes + rate z B bytes * _ = _
    rw [pow_succ]
    ring

noncomputable def cost {α : Type} (P : OracleComp PermSpec α) : ℝ := ((forward P).trace O).length

theorem scan_cost (P : OracleComp PermSpec (Option Result)) (n : ℕ) :
    (𝔼 ws : Retry.Tape Seed n, cost (scan z B bytes P n ws)) =
      (𝔼 w : Seed, cost (lift (B w))) * Retry.calls (rate z B bytes) n + rate z B bytes ^ n * cost P := by
  induction n with
  | zero => simp [scan,Retry.calls]
  | succ n ih =>
    rw [Retry.mean_step]
    have each (w : Seed) : (𝔼 ws : Retry.Tape Seed n, cost (scan z B bytes P (n+1) (w,ws))) =
        cost (lift (B w)) + (if (hit w).isNone then (1:ℝ) else 0) *
          ((𝔼 u : Seed, cost (lift (B u))) * Retry.calls (rate z B bytes) n + rate z B bytes ^ n * cost P) := by
      rw [←ih]
      cases h : hit w with
      | none => simp only [cost,scan,forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value,h,
          List.length_append,Nat.cast_add,expect_add_distrib,Fintype.expect_const,Option.isNone_none,ite_true,one_mul]
      | some e =>
        simp only [cost,scan,forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value,h,
          Option.isNone_some,Bool.false_eq_true,ite_false,zero_mul,add_zero,Fintype.expect_const]
        rw [List.length_append]; rfl
    simp_rw [each,expect_add_distrib,←expect_mul]
    change _ + rate z B bytes * _ = _
    rw [Retry.calls,pow_succ]
    ring

variable (schedule : ℕ → Limits) (cap : ℕ → ℕ) (A : Raw)
local notation "original" => RoK.OracleComp.run A world

noncomputable def fallback (bytes : List Bool) (bits : CheckpointRescuedFiles.Tape schedule) :=
  Option.map (Sum.inr : CheckpointChosenApplication.Evidence → Result) <$> CheckpointRescuedFiles.selected schedule cap z A bytes bits

noncomputable def report (n : ℕ) (ws : Retry.Tape Seed n) (bits : CheckpointRescuedFiles.Tape schedule) :
    OracleComp PermSpec (Option Result) := lift A >>= fun bytes =>
  scan z B bytes (fallback z schedule cap A bytes bits) n ws

noncomputable def success (n : ℕ) : ℝ :=
  𝔼 t : CheckpointBaseDriver.Coins schedule, 𝔼 b : (schedule 63).Tape, 𝔼 ws : Retry.Tape Seed n,
    win z (report z B schedule cap A n ws (t,b))

theorem success_eq (n : ℕ) : success z B schedule cap A n =
    1 - rate z B original ^ n + rate z B original ^ n * CheckpointRescuedFiles.success schedule cap z A := by
  have atBits (bits : CheckpointRescuedFiles.Tape schedule) :
      (𝔼 ws : Retry.Tape Seed n, win z (report z B schedule cap A n ws bits)) =
        1 - rate z B original ^ n + rate z B original ^ n *
          win z (fallback z schedule cap A original bits) := by
    simpa only [win,report,evalWithAnswerFn_bind,lift_value] using
      scan_success z B original (fallback z schedule cap A original bits) n
  unfold success CheckpointRescuedFiles.success
  simp_rw [atBits,expect_add_distrib,Fintype.expect_const,←mul_expect]
  simp only [fallback,win,evalWithAnswerFn_map,fallback_win,CheckpointRescuedFiles.report,evalWithAnswerFn_bind,lift_value]

theorem seeded {T : Type} [Fintype T] [Nonempty T] (attack : Seed → T → Raw) (n : ℕ) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Seed, 𝔼 t : T, (rate z (fun w => attack w t) ((attack z t).run world))^n *
        CheckpointRescuedFiles.replayLoss schedule cap z (attack z t)) +
      𝔼 z : Seed, 𝔼 t : T, success z (fun w => attack w t) schedule cap (attack z t) n := by
  simp_rw [←expect_add_distrib]
  apply expect_le_expect fun z _ => expect_le_expect fun t _ => ?_
  let A := attack z t
  let B := fun w => attack w t
  let u := rate z B (A.run world)
  have pos : 0 ≤ u := expect_nonneg fun _ _ => by split <;> norm_num
  have hi : u ≤ 1 := expect_le univ_nonempty fun _ _ => by split <;> norm_num
  have keep : u^n ≤ 1 := pow_le_one₀ pos hi
  have weight := pow_nonneg pos n
  rw [success_eq]
  by_cases bad : FalseFile z A
  · rw [ite_eq_left bad]
    have h := mul_le_mul_of_nonneg_left (CheckpointRescuedFiles.false_file schedule cap z A bad) weight
    linarith only [h]
  · rw [ite_eq_right bad]
    have h := mul_nonneg weight (CheckpointRescuedFiles.nonneg schedule cap z A)
    linarith only [keep,h]

theorem queries (n : ℕ) (bits : CheckpointRescuedFiles.Tape schedule) :
    (𝔼 ws : Retry.Tape Seed n, cost (report z B schedule cap A n ws bits)) = cost (lift A) +
      ((𝔼 w : Seed, cost (lift (B w))) * Retry.calls (rate z B original) n +
        rate z B original ^ n * cost (fallback z schedule cap A original bits)) := by
  rw [←scan_cost]
  unfold report cost
  simp only [forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value,List.length_append,Nat.cast_add,
    expect_add_distrib,Fintype.expect_const]

end ProtogaLattice.Exec.IVC.CheckpointReferenceRetry
