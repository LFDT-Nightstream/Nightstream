import ProtogaLattice.Proofs.History.Checkpoint.Reference.Buckets
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Restart.Reporter

/-! # Cross-seed collision search on the false-file replay residual -/

namespace ProtogaLattice.Exec.IVC.CheckpointResidualBuckets
open AdaptiveFoldGame Kind14History CheckpointChosenApplication CheckpointHistoryReplay CheckpointPermutation
  CheckpointReferenceRetry CheckpointChosenOutputMass SeedLabelMass Finset Fintype
open scoped BigOperators Classical

variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (A : Seed → Raw)
local notation "bytes" => fun z => RoK.OracleComp.run (A z) CheckpointDeployedWorld.world
local notation "rest" => fun z => CheckpointRestartReporter.falseResidual schedule cap attempts z (A z)
local notation "miss" => fun z => rate z A (bytes z)
local notation "stateWin" => CheckpointReachedAccumulator.atDomain HashDomain.state
local notation "vectorWin" => keySolutionWins 17 (2^19) Params.v1.chainMSIS

private theorem residual_nonnegative (z : Seed) (B : Raw) (d : ℕ) :
    0 ≤ CheckpointRestartReporter.residual schedule cap attempts z d B := by
  induction d generalizing B with
  | zero => exact le_rfl
  | succ d ih =>
    apply add_nonneg (CheckpointRestartLoss.replay_nonneg ..)
    apply expect_nonneg; intro b _
    dsimp only; split
    · split
      · exact ih _
      · norm_num
    · exact le_rfl

private theorem residual_bounds (z : Seed) :
    0 ≤ rest z ∧ rest z ≤ (if bad bytes z then (1:ℝ) else 0) := by
  unfold CheckpointRestartReporter.falseResidual
  change 0 ≤ (if bad bytes z then _ else _) ∧ _
  by_cases h : bad bytes z
  · simp only [show FalseFile z (A z) ↔ bad bytes z from Iff.rfl,ite_eq_left h]
    exact ⟨le_min zero_le_one (residual_nonnegative ..),min_le_left ..⟩
  · simp only [show FalseFile z (A z) ↔ bad bytes z from Iff.rfl,ite_eq_right h,le_refl,and_self]

noncomputable def verifiedMass (d : CheckpointCrossApplication.Label) : ℝ :=
  𝔼 w : Seed, if verifiedLabel w (bytes w) = some d then (1:ℝ) else 0

noncomputable def missCeiling (d : CheckpointCrossApplication.Label) : ℝ :=
  min 1 (1 - verifiedMass A d + 1/2^256)

private theorem miss_le (z : Seed) (d : CheckpointCrossApplication.Label) (h : output bytes z = some d) :
    miss z ≤ missCeiling A d :=
  le_min (expect_le univ_nonempty fun _ _ => by split <;> norm_num)
    (label_rate z A (bytes z) d (CheckpointReferenceBuckets.verified A z d h))

noncomputable def remaining (n : ℕ) : ℝ :=
  ∑ d ∈ targets bytes,
    (𝔼 z : Seed, bucket (output bytes) z d * rest z) * missCeiling A d ^ n

theorem residual_after (n : ℕ) : (𝔼 z : Seed, rest z * miss z ^ n) ≤ remaining schedule cap attempts A n := by
  have partition (z : Seed) : rest z = ∑ d ∈ targets bytes, bucket (output bytes) z d * rest z := by
    rw [←sum_mul,←CheckpointReferenceBuckets.partition A z]
    by_cases h : bad bytes z
    · rw [ite_eq_left h,one_mul]
    · have b := residual_bounds schedule cap attempts A z
      rw [ite_eq_right h] at b ⊢
      rw [le_antisymm b.2 b.1,zero_mul]
  calc
    _ = 𝔼 z : Seed, ∑ d ∈ targets bytes, (bucket (output bytes) z d * rest z) * miss z ^ n := by
      apply expect_congr rfl; intro z _
      rw [←sum_mul,←partition]
    _ = ∑ d ∈ targets bytes, 𝔼 z : Seed, (bucket (output bytes) z d * rest z) * miss z ^ n := expect_sum_comm ..
    _ ≤ _ := by
      apply sum_le_sum; intro d _
      rw [expect_mul]
      apply expect_le_expect; intro z _
      by_cases h : output bytes z = some d
      · simp only [bucket,ite_eq_left h,one_mul]
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (expect_nonneg fun _ _ => by split <;> norm_num)
          (miss_le A z d h) n) (residual_bounds schedule cap attempts A z).1
      · simp [bucket,h]

noncomputable def primitiveSuccess (z : Seed) :=
  CheckpointRestartReporter.success schedule cap attempts z CheckpointPrimitiveReports.hashBytes stateWin 64 (A z) +
  CheckpointRestartReporter.success schedule cap attempts z CheckpointPrimitiveReports.vectorBytes vectorWin 64 (A z)

noncomputable def referenceSuccess (z : Seed) (n : ℕ) :=
  𝔼 ws, win z (CheckpointReferenceBuckets.report A z n ws)

theorem fixed_tape (n : ℕ) :
    (𝔼 z : Seed, if FalseFile z (A z) then (1:ℝ) else 0) ≤ remaining schedule cap attempts A n +
      𝔼 z : Seed, (referenceSuccess A z n + miss z ^ n * primitiveSuccess schedule cap attempts A z) := by
  have point (z : Seed) :
      (if FalseFile z (A z) then (1:ℝ) else 0) ≤ rest z * miss z ^ n +
        (referenceSuccess A z n + miss z ^ n * primitiveSuccess schedule cap attempts A z) := by
    have splitBound := CheckpointRestartReporter.false_residual_bound schedule cap attempts z (A z)
    rw [add_assoc] at splitBound
    change _ ≤ rest z + primitiveSuccess schedule cap attempts A z at splitBound
    have m0 : 0 ≤ miss z := expect_nonneg fun _ _ => by split <;> norm_num
    have m1 : miss z ≤ 1 := expect_le univ_nonempty fun _ _ => by split <;> norm_num
    have yes := mul_le_mul_of_nonneg_left splitBound (pow_nonneg m0 n)
    have lo : 0 ≤ 1 - miss z ^ n := sub_nonneg.mpr (pow_le_one₀ m0 m1)
    rw [referenceSuccess,CheckpointReferenceBuckets.report_success]
    rw [mul_add,mul_comm (miss z ^ n) (rest z)] at yes
    by_cases bad : FalseFile z (A z) <;> simp only [bad,ite_true,ite_false,mul_one,mul_zero] at yes ⊢ <;> linarith only [yes,lo]
  apply (expect_le_expect (s := univ) (fun z _ => point z)).trans
  rw [expect_add_distrib]
  exact add_le_add_left (residual_after schedule cap attempts A n) _

theorem seeded {T : Type} [Fintype T] (attack : Seed → T → Raw) (n : ℕ) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      𝔼 t : T, let B := fun w => attack w t
        remaining schedule cap attempts B n + 𝔼 z : Seed, (referenceSuccess B z n +
          rate z B ((B z).run CheckpointDeployedWorld.world) ^ n * primitiveSuccess schedule cap attempts B z) := by
  rw [expect_comm]
  exact expect_le_expect fun t _ => fixed_tape schedule cap attempts (fun w => attack w t) n

open CheckpointBlockExposure OracleSpec OracleComp HistoryAdaptiveFork.ChosenFile
local notation "pinned" => CheckpointDeployedWorld.world
local notation "O" => RoK.PermQuery.answer pinned
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts
abbrev Result := CheckpointReferenceReporter.Result ⊕ Option Evidence

noncomputable def program (z : Seed) (n : ℕ) (ws : Retry.Tape Seed n) (t : Retry.Tape coins 64) :
    RoK.SelectedCheckpoint.Program Block Result :=
  (forward (CheckpointReferenceBuckets.report A z n ws)).bind fun out =>
    match out with
    | some ref => .pure (.inl ref)
    | none => Sum.inr <$> CheckpointRestartReporter.scan schedule cap attempts z 64 (A z) t

private noncomputable def credit (z : Seed) : Result → ℝ
  | .inl ref => if CheckpointReferenceReporter.Wins z (some ref) then 1 else 0
  | .inr e =>
    (if stateWin (List.ofFn z) (CheckpointPrimitiveReports.hashBytes e) then 1 else 0) +
    (if vectorWin (List.ofFn z) (CheckpointPrimitiveReports.vectorBytes e) then 1 else 0)

def Wins (z : Seed) : Result → Prop
  | .inl ref => CheckpointReferenceReporter.Wins z (some ref)
  | .inr e => stateWin (List.ofFn z) (CheckpointPrimitiveReports.hashBytes e) ∨
      vectorWin (List.ofFn z) (CheckpointPrimitiveReports.vectorBytes e)

private theorem credit_eq (z : Seed) (out : Result) : credit z out = if Wins z out then 1 else 0 := by
  cases out with
  | inl ref => rfl
  | inr e =>
    have noVec : ¬vectorWin (List.ofFn z) [] := by
      intro win
      have h := seeded_solution_length _ _ win
      contradiction
    have noHash : ¬stateWin (List.ofFn z) [] := by
      rintro ⟨_,p,read,_⟩
      change none = some p at read
      cases read
    cases e with
    | none => simp only [credit,Wins,CheckpointPrimitiveReports.hashBytes,CheckpointPrimitiveReports.vectorBytes,noHash,noVec,
        ite_false,false_or,add_zero]
    | some pair =>
      obtain ⟨key,h|v⟩ := pair
      · simp only [credit,Wins,CheckpointPrimitiveReports.vectorBytes,noVec,or_false,ite_false,add_zero]
      · simp only [credit,Wins,CheckpointPrimitiveReports.hashBytes,noHash,false_or,ite_false,zero_add]

private theorem checked_scan (z : Seed) (data : List Bool) (n : ℕ) (ws : Retry.Tape Seed n) (ref : CheckpointReferenceReporter.Result)
    (hit : evalWithAnswerFn (answers pinned) (scan z A data (pure none) n ws) = some ref) :
    CheckpointReferenceReporter.Wins z (some ref) := by
  induction n with
  | zero => cases hit
  | succ n ih =>
    obtain ⟨w,ws⟩ := ws
    simp only [scan,evalWithAnswerFn_bind,lift_value] at hit
    cases tried : CheckpointCheckedReference.collision z w data (bytes w) with
    | none => exact ih ws (by simpa only [tried] using hit)
    | some e =>
      have eq : e = ref := Option.some.inj (by simpa only [tried,evalWithAnswerFn_pure] using hit)
      exact eq ▸ CheckpointCheckedReference.checked z w data _ e tried

private theorem program_mean (z : Seed) (n : ℕ) :
    (𝔼 ws, 𝔼 t, credit z ((program schedule cap attempts A z n ws t).run O)) =
      referenceSuccess A z n + miss z ^ n * primitiveSuccess schedule cap attempts A z := by
  let R := fun ws => CheckpointReferenceBuckets.report A z n ws
  let fallback := primitiveSuccess schedule cap attempts A z
  have each (ws : Retry.Tape Seed n) :
      (𝔼 t, credit z ((program schedule cap attempts A z n ws t).run O)) =
        win z (R ws) + (1 - win z (R ws)) * fallback := by
    simp only [program,RoK.OracleComp.run_bind,forward_run]
    cases hit : evalWithAnswerFn (answers pinned) (R ws) with
    | some ref =>
      have valid := checked_scan A z (bytes z) n ws ref (by
        simpa only [R,CheckpointReferenceBuckets.report,evalWithAnswerFn_bind,lift_value] using hit)
      simp only [R] at hit
      simp only [R,win,hit,RoK.OracleComp.run_pure',credit,ite_eq_left valid,Fintype.expect_const]
      ring
    | none =>
      simp only [R] at hit
      simp only [R,win,hit,RoK.OracleComp.run_map,credit,show ¬CheckpointReferenceReporter.Wins z none from id,
        ite_false,sub_zero,one_mul,zero_add,expect_add_distrib]
      simp only [fallback,primitiveSuccess,CheckpointRestartReporter.success,CheckpointRestartReporter.program,RoK.OracleComp.run_map]
  simp_rw [each]
  rw [expect_add_distrib,←expect_mul,expect_sub_distrib,Fintype.expect_const]
  change referenceSuccess A z n + (1 - (𝔼 ws, win z (R ws))) * fallback = _
  rw [show (𝔼 ws, win z (R ws)) = 1 - miss z ^ n from CheckpointReferenceBuckets.report_success A z n]
  ring

theorem program_seeded {T : Type} [Fintype T] (attack : Seed → T → Raw) (n : ℕ) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      𝔼 t : T, let B := fun w => attack w t
        remaining schedule cap attempts B n +
          𝔼 z : Seed, 𝔼 ws, 𝔼 tape, if Wins z ((program schedule cap attempts B z n ws tape).run O) then (1:ℝ) else 0 := by
  simpa only [←credit_eq,program_mean] using seeded schedule cap attempts attack n

theorem program_calls (z : Seed) (n S : ℕ) (bound : (A z).QueryBound S) (t : Retry.Tape coins 64) :
    let N := ∑ j ∈ range 64, attempts j * cap j
    (𝔼 ws, (((program schedule cap attempts A z n ws t).trace O).length : ℝ)) ≤
      cost (lift (A z)) + (𝔼 w : Seed, cost (lift (A w))) * Retry.calls (miss z) n +
        miss z ^ n * (64 * (2*S + 64*N + 330) : ℕ) := by
  intro N
  let M := 64 * (2*S + 64*N + 330)
  let R := fun ws => CheckpointReferenceBuckets.report A z n ws
  have each (ws : Retry.Tape Seed n) :
      (((program schedule cap attempts A z n ws t).trace O).length : ℝ) ≤
        cost (R ws) + (1 - win z (R ws)) * M := by
    rw [program,RoK.OracleComp.trace_bind,List.length_append,Nat.cast_add,forward_run]
    change cost (R ws) + _ ≤ _
    apply add_le_add_right
    cases hit : evalWithAnswerFn (answers pinned) (R ws) with
    | some ref =>
      have valid := checked_scan A z (bytes z) n ws ref (by simpa only
        [R,CheckpointReferenceBuckets.report,evalWithAnswerFn_bind,lift_value] using hit)
      simp only [R] at hit
      simp only [win,R,hit,RoK.OracleComp.trace_pure,List.length_nil,Nat.cast_zero,ite_eq_left valid,
        sub_self,zero_mul,le_refl]
    | none =>
      simp only [R] at hit
      simp only [win,R,hit,RoK.OracleComp.trace_map,show ¬CheckpointReferenceReporter.Wins z none from id,
        ite_false,sub_zero,one_mul]
      exact_mod_cast trace_bound O (CheckpointRestartReporter.calls schedule cap attempts z 64 (A z) t S bound)
  have avg := expect_le_expect (s := univ) fun ws _ => each ws
  rw [expect_add_distrib,←expect_mul,expect_sub_distrib,Fintype.expect_const,
    CheckpointReferenceBuckets.report_success A z n,CheckpointReferenceBuckets.queries A z n] at avg
  simpa only [sub_sub_cancel] using avg

theorem mean_calls (A : Kind14History.Seed → CheckpointChosenApplication.Raw)
    (z : Kind14History.Seed) (n S : ℕ) (bound : (A z).QueryBound S) :
    let p := CheckpointDeployedWorld.world
    let r := rate z A ((A z).run p)
    let N := ∑ j ∈ Finset.range 64, attempts j * cap j
    (𝔼 t, 𝔼 ws, (((program schedule cap attempts A z n ws t).trace
      (RoK.PermQuery.answer p)).length : ℝ)) ≤
      cost (lift (A z)) + (𝔼 w : Kind14History.Seed, cost (lift (A w))) * Retry.calls r n +
        r ^ n * (64 * (2*S + 64*N + 330) : ℕ) :=
  Finset.expect_le Finset.univ_nonempty fun t _ => program_calls schedule cap attempts A z n S bound t

end ProtogaLattice.Exec.IVC.CheckpointResidualBuckets
