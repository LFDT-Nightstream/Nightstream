import ProtogaLattice.Proofs.History.Checkpoint.Reference.Retry

/-! # Charging reference misses once per distinct false-acceptance label -/

namespace ProtogaLattice.Exec.IVC.CheckpointReferenceBuckets
open AdaptiveFoldGame Kind14History CheckpointChosenApplication CheckpointCrossApplication
  CheckpointReferenceRetry CheckpointChosenOutputMass CheckpointBlockWork CheckpointBlockExposure CheckpointPermutation OracleComp OracleSpec SeedLabelMass Finset Fintype
open scoped BigOperators Classical
variable (A : Seed → Raw)
local notation "world" => CheckpointDeployedWorld.world
local notation "bytes" => fun z => RoK.OracleComp.run (A z) world
local notation "labels" => output bytes
local notation "miss" => fun z => rate z A (bytes z)

theorem verified (z : Seed) (d : Label) (h : labels z = some d) :
    verifiedLabel z (bytes z) = some d := by
  unfold output at h
  split at h
  next falseFile =>
    obtain ⟨s,read,ok,_⟩ := decoded bytes z falseFile
    simpa only [verifiedLabel,read,Option.bind_eq_bind,Option.bind_some,ite_eq_left ok] using h
  next => cases h

noncomputable def ceiling (d : Label) : ℝ :=
  min 1 (1 - (𝔼 w : Seed, bucket labels w d) + 1/2^256)

theorem bucket_rate (z : Seed) (d : Label) (h : labels z = some d) : miss z ≤ ceiling A d := by
  apply le_min (expect_le univ_nonempty fun _ _ => by split <;> norm_num)
  apply (label_rate z A (bytes z) d (verified A z d h)).trans
  have less : (𝔼 w : Seed, bucket labels w d) ≤
      𝔼 w : Seed, if verifiedLabel w (bytes w) = some d then (1:ℝ) else 0 := by
    apply expect_le_expect
    intro w _
    unfold bucket
    split
    next hit => rw [ite_eq_left (verified A w d hit)]
    next => split <;> norm_num
  linarith only [less]

theorem bucket_loss (d : Label) (n : ℕ) :
    (𝔼 z : Seed, bucket labels z d * miss z ^ n) ≤ 1/((n:ℝ)+1) + 1/2^256 := by
  let m := 𝔼 z : Seed, bucket labels z d
  let r := ceiling A d
  have m1 : m ≤ 1 := expect_le univ_nonempty fun _ _ => by unfold bucket; split <;> norm_num
  have r0 : 0 ≤ r := le_min zero_le_one (by change 0 ≤ 1 - m + 1/2^256; linarith)
  have r1 : r ≤ 1 := min_le_left _ _
  have comp : m ≤ 1 - r + 1/2^256 := by
    have upper : r ≤ 1 - m + 1/2^256 := min_le_right _ _
    linarith
  have each (z : Seed) : bucket labels z d * miss z ^ n ≤ bucket labels z d * r^n := by
    by_cases h : labels z = some d
    · simp only [bucket,ite_eq_left h,one_mul]
      exact pow_le_pow_left₀ (expect_nonneg fun _ _ => by split <;> norm_num) (bucket_rate A z d h) n
    · simp [bucket,h]
  have avg := expect_le_expect (s := univ) fun z _ => each z
  rw [←expect_mul] at avg
  apply avg.trans
  have prod := mul_le_mul_of_nonneg_right comp (pow_nonneg r0 n)
  have atom := mul_le_mul_of_nonneg_left (pow_le_one₀ (n := n) r0 r1) (by norm_num : (0:ℝ) ≤ 1/2^256)
  have stop := HistoryJointOracle.weighted_exhaustion r0 r1 n
  change m * r^n ≤ _
  linarith only [prod,atom,stop,add_mul (1-r) (1/2^256) (r^n)]

attribute [local irreducible] output bad rate in
set_option maxRecDepth 4096 in
theorem partition (z : Seed) : (if bad bytes z then (1:ℝ) else 0) = ∑ d ∈ targets bytes, bucket labels z d := by
  rw [←split_score]
  by_cases h : bad bytes z
  · obtain ⟨d,hit⟩ := labeled bytes z h
    have mem : d ∈ targets bytes := mem_biUnion.mpr ⟨z,mem_univ _,Option.mem_toFinset.mpr hit⟩
    simp only [score,ite_eq_left h,ite_eq_left (show ∃ v ∈ targets bytes, labels z = some v from ⟨d,mem,hit⟩)]
  · simp [score,output,h]

attribute [local irreducible] bad output rate in
set_option maxRecDepth 4096 in
theorem false_misses (n : ℕ) :
    (𝔼 z : Seed, (if bad bytes z then (1:ℝ) else 0) * miss z ^ n) ≤
      ((targets bytes).card : ℝ) * (1/((n:ℝ)+1) + 1/2^256) := by
  simp_rw [partition A,sum_mul,expect_sum_comm]
  exact (sum_le_sum fun d _ => bucket_loss A d n).trans_eq (by rw [sum_const,nsmul_eq_mul])

noncomputable def report (z : Seed) (n : ℕ) (ws : HistoryAdaptiveFork.ChosenFile.Retry.Tape Seed n) :=
  lift (A z) >>= fun data => scan z A data (pure none) n ws

theorem report_success (z : Seed) (n : ℕ) :
    (𝔼 ws, win z (report A z n ws)) = 1 - miss z ^ n := by
  have eqn := scan_success z A (bytes z) (pure none) n
  have zero : win z (pure none) = 0 := ite_eq_right id
  rw [zero,mul_zero,add_zero] at eqn
  simpa only [report,win,evalWithAnswerFn_bind,lift_value] using eqn

theorem fixed_tape (n : ℕ) :
    (𝔼 z : Seed, if FalseFile z (A z) then (1:ℝ) else 0) ≤
      ((targets bytes).card : ℝ) * (1/((n:ℝ)+1) + 1/2^256) + 𝔼 z : Seed, 𝔼 ws, win z (report A z n ws) := by
  have each (z : Seed) : (if bad bytes z then (1:ℝ) else 0) ≤
      (if bad bytes z then (1:ℝ) else 0) * miss z ^ n + 𝔼 ws, win z (report A z n ws) := by
    rw [report_success]
    have lo : 0 ≤ miss z := expect_nonneg fun _ _ => by split <;> norm_num
    have hi : miss z ≤ 1 := expect_le univ_nonempty fun _ _ => by split <;> norm_num
    split <;> simp [pow_le_one₀ (n := n) lo hi]
  have avg := expect_le_expect (s := univ) fun z _ => each z
  rw [expect_add_distrib] at avg
  exact avg.trans (add_le_add_left (false_misses A n) _)

theorem seeded {T : Type} [Fintype T] (attack : Seed → T → Raw) (n : ℕ) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 t : T, ((targets (fun z => (attack z t).run world)).card : ℝ)) * (1/((n:ℝ)+1) + 1/2^256) +
      𝔼 t : T, 𝔼 z : Seed, 𝔼 ws, win z (report (fun w => attack w t) z n ws) := by
  rw [expect_comm]
  have avg := expect_le_expect (s := univ) fun t _ => fixed_tape (fun z => attack z t) n
  simpa only [expect_add_distrib,←expect_mul] using avg

theorem queries (z : Seed) (n : ℕ) :
    (𝔼 ws, cost (report A z n ws)) = cost (lift (A z)) +
      (𝔼 w : Seed, cost (lift (A w))) * HistoryAdaptiveFork.ChosenFile.Retry.calls (miss z) n := by
  have rest := scan_cost z A (bytes z) (pure none) n
  have zero : cost (pure none : OracleComp PermSpec (Option CheckpointReferenceReporter.Result)) = 0 := by rfl
  rw [zero,mul_zero,add_zero] at rest
  unfold report cost
  simp only [forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value,List.length_append,Nat.cast_add,
    expect_add_distrib,Fintype.expect_const]
  exact congrArg (_ + ·) rest

end ProtogaLattice.Exec.IVC.CheckpointReferenceBuckets
