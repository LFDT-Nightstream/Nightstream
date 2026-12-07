import ProtogaLattice.Proofs.History.Checkpoint.Reference.Buckets

/-! # Capped history replay loss within each false-acceptance label -/

namespace ProtogaLattice.Exec.IVC.CheckpointLabelReplay
open AdaptiveFoldGame Kind14History CheckpointChosenApplication CheckpointHistoryReplay CheckpointReferenceRetry
  CheckpointChosenOutputMass SeedLabelMass CheckpointCrossApplication Finset Fintype
open scoped BigOperators Classical
variable (schedule : ℕ → Limits) (cap : ℕ → ℕ) (A : Seed → Raw) (n : ℕ)
local notation "world" => CheckpointDeployedWorld.world
local notation "bytes" => fun z => RoK.OracleComp.run (A z) world
local notation "labels" => output bytes
local notation "u" => fun z => rate z A (bytes z)
local notation "loss" => fun z => CheckpointRescuedFiles.replayLoss schedule cap z (A z)

noncomputable def charge (d : Label) : ℝ :=
  min (1/((n:ℝ)+1) + 1/2^256) (𝔼 z : Seed, bucket labels z d * u z ^ n * min 1 (loss z))

theorem per_label (d : Label) :
    (𝔼 z : Seed, bucket labels z d * u z ^ n * min 1 (loss z)) ≤ charge schedule cap A n d := by
  apply le_min _ le_rfl
  apply le_trans _ (CheckpointReferenceBuckets.bucket_loss A d n)
  apply expect_le_expect
  intro z _
  have b : 0 ≤ bucket labels z d := by unfold bucket; split <;> norm_num
  have r : 0 ≤ u z := expect_nonneg fun _ _ => by split <;> norm_num
  exact mul_le_of_le_one_right (mul_nonneg b (pow_nonneg r n)) (min_le_left ..)

theorem point (z : Seed) :
    (if FalseFile z (A z) then (1:ℝ) else 0) ≤
      (if bad bytes z then (1:ℝ) else 0) * u z ^ n * min 1 (loss z) + success z A schedule cap (A z) n := by
  have lo : 0 ≤ u z := expect_nonneg fun _ _ => by split <;> norm_num
  have weight := pow_nonneg lo n
  have prob : 0 ≤ CheckpointRescuedFiles.success schedule cap z (A z) :=
    expect_nonneg fun _ _ => expect_nonneg fun _ _ => by split <;> norm_num
  by_cases h : FalseFile z (A z)
  · change bad bytes z at h
    change (if bad bytes z then (1:ℝ) else 0) ≤ _
    rw [ite_eq_left h,one_mul,success_eq]
    have enough : 1 ≤ min 1 (loss z) + CheckpointRescuedFiles.success schedule cap z (A z) := by
      rw [← min_add_add_right]
      exact le_min (by linarith) (CheckpointRescuedFiles.false_file schedule cap z (A z) h)
    have scaled := mul_le_mul_of_nonneg_left enough weight
    linarith only [scaled]
  · have no : ¬bad bytes z := h
    rw [ite_eq_right h,ite_eq_right no,zero_mul,zero_mul,zero_add]
    exact expect_nonneg fun _ _ => expect_nonneg fun _ _ => expect_nonneg fun _ _ => by unfold win; split <;> norm_num

theorem fixed :
    (𝔼 z : Seed, if FalseFile z (A z) then (1:ℝ) else 0) ≤
      (∑ d ∈ targets bytes, charge schedule cap A n d) + 𝔼 z : Seed, success z A schedule cap (A z) n := by
  have avg := expect_le_expect (s := univ) fun z _ => point schedule cap A n z
  rw [expect_add_distrib] at avg
  apply avg.trans
  apply add_le_add_left
  simp_rw [CheckpointReferenceBuckets.partition A,sum_mul,expect_sum_comm]
  exact sum_le_sum fun d _ => per_label schedule cap A n d

theorem seeded {T : Type} [Fintype T] (attack : Seed → T → Raw) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 t : T, ∑ d ∈ targets (fun z => (attack z t).run world), charge schedule cap (fun z => attack z t) n d) +
      𝔼 t : T, 𝔼 z : Seed, success z (fun w => attack w t) schedule cap (attack z t) n := by
  rw [expect_comm]
  have avg := expect_le_expect (s := univ) fun t _ => fixed schedule cap (fun z => attack z t) n
  simpa only [expect_add_distrib] using avg

end ProtogaLattice.Exec.IVC.CheckpointLabelReplay
