import ProtogaLattice.Proofs.History.Checkpoint.Replay.VerifierCharge

/-! # First accepting reply at a resampled final challenge

Akita (ePrint 2026/1983), Appendix E.2, binary extraction stage. -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.FinalResponse

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Finset Fintype RoK ChallengeWords
open scoped Classical BigOperators
attribute [local irreducible] fieldChallenges Params.nega64ChallengeSet

variable (accept : Word → Bool) (m : ℕ)

noncomputable def same (x y : Word) : Bool := decide (ringValue y = ringValue x)

theorem same_le (x : Word) : badMass accept (same x) ≤ 1/5^64 := by
  have h := ringValue_le {ringValue x} 1 (le_of_eq (card_singleton _))
  rw [Nat.cast_one] at h
  refine le_trans (expect_le_expect fun y _ => ?_) h
  simp only [miss,same,decide_eq_true_eq,mem_singleton]
  split
  · exact le_rfl
  · split <;> norm_num

theorem accepted_mass :
    (𝔼 x, if accept x then (1:ℝ) else 0) = 1 - rejects accept := by
  have eq : (𝔼 x, if accept x then (1:ℝ) else 0) =
      𝔼 x, (1 - (if accept x then (0:ℝ) else 1)) := by
    refine expect_congr rfl fun i _ => ?_
    split <;> norm_num
  simpa only [rejects,expect_sub_distrib,Fintype.expect_const] using eq

noncomputable def deficit (x : Word) : ℝ :=
  if accept x then 𝔼 t : Tape Word m, miss (same x) (search accept m t).1 else 0

noncomputable def work (x : Word) : ℝ :=
  if accept x then 𝔼 t : Tape Word m, ((search accept m t).2:ℝ) else 0

noncomputable def penalty (m : ℕ) : ℝ := 1/5^64 + 1/((m:ℝ)+1)

theorem deficit_le : (𝔼 x, deficit accept m x) ≤ penalty m := by
  let r := rejects accept
  have lo : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
  have hi : r ≤ 1 := expect_le univ_nonempty fun _ _ => by split <;> norm_num
  have bound : (𝔼 x, deficit accept m x) ≤ (1-r) * (r^m + 1/5^64 * calls r m) := by
    rw [show 1-r = _ from (accepted_mass accept).symm,Finset.expect_mul]
    refine expect_le_expect fun x _ => ?_
    unfold deficit
    split
    · rw [one_mul,HistoryAdaptiveFork.ChosenFile.Retry.failure]
      exact add_le_add le_rfl (mul_le_mul_of_nonneg_right (same_le accept x) (calls_nonneg lo m))
    · rw [zero_mul]
  have paid := (calls_times_success r m).trans_le (sub_le_self _ (pow_nonneg lo m))
  unfold penalty
  linarith only [bound,timeout r lo hi m,mul_le_mul_of_nonneg_left paid (by norm_num : (0:ℝ) ≤ 1/5^64)]

theorem work_le : (𝔼 x, work accept m x) ≤ 1 := by
  have lo : 0 ≤ rejects accept := expect_nonneg fun _ _ => by split <;> norm_num
  calc
    _ = (1-rejects accept) * calls (rejects accept) m := by
      rw [← accepted_mass,Finset.expect_mul]
      refine expect_congr rfl fun x _ => ?_
      simp only [work,cost,ite_mul,one_mul,zero_mul]
    _ ≤ 1 := by
      rw [mul_comm,calls_times_success]
      exact sub_le_self _ (pow_nonneg lo m)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.FinalResponse
