import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReadBudget
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PredictedLoss

/-! # Necessary query budget when charging the same return allowance 64 times -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte

local notation "Q" => Params.v1Modulus

theorem return_read_le (N m n slack : ℕ) : readFee N ≤ returnBound N m n slack := by
  have retry := mul_nonneg (Nat.cast_nonneg (α := ℝ) N) (siteFee_nonneg N m slack)
  have tail : 0 ≤ (N:ℝ) * (1/((n:ℝ)+1)) := by positivity
  unfold readFee frontLoss returnBound predictionFee replayLoss
  linarith only [retry,tail]

theorem uniform_history_limit (N m n slack : ℕ) (room : N < Q^5)
    (fits : 64 * returnBound N m n slack ≤ 1/(2:ℝ)^100) : N ≤ 17772 := by
  by_contra! more
  have le : (17773:ℝ) ≤ N := by exact_mod_cast Nat.succ_le_of_lt more
  have floor := (mul_le_mul_of_nonneg_right le (by positivity : 0 ≤ 236/(Q:ℝ)^2)).trans
    ((read_floor N room).trans (return_read_le N m n slack))
  have bad := (mul_le_mul_of_nonneg_left floor (by norm_num : (0:ℝ) ≤ 64)).trans fits
  norm_num [Params.v1Modulus_eq] at bad

theorem guarded_history_limit (S m n slack : ℕ) (room : S + 69615 < Q^5) :
    1/(2:ℝ)^100 < 64 * returnBound (S + 69615) m n slack := by
  by_contra! fits
  have := uniform_history_limit _ m n slack room fits
  omega

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
