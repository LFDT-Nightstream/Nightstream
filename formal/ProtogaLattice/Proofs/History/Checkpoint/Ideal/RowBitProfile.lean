import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitBound
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaBudget

/-! # Bit limits for a guarded producer and a smaller reference budget -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open CheckpointPairFuel (limit)

set_option exponentiation.threshold 1024 in
theorem tail_profile :
    bitMean (2^20) (2^142) 16 3 < 2^54 ∧
    bitLoss (2^20) (2^142) 16 3 (2^60) < 1/100 ∧
    1 < bitLoss 135252 (2^142) 16 3 (2^40) := by
  norm_num [bitLoss,bitMean,widthMean,pricedMean,replayCalls,replayDraws,inflation,
    CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]

set_option exponentiation.threshold 1024 in
theorem joint_threshold :
    limitedLoss (2^20) 16 (2^142) (2^142) 3 (2^147) (2^158) < 1/2^100 ∧
    1/2^100 < limitedLoss (2^20) 16 (2^142) (2^142) 3 (2^147) (2^158) +
      Restoration.gammaLoss (2^20) (2^142) ∧
    limitedLoss (2^20) 16 (2^142) (2^142) 3 (2^147) (2^158+2^145) +
      Restoration.gammaLoss (2^20) (2^142) < 1/2^100 := by
  norm_num [limitedLoss,bitLoss,bitMean,widthMean,pricedMean,total,Restoration.gammaLoss,fee,Lazy.gap,fuel,limit,
    charge,cost,loss,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,
    replayCalls,replayDraws,Params.v1Modulus_eq]

set_option exponentiation.threshold 1024 in
theorem reference_threshold :
    limitedLoss 135252 16 (2^142) (2^142) 3 (2^147) (2^148) +
      Restoration.gammaLoss 135252 (2^142) < 1/2^100 ∧
    limitedLoss 135252 16 (2^25) (2^25) 3 (2^44) (2^51) +
      Restoration.gammaLoss 135252 (2^25) < 1/10 := by
  norm_num [limitedLoss,bitLoss,bitMean,widthMean,pricedMean,total,Restoration.gammaLoss,fee,Lazy.gap,fuel,limit,
    charge,cost,loss,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,
    replayCalls,replayDraws,Params.v1Modulus_eq]

theorem bit_floor (N m slack d B : ℕ) :
    (3072:ℝ)*d*N^2 / ((B:ℝ)+1) ≤ bitLoss N m slack d B := by
  rw [bitLoss]
  apply div_le_div_of_nonneg_right _ (by positivity)
  have hr : 0 ≤ replayDraws N m slack := by
    unfold replayDraws CheckpointBlockChosen.capacityLoss
    have := unit_le_inflation slack
    exact add_nonneg (mul_nonneg (zero_le_one.trans this) (Nat.cast_nonneg _)) (by positivity)
  have h : (2:ℝ)*N^2 ≤ replayCalls N 0 slack := by
    norm_num [replayCalls,replayDraws]
    nlinarith only [mul_le_mul_of_nonneg_right (unit_le_inflation slack) (sq_nonneg (N:ℝ)),
      Nat.cast_nonneg (α := ℝ) N]
  have hd := mul_le_mul_of_nonneg_left h (Nat.cast_nonneg (1024*d))
  have hu := mul_nonneg (Nat.cast_nonneg (320+slack)) hr
  unfold bitMean widthMean pricedMean
  push_cast at hd hu ⊢
  linarith only [hd,hu]

theorem cap_obstruction (m slack d B : ℕ) (pos : 1 ≤ d) (cap : B ≤ 2^45) :
    1 < bitLoss 135252 m slack d B := by
  refine lt_of_lt_of_le ?_ (bit_floor 135252 m slack d B)
  rw [lt_div_iff₀ (by positivity),one_mul]
  have hd : (1:ℝ) ≤ d := by exact_mod_cast pos
  have hb : (B:ℝ) ≤ 2^45 := by exact_mod_cast cap
  norm_num
  linarith

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
