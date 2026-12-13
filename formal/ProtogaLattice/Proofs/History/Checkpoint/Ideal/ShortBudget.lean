import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BitRecovery

/-! # A shorter tape for fixed-success analysis of one predecessor -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel

theorem sampling_mono (N k slack : ℕ) {m l : ℕ} (le : m ≤ l) :
    samplingFee N m k slack ≤ samplingFee N l k slack := by
  have sizes : N + limit N m ≤ N + limit N l := Nat.add_le_add_left
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ le) _) _
  have risk : gap (Q^16) 1024 (N+limit N m) ≤ gap (Q^16) 1024 (N+limit N l) := by
    exact sub_le_sub_left (div_le_div_of_nonneg_right
      (Nat.cast_le.mpr (Nat.sub_le_sub_left sizes _)) (by positivity)) _
  unfold samplingFee packetLoss replayCalls replayDraws inflation CheckpointBlockChosen.capacityLoss
  apply mul_le_mul (pow_le_pow_left₀ (gap_nonneg block_fits _) risk k) _ _ (pow_nonneg (gap_nonneg block_fits _) _)
  · gcongr
  · positivity

set_option maxRecDepth 4096

theorem short_margin {x : ℝ} (small : x < 1/(2:ℝ)^154) :
    returnBound (2^20) (2^32) (2^32) 16 + x +
      workBound (2^20) (2^32) 16 (bitPrice 16 4) / ((↑(2^83:ℕ):ℝ)+1) < 3/(2000:ℝ) := by
  norm_num [returnBound,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,Params.v1Modulus_eq,
    workBound,bitPrice,replayCalls,replayDraws] at small ⊢
  linarith only [small]

attribute [local irreducible] tapeMiss returnBound samplingFee workBound
theorem short_tape_example (a : Application) (seed : List UInt8) (A : Producer a seed)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20)) :
    tapeMiss a seed A 16 (2^32) (2^32) (2^20) 4 (2^83) < 3/(2000:ℝ) :=
  (tape_bound a seed A 16 (2^32) (2^32)
    (2^20) 4 budget (by decide +kernel) (2^83)).trans_lt (short_margin ((sampling_mono _ _ _ (by decide +kernel)).trans_lt sampling_margin))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
