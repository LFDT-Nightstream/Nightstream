import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrivateSearch

/-! # Four attempts per fresh permutation input at the example budget -/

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

theorem block_gap : gap (Q^16) 1024 (2^20 + limit (2^20) (2^142)) ≤ 1/(2:ℝ)^54 := by
  rw [gap,sub_le_iff_le_add,add_comm,← sub_le_iff_le_add,le_div_iff₀ (by positivity),
    sub_mul,one_mul,one_div,← div_eq_inv_mul,show (1024:ℕ) = 970+54 from rfl,pow_add,
    mul_div_cancel_right₀ _ (by positivity),sub_le_iff_le_add]
  exact_mod_cast (show (2:ℕ)^970 * 2^54 ≤ Q^16 - (2^20 + limit (2^20) (2^142)) + 2^970 by decide +kernel)

theorem sampling_margin : samplingFee (2^20) (2^142) 4 16 < 1/(2:ℝ)^154 := by
  have small := block_gap
  have lo := gap_nonneg block_fits (2^20 + limit (2^20) (2^142))
  unfold samplingFee packetLoss
  generalize gap (Q^16) 1024 (2^20 + limit (2^20) (2^142)) = x at lo small ⊢
  have hi := pow_le_pow_left₀ lo small 4
  have nonneg := pow_nonneg lo 4
  norm_num [replayCalls,replayDraws,inflation,CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq] at hi ⊢
  linarith only [hi,nonneg]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
