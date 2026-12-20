import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SharedTape

/-! # Concrete probability allowances for 64 projections at the v1 query budget -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 4096

noncomputable def batchCeiling (m cap : ℕ) :=
  predictionFee (2^20) + 64 * (replayLoss (2^20) m 16 + ((↑(2^20:ℕ)):ℝ) / ((m:ℝ)+1) +
    1/(2:ℝ)^154 + workBound (2^20) m 16 (bitPrice 16 4) / ((cap:ℝ)+1))

attribute [local irreducible] samplingFee

theorem shared_ceiling (m cap : ℕ) (size : m ≤ 2^142) :
    sharedLoss 16 m m (2^20) 4 cap ≤ batchCeiling m cap := by
  unfold sharedLoss otherLoss batchCeiling
  have fee : samplingFee (2^20) m 4 16 ≤ 1/(2:ℝ)^154 :=
    le_trans (sampling_mono _ _ _ size) sampling_margin.le
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left
    (add_le_add (add_le_add le_rfl fee) le_rfl) (by norm_num))

theorem batch_margins :
    batchCeiling (2^32) (2^83) < 47/500 ∧ batchCeiling (2^142) (2^184) < 1/2^100 := by
  norm_num [batchCeiling,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,Params.v1Modulus_eq,
    workBound,bitPrice,replayCalls,replayDraws]

attribute [local irreducible] anyMiss sharedLoss batchCeiling
variable (a : Application) (seed : List UInt8) (B : Batch a seed)
  (budget : MixedBound B 978961)
include budget

theorem batch_short :
    anyMiss a seed (projection a seed B) 16 (2^32) (2^32) (2^20) 4 (2^83) < 47/500 :=
  (batch_miss a seed 16 (2^32) (2^32) 4 (2^83) B 978961 budget (by decide +kernel)).trans_lt
    ((shared_ceiling _ _ (by decide +kernel)).trans_lt batch_margins.1)

theorem batch_long :
    anyMiss a seed (projection a seed B) 16 (2^142) (2^142) (2^20) 4 (2^184) < 1/2^100 :=
  (batch_miss a seed 16 (2^142) (2^142) 4 (2^184) B 978961 budget (by decide +kernel)).trans_lt
    ((shared_ceiling _ _ le_rfl).trans_lt batch_margins.2)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
