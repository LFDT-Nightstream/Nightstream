import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObserverMean
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessProducer

/-! # Data written by the public observer for a seeded predecessor recovery -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open SeededRecursiveUpdate (Seed)
variable {b : ℕ} (F : Family b) (slack m N cap : ℕ)
local notation "obs" => watch F slack m N cap

noncomputable def logMean :=
  𝔼 z, 𝔼 t, 𝔼 p : World, 𝔼 u, ((logBits ((obs z t u).val.trace p)).length : ℝ)

theorem log_mean : logMean F slack m N cap = 2048 * queryMean F slack m N cap := by
  unfold logMean queryMean
  simp only [log_size,Nat.cast_mul,Nat.cast_ofNat,← Finset.mul_expect]

attribute [local irreducible] queryMean logMean watch
set_option maxRecDepth 4096

theorem short_price (budget : ProducerBound F 978961) :
    queryMean F 16 (2^32) (2^20) (2^83) < 2^42 ∧
    logMean F 16 (2^32) (2^20) (2^83) < 2^53 := by
  have upper := query_mean F 16 (2^32) (2^20) (2^83) (guarded F budget) (by decide +kernel) (by decide +kernel)
  have margin : replayCalls (2^20) (2^32) 16 < 2^42 := by
    norm_num [replayCalls,replayDraws,inflation,CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]
  have le := upper.trans_lt margin
  refine ⟨le,?_⟩
  rw [log_mean]
  exact (mul_lt_mul_of_pos_left le (by norm_num : (0:ℝ) < 2048)).trans_le (by norm_num)

theorem long_price (budget : ProducerBound F 978961) :
    queryMean F 16 (2^142) (2^20) (2^178) < 2^42 ∧
    logMean F 16 (2^142) (2^20) (2^178) < 2^53 := by
  have upper := query_mean F 16 (2^142) (2^20) (2^178) (guarded F budget) (by decide +kernel) (by decide +kernel)
  have margin : replayCalls (2^20) (2^142) 16 < 2^42 := by
    norm_num [replayCalls,replayDraws,inflation,CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]
  have le := upper.trans_lt margin
  refine ⟨le,?_⟩
  rw [log_mean]
  exact (mul_lt_mul_of_pos_left le (by norm_num : (0:ℝ) < 2048)).trans_le (by norm_num)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
