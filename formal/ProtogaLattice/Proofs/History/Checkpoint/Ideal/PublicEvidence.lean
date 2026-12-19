import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicScore

/-! # Charging both sources of abort against acceptance in the original experiment -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPairFuel (limit)
open SeededRecursiveUpdate (Seed)
variable {b : ℕ} (F : Family b) (slack m n N k cap h : ℕ)
local notation "obs" => watch F slack m N cap
local notation "L" => limit N m
local notation "extraBits" => publicWords (limit N m) h
local notation "stage" => checkedEntry F slack m n N k cap
local notation "replay" => replayBits F slack m n N k cap
local notation "mass" => simMass F slack m n N k cap h

attribute [local irreducible] simMass idealMass acceptedMass average publicLoss seedMiss

theorem simulated_evidence (budget : Guarded F N) :
    average F acceptedMass ≤ mass hasPair + mass hasKernel + mass hasDigest +
      (seedMiss F slack m n N k cap + publicLoss F slack m N cap h) := by
  rw [ideal_evidence F slack m n N k cap,← sim_split F slack m n N k cap h budget]
  have le := transfer F slack m n N k cap h budget hasEvidence (fun e => by
    unfold hasEvidence indicator
    split <;> norm_num)
  rw [add_comm (seedMiss ..),← add_assoc]
  exact add_le_add le le_rfl

theorem both_fees (budget : Guarded F N) (room : N < Q^5) :
    seedMiss F slack m n N k cap + publicLoss F slack m N cap h ≤
      returnBound N m n slack + samplingFee N m k slack +
        workBound N m slack (bitPrice slack k) / ((cap:ℝ)+1) + publicLoss F slack m N cap h := by
  apply add_le_add _ le_rfl
  unfold seedMiss average
  exact expect_le univ_nonempty fun z _ => expect_le univ_nonempty fun t _ =>
    tape_bound (F z t).1 (List.ofFn z) (F z t).2 slack m n N k (budget z t) room cap

set_option maxRecDepth 4096
attribute [local irreducible] queryMean
theorem public_margin (size : m ≤ 2^142) (mean : queryMean F 16 m (2^20) cap < 2^42) :
    publicLoss F 16 m (2^20) cap 4 ≤ 1/(2:ℝ)^174 := by
  have length : limit (2^20) m ≤ 2^20 + limit (2^20) (2^142) :=
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ size) _).trans (Nat.le_add_left _ _)
  have risk : gap (Q^16) 1024 (limit (2^20) m) ≤ 1/(2:ℝ)^54 :=
    le_trans (sub_le_sub_left (div_le_div_of_nonneg_right
      (Nat.cast_le.mpr (Nat.sub_le_sub_left length _)) (by positivity)) _) block_gap
  have lo := gap_nonneg block_fits (limit (2^20) m)
  unfold publicLoss drawRate
  refine (mul_le_mul_of_nonneg_left mean.le (pow_nonneg lo 4)).trans ?_
  exact (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ lo risk 4) (by positivity : (0:ℝ) ≤ 2^42)).trans (by norm_num)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
