import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReadLoss

/-! # Numerical limits of the fixed-candidate read allowance in the v1 field -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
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

theorem read_floor (N : ℕ) (room : N < Q^5) :
    (N:ℝ) * (236/(Q:ℝ)^2) ≤ readFee N := by
  have full : N < Q^16 := room.trans_le (by decide +kernel)
  have pos : (0:ℝ) < ((Q^16-N : ℕ):ℝ) := by exact_mod_cast Nat.sub_pos_of_lt full
  have ratio : (1:ℝ) ≤ (Q:ℝ)^16/(Q^16-N : ℕ) := by
    rw [le_div_iff₀ pos,one_mul,← Nat.cast_pow]
    exact Nat.cast_le.mpr (Nat.sub_le _ _)
  have tail : 203/(Q:ℝ)^2 ≤ blockFee N (203/(Q:ℝ)^2 + 2*ringFee) := by
    unfold blockFee
    refine le_trans ?_ (le_mul_of_one_le_right (by unfold ringFee; positivity) ratio)
    exact le_add_of_nonneg_right (by unfold ringFee; positivity)
  have front : 33/(Q:ℝ)^2 ≤ frontFee N :=
    le_add_of_nonneg_right (by unfold CheckpointInitialAverage.capLoss; positivity)
  have cap : 0 ≤ CheckpointBlockChosen.capacityLoss N := by unfold CheckpointBlockChosen.capacityLoss; positivity
  have sum := mul_le_mul_of_nonneg_left (add_le_add front tail) (Nat.cast_nonneg (α := ℝ) N)
  unfold readFee frontLoss remainingFee
  rw [show (236:ℝ)/(Q:ℝ)^2 = 33/(Q:ℝ)^2 + 203/(Q:ℝ)^2 by ring]
  rw [mul_add] at sum ⊢
  rw [mul_add] at sum
  exact sum.trans (add_le_add (le_add_of_nonneg_left cap) le_rfl)

theorem read_mono {m n : ℕ} (le : m ≤ n) (room : n < Q^5) : readFee m ≤ readFee n := by
  have full : n < Q^16 := room.trans_le (by decide +kernel)
  have pos : (0:ℝ) < ((Q^16-n : ℕ):ℝ) := by exact_mod_cast Nat.sub_pos_of_lt full
  have ratio : (Q:ℝ)^16/(Q^16-m : ℕ) ≤ (Q:ℝ)^16/(Q^16-n : ℕ) :=
    div_le_div_of_nonneg_left (by positivity) pos (Nat.cast_le.mpr (Nat.sub_le_sub_left le _))
  have cap : CheckpointBlockChosen.capacityLoss m ≤ CheckpointBlockChosen.capacityLoss n := by
    unfold CheckpointBlockChosen.capacityLoss
    gcongr
  have front : frontFee m ≤ frontFee n := by
    unfold frontFee CheckpointInitialAverage.capLoss
    gcongr
  unfold readFee frontLoss remainingFee blockFee
  have nonneg : 0 ≤ ringFee := by unfold ringFee; positivity
  have first : 0 ≤ frontFee m := by unfold frontFee CheckpointInitialAverage.capLoss; positivity
  gcongr

theorem read_boundary :
    readFee 1137438 < 1/(2:ℝ)^100 ∧ readFee 1 < 1/(2:ℝ)^120 := by
  norm_num [readFee,frontLoss,frontFee,remainingFee,blockFee,ringFee,
    CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,Params.v1Modulus_eq]

set_option maxRecDepth 4000 in
attribute [local irreducible] readFee in
theorem read_threshold (N : ℕ) (room : N < Q^5) :
    (readFee N < 1/(2:ℝ)^100 ↔ N ≤ 1137438) ∧
    (readFee N < 1/(2:ℝ)^120 ↔ N ≤ 1) := by
  have low := read_floor N room
  constructor
  · constructor
    · intro h
      by_contra! more
      have le : (1137439:ℝ) ≤ N := by exact_mod_cast Nat.succ_le_of_lt more
      have bad := lt_of_le_of_lt (mul_le_mul_of_nonneg_right le (by positivity : 0 ≤ 236/(Q:ℝ)^2)) (lt_of_le_of_lt low h)
      norm_num [Params.v1Modulus_eq] at bad
    · exact fun h => (read_mono h (by decide +kernel)).trans_lt read_boundary.1
  · constructor
    · intro h
      by_contra! more
      have le : (2:ℝ) ≤ N := by exact_mod_cast Nat.succ_le_of_lt more
      have bad := lt_of_le_of_lt (mul_le_mul_of_nonneg_right le (by positivity : 0 ≤ 236/(Q:ℝ)^2)) (lt_of_le_of_lt low h)
      norm_num [Params.v1Modulus_eq] at bad
    · exact fun h => (read_mono h (by decide +kernel)).trans_lt read_boundary.2

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
