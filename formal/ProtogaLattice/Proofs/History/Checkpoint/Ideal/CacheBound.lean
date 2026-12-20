import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CachedReturn

/-! # Joint evidence loss and separate cache and bit thresholds on the same replay -/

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
attribute [local irreducible] Good candidate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m
local notation "T" => Retry.Tape (Coins slack m N k) n
local notation "rate" => treePrice 1024 k
local notation "rule" => select a seed A slack m
local notation "cached" => cachedRecover a seed A slack m n N k
local notation "bits" => recover a seed A slack m n N k (bitPrice slack k)

noncomputable def nodeMean := 𝔼 i, 𝔼 t : T, ((cached i t).2:ℝ)
noncomputable def nodeBound (N m k slack : ℕ) :=
  (loadBound N:ℝ) + workBound N m slack (treePrice 1024 k)

noncomputable def jointOver (nodes coins : ℕ) :=
  𝔼 i, 𝔼 t : T, indicator ((result A (initial a seed slack m i)).isSome = true ∧
    (((cached i t).1 = none ∨ nodes < (cached i t).2) ∨ coins < (bits i t).2))

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem node_mean (room : N < Q^5) : nodeMean a seed A slack m n N k ≤ nodeBound N m k slack := by
  refine le_trans ?_ (add_le_add (le_refl (loadBound N:ℝ))
    (spent_bound a seed A slack m n N k rate budget room))
  unfold spent nodeMean
  have rearrange {X : Type} [Fintype X] [Nonempty X] (b : ℝ) (g : X → ℝ) :
      b + (𝔼 x, g x) = 𝔼 x, (b + g x) := by rw [expect_add_distrib,Fintype.expect_const]
  rw [rearrange]
  apply expect_le_expect
  intro i _
  rw [rearrange]
  apply expect_le_expect
  intro t _
  rw [← Nat.cast_add]
  exact Nat.cast_le.mpr (cache_recovery a seed A slack m n N k budget i t).2

theorem joint_mean (nodes coins : ℕ) :
    jointOver a seed A slack m n N k nodes coins ≤ failure a seed A slack m n N k +
      nodeMean a seed A slack m n N k / ((nodes:ℝ)+1) +
      spent a seed A slack m n N k (bitPrice slack k) / ((coins:ℝ)+1) := by
  rw [← recover_miss a seed A slack m n N k rate]
  unfold spent nodeMean recoverMiss jointOver
  simp only [div_eq_mul_inv,Finset.expect_mul,← expect_add_distrib]
  apply expect_le_expect
  intro i _
  apply expect_le_expect
  intro t _
  rw [← div_eq_mul_inv,← div_eq_mul_inv,(cache_recovery a seed A slack m n N k budget i t).1]
  exact (over_indicator _ _ _ _).trans (add_le_add (over_indicator _ _ _ _) le_rfl)

theorem joint_over (room : N < Q^5) (nodes coins : ℕ) :
    jointOver a seed A slack m n N k nodes coins ≤ returnBound N m n slack + samplingFee N m k slack +
      nodeBound N m k slack / ((nodes:ℝ)+1) + workBound N m slack (bitPrice slack k) / ((coins:ℝ)+1) :=
  (joint_mean a seed A slack m n N k budget nodes coins).trans
    (add_le_add (add_le_add (private_failure a seed A slack m n N k budget room)
      (div_le_div_of_nonneg_right (node_mean a seed A slack m n N k budget room) (by positivity)))
      (div_le_div_of_nonneg_right
        (spent_bound a seed A slack m n N k (bitPrice slack k) budget room) (by positivity)))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
