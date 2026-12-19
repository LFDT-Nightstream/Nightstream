import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Transfer
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Conditional

/-! # Charging the second search only on an invalid interpolated candidate -/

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

open CheckpointPairPresence (retryCharge)
open CheckpointPairMean (meanLimit)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)

noncomputable def extra :=
  𝔼 i, repeats A (initial a seed slack m) (rerun a seed A slack m) n i

theorem extra_range : extra a seed A slack m n ∈ Set.Icc (0:ℝ) n := by
  let H := initial a seed slack m
  let G := rerun a seed A slack m
  have step (i : Sample slack m) : repeats A H G n i ∈ Set.Icc (0:ℝ) n := by
    have zero : (0:ℝ) ∈ Set.Icc (0:ℝ) n := ⟨le_rfl,by positivity⟩
    unfold repeats onInvalid
    split
    · exact zero
    next r _ =>
      dsimp only
      split
      · exact zero
      next =>
        split
        · exact zero
        · let s := statement a seed r.1
          have lo : 0 ≤ rejection A H G s := expect_nonneg fun _ _ => by split <;> norm_num
          have hi : rejection A H G s ≤ 1 := expect_le univ_nonempty fun _ _ => by split <;> norm_num
          exact ⟨Retry.calls_nonneg lo n,CheckpointSampledWork.calls_le _ lo hi n⟩
  exact ⟨expect_nonneg fun i _ => (step i).1,expect_le univ_nonempty fun i _ => (step i).2⟩

theorem trace_identity :
    (𝔼 i, 𝔼 t, (total A (initial a seed slack m) (rerun a seed A slack m) n
      (pairCalls a seed A slack m) i t:ℝ)) =
      (1 + extra a seed A slack m n) * (𝔼 i, (pairCalls a seed A slack m i:ℝ)) := by
  simp only [conditional_cost,expect_add_distrib,← Finset.mul_expect,extra]
  ring

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5)
include budget room

theorem stopped_charge :
    (𝔼 i, 𝔼 t, (total A (initial a seed slack m) (rerun a seed A slack m) n
      (pairCalls a seed A slack m) i t:ℝ)) ≤ (1 + extra a seed A slack m n) * meanLimit N m slack := by
  rw [trace_identity]
  refine mul_le_mul_of_nonneg_left ?_ (add_nonneg zero_le_one (extra_range a seed A slack m n).1)
  rw [← univ_product_univ,expect_product]
  have avg := CheckpointPairMean.calls a seed A N slack m budget room
  simp only [CheckpointPairOpening.trace] at avg
  exact avg

theorem stopped_loss :
    (𝔼 i, 𝔼 t, failure A (initial a seed slack m) (rerun a seed A slack m) n i t) ≤
      retryCharge N m slack + (𝔼 i, aliasLoss A (initial a seed slack m) (rerun a seed A slack m) i) +
        (𝔼 i, allowance A (initial a seed slack m) (rerun a seed A slack m) n i) := by
  refine le_trans (expect_le_expect fun i _ =>
    conditional_loss A (initial a seed slack m) (rerun a seed A slack m) n i) ?_
  simp only [expect_add_distrib]
  exact add_le_add (add_le_add (initial_miss a seed A slack m N budget room) le_rfl) le_rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
