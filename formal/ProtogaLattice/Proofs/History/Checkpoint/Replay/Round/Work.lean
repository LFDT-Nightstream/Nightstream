import ProtogaLattice.Proofs.History.Checkpoint.Replay.Branches.AllRounds

/-! # Expected alternate child calls across the 25 physical round probes -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundWork
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit CheckpointBlockExposure
  CheckpointBlockWork CheckpointPermutation CheckpointStageCharge CheckpointLambdaProgram
  CheckpointSampledWork CheckpointNestedBlock OracleComp OracleSpec Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
variable (child : World → Option (Sixteen a seed)) (N n slack : ℕ)
variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5)

include budget room

theorem marginal (j : Fin 25) :
    (𝔼 p : World, 𝔼 bits, ((CheckpointRoundTrial.counted a seed A j child n slack bits p).2 : ℝ)) ≤
      N*(1+workBias n slack) := by
  simp_rw [CheckpointRoundTrial.calls_eq]
  apply original_mean a seed (CheckpointRoundBlock.rawInput a seed j) A (CheckpointRoundTrial.work a seed j child n slack)
    (fun x k h f r p => expect_nonneg fun _ _ => Nat.cast_nonneg _)
    (1+workBias n slack) (by linarith [workBias_nonneg n slack]) N budget room
  intro x k h f r live _
  exact CheckpointRoundTrial.fixed_work a seed j f child live.some n slack

theorem aggregate :
    (𝔼 p : World, 𝔼 bits, ((CheckpointAllRounds.run a seed A child n slack bits p).2 : ℝ)) ≤
      25 * (N*(1+workBias n slack)) := by
  let Tape := Retry.Tape (CheckpointFullTrial.Coin slack) n
  have work := CheckpointAllRounds.mean_work a seed A (S := World × Tape) (fun _ => child) n slack Prod.snd Prod.fst
  simp only [← Finset.univ_product_univ,Finset.expect_product] at work
  refine work.trans ?_
  calc
    _ ≤ ∑ _j : Fin 25, (N:ℝ)*(1+workBias n slack) :=
      sum_le_sum (fun j _ => marginal a seed A child N n slack budget room j)
    _ = _ := by simp

theorem aggregate_with_source (sourceCost : World → ℝ) :
    (𝔼 p : World, 𝔼 bits,
      (sourceCost p + 25 * win (child p) + ((CheckpointAllRounds.run a seed A child n slack bits p).2 : ℝ))) ≤
      (𝔼 p : World, sourceCost p) + 25 * (𝔼 p : World, win (child p)) + 25 * (N*(1+workBias n slack)) := by
  simp only [expect_add_distrib,Fintype.expect_const,← mul_expect]
  exact add_le_add (le_refl _) (aggregate a seed A child N n slack budget room)

theorem aggregate_with_originals :
    (𝔼 p : World, 𝔼 bits, (26 + ((CheckpointAllRounds.run a seed A child n slack bits p).2 : ℝ))) ≤
      26 + 25 * (N*(1+workBias n slack)) := by
  simp only [expect_add_distrib,Fintype.expect_const]
  exact add_le_add (le_refl (26:ℝ)) (aggregate a seed A child N n slack budget room)

end ProtogaLattice.Exec.IVC.CheckpointRoundWork
