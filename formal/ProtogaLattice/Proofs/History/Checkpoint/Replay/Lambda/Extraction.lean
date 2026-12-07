import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Program
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Rate

/-! # Correct terminal readings from sixteen checked branches of the original producer -/

namespace ProtogaLattice.Exec.IVC.CheckpointLambdaExtraction
open AdaptiveFoldGame CheckpointBlockChosen CheckpointBlockWork CheckpointStageCharge CheckpointLambdaRate
  CheckpointPermutation CheckpointBlockExposure CheckpointNestedBlock CheckpointBlockYield CheckpointSampledWork
  Finset Fintype
open scoped BigOperators
variable (a : Application) (seed : List UInt8)

theorem yield_calls (A : Producer a seed) (N n m k j slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    let child := CheckpointEightProgram.run a seed A slack n m k
    (𝔼 p : World, accepted a seed A p) - totalLoss N n m k j slack ≤
      (𝔼 p : World, 𝔼 i, 𝔼 o, 𝔼 t, 𝔼 bits, win (CheckpointLambdaProgram.run a seed A slack n m k j i o t bits p)) ∧
    (𝔼 p : World, 𝔼 i, 𝔼 o, 𝔼 t, measured a seed (CheckpointLambdaBlock.rawInput a seed) A
      (work a seed (child i o t) j slack) p) ≤ N*(2+workBias j slack) := by
  intro child
  constructor
  · simp_rw [CheckpointLambdaProgram.win_eq]
    exact from_original a seed A N n m k j slack budget room
  · rw [← rotate_four (fun i o t p => measured a seed (CheckpointLambdaBlock.rawInput a seed) A (work a seed (child i o t) j slack) p)]
    exact expect_le univ_nonempty (fun i _ => expect_le univ_nonempty (fun o _ =>
      expect_le univ_nonempty (fun t _ => original_calls a seed A (child i o t) N j slack budget room)))

end ProtogaLattice.Exec.IVC.CheckpointLambdaExtraction
