import ProtogaLattice.Proofs.History.Checkpoint.Physical.Fold
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Rate

/-! # Expected initial alternate calls in the complete one-fold experiment -/

namespace ProtogaLattice.Exec.IVC.CheckpointPhysicalCost
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockWork
  CheckpointPermutation CheckpointBlockExposure CheckpointNestedBlock CheckpointSampledWork Finset Fintype
open scoped BigOperators

theorem initial_calls (a : Application) (seed : List UInt8) (A : Producer a seed)
    (N slack n m k u z cap : ℕ) (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointFullTrial.Coin slack) u)
    (rounds : Retry.Tape (CheckpointFullTrial.Coin slack) z)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, 𝔼 bits, ((CheckpointPhysicalFold.run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p).2 : ℝ)) ≤
      N*(1+workBias cap slack) := by
  apply le_trans _ (CheckpointInitialRate.original_calls a seed A
    (CheckpointEightProgram.run a seed A slack n m k inner middle sigma) N cap slack budget room)
  exact expect_le_expect fun p _ => expect_le_expect fun bits _ => Nat.cast_le.mpr
    (CheckpointPhysicalFold.additional_work a seed A slack n m k u z cap inner middle sigma lambda rounds bits p)

end ProtogaLattice.Exec.IVC.CheckpointPhysicalCost
