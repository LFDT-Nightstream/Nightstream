import ProtogaLattice.Proofs.History.Checkpoint.Replay.Eight.Program
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Eight.Rate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Calls

/-! # Success and four-leaf invocation count for the original eight-leaf extraction experiment -/

namespace ProtogaLattice.Exec.IVC.CheckpointEightExtraction
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockWork
  CheckpointPermutation CheckpointBlockExposure CheckpointSigmaBlock CheckpointStageCharge
  CheckpointSampledWork CheckpointSigmaCalls CheckpointEightRate CheckpointNestedBlock
  CheckpointBlockYield Finset Fintype
open scoped BigOperators
variable (a : Application) (seed : List UInt8)

theorem yield_calls (A : Producer a seed) (N n m k slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, accepted a seed A p) - totalLoss N n m k slack ≤
      (𝔼 p : World, 𝔼 i, 𝔼 o, 𝔼 tape, win (CheckpointEightProgram.run a seed A slack n m k i o tape p)) ∧
    (𝔼 p : World, 𝔼 i, 𝔼 o, measured a seed (rawInput a seed) A
      (childCalls a seed (CheckpointFourExperiment.run a seed A slack n m i o) slack k) p) ≤ N*(2+workBias k slack) := by
  constructor
  · simp_rw [CheckpointEightProgram.win_eq]
    exact from_original a seed A N n m k slack budget room
  · rw [← rotate (fun i o p => measured a seed (rawInput a seed) A
        (childCalls a seed (CheckpointFourExperiment.run a seed A slack n m i o) slack k) p)]
    apply expect_le univ_nonempty
    intro i _
    exact expect_le univ_nonempty (fun o _ => CheckpointSigmaCalls.selected a seed A _ slack k N budget room)

end ProtogaLattice.Exec.IVC.CheckpointEightExtraction
