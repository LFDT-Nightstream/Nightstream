import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Extraction
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Extraction
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Work
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Yield

/-! # Predecessor rows, terminal readings, and the starting sum of the accepted fold -/

namespace ProtogaLattice.Claims.HistoryFoldRows
open Exec.IVC Exec.IVC.AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockWork
  CheckpointPermutation CheckpointBlockExposure CheckpointSigmaBlock CheckpointStageCharge CheckpointSampledWork
  CheckpointSigmaCalls CheckpointEightRate CheckpointNestedBlock CheckpointBlockYield CheckpointEightProgram Finset Fintype
open scoped BigOperators

/-- Retry at the accepted file’s sigma input using finite tapes. The probability bound starts at
original acceptance. The work bound counts invocations of the four-leaf extractor. -/
theorem eight_leaf_yield (a : Application) (seed : List UInt8) (A : Producer a seed) (N n m k slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, accepted a seed A p) - totalLoss N n m k slack ≤
      (𝔼 p : World, 𝔼 i, 𝔼 o, 𝔼 tape, win (CheckpointEightProgram.run a seed A slack n m k i o tape p)) ∧
    (𝔼 p : World, 𝔼 i, 𝔼 o, measured a seed (rawInput a seed) A
      (childCalls a seed (CheckpointFourExperiment.run a seed A slack n m i o) slack k) p) ≤ N*(2+workBias k slack) :=
  CheckpointEightExtraction.yield_calls a seed A N n m k slack budget room

/-- The returned tree gives zero residuals for both predecessor rows and zero F[0] in both
sigma branches, or exhibits a digest collision or a checked seeded Module-SIS witness. -/
theorem eight_leaf_rows (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n m k : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (tape : Retry.Tape (Coin slack) k) (p : World) (out : Eight a seed)
    (hit : CheckpointEightProgram.run a seed A slack n m k inner middle tape p = some out) : Evidence a seed p out :=
  CheckpointEightProgram.original_rows a seed A slack n m k inner middle tape p out hit

/-- Recover two eight-leaf subtrees at the original file’s stacking checkpoint. The loss includes
a degree-three root bound over the history-unused permutation outputs. Count every eight-leaf
invocation made there, including the first invocation and rejected alternatives. -/
theorem terminal_reading_yield (a : Application) (seed : List UInt8) (A : Producer a seed) (N n m k j slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    let child := CheckpointEightProgram.run a seed A slack n m k
    (𝔼 p : World, accepted a seed A p) - CheckpointLambdaRate.totalLoss N n m k j slack ≤
      (𝔼 p : World, 𝔼 i, 𝔼 o, 𝔼 t, 𝔼 bits, win (CheckpointLambdaProgram.run a seed A slack n m k j i o t bits p)) ∧
    (𝔼 p : World, 𝔼 i, 𝔼 o, 𝔼 t, measured a seed (CheckpointLambdaBlock.rawInput a seed) A
      (CheckpointLambdaRate.work a seed (child i o t) j slack) p) ≤ N*(2+workBias j slack) :=
  CheckpointLambdaExtraction.yield_calls a seed A N n m k j slack budget room

open CheckpointLambdaProgram CheckpointLambdaEvidence in
/-- In the original branch, both advertised six-element vectors equal the readings from its
recovered witnesses, or the returned reports exhibit a digest collision or a seeded kernel witness. -/
theorem terminal_readings (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n m k j : ℕ) (inner : Retry.Tape (Coin slack) n)
    (middle : Retry.Tape (Coin slack) m) (sigma : Retry.Tape (Coin slack) k)
    (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) j) (p : World) (out : Sixteen a seed)
    (hit : CheckpointLambdaProgram.run a seed A slack n m k j inner middle sigma lambda p = some out) :
    ReadingsOrBreak a seed p out.2.1 out.1 out.2.2 :=
  CheckpointLambdaProgram.original_readings a seed A slack n m k j inner middle sigma lambda p out hit

/-- The recovery bound adds the capped retry, finite-bit sampling, and degree-eight root losses across all 25 rounds. -/
theorem sumcheck_yield (a : Application) (seed : List UInt8) (A : Producer a seed) (N n m k j cap slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    let child := CheckpointLambdaProgram.run a seed A slack n m k j
    (𝔼 p : World, CheckpointBlockYield.accepted a seed A p) - CheckpointRoundYield.totalLoss N n m k j cap slack ≤
      𝔼 p, 𝔼 i, 𝔼 o, 𝔼 t, 𝔼 b, 𝔼 bits, win (CheckpointAllRounds.run a seed A (child i o t b) cap slack bits p).1 :=
  CheckpointRoundYield.from_original a seed A N n m k j cap slack budget room

open CheckpointLambdaProgram in
/-- A successful collection certifies the starting cube sum and terminal evaluation, or returns a checked break. -/
theorem sumcheck_start (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n m k u z : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
    (rounds : Retry.Tape (CheckpointLambdaTrial.Coin slack) z) (p : World) (root : Sixteen a seed)
    (alts : Fin 25 → World × Sixteen a seed)
    (hit : (CheckpointAllRounds.run a seed A (CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda)
      z slack rounds p).1 = some (root,alts)) : CheckpointRoundExtraction.SumOrBreak a seed p root alts :=
  CheckpointRoundExtraction.original_sum a seed A slack n m k u z inner middle sigma lambda rounds p root alts hit

open CheckpointLambdaProgram in
/-- Bound alternative sixteen-leaf invocations over all 25 rounds. At most 26 additional
invocations read the original branch. -/
theorem sumcheck_calls (a : Application) (seed : List UInt8) (A : Producer a seed)
    (child : World → Option (Sixteen a seed)) (N n slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, 𝔼 bits, ((CheckpointAllRounds.run a seed A child n slack bits p).2 : ℝ)) ≤
      25 * (N*(1+workBias n slack)) :=
  CheckpointRoundWork.aggregate a seed A child N n slack budget room

end ProtogaLattice.Claims.HistoryFoldRows
