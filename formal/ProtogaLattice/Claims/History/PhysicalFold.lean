import ProtogaLattice.Proofs.History.Checkpoint.Physical.Yield
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Cost

/-! # Extracting both predecessors from one accepted v1 fold under a uniform permutation -/

namespace ProtogaLattice.Claims.HistoryPhysicalFold
open Exec.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockWork
  CheckpointPermutation CheckpointBlockExposure CheckpointNestedBlock CheckpointSampledWork
  CheckpointEightProgram CheckpointLambdaProgram CheckpointRealInitial Finset Fintype
open scoped BigOperators

/-- Starting with the checked producer’s original acceptance probability, bound the probability
of returning all reports needed for the predecessor opening or a binding break. -/
theorem recovery (a : Application) (seed : List UInt8) (A : Producer a seed) (N n m k lambdaCap roundCap initialCap slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, CheckpointBlockYield.accepted a seed A p) -
      CheckpointPhysicalYield.totalLoss N n m k lambdaCap roundCap initialCap slack ≤
      𝔼 p, 𝔼 inner, 𝔼 middle, 𝔼 sigma, 𝔼 lambda, 𝔼 rounds, 𝔼 bits,
        win (CheckpointPhysicalFold.run a seed A slack n m k lambdaCap roundCap initialCap
          inner middle sigma lambda rounds bits p).1 :=
  CheckpointPhysicalYield.from_original a seed A N n m k lambdaCap roundCap initialCap slack budget room

/-- For a returned collection, the interpolated opening passes both predecessor checks
or the collected branches contain an accumulator-digest collision or a checked seeded Module-SIS witness. -/
theorem opening_or_break (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n m k u z cap : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointFullTrial.Coin slack) u)
    (rounds : Retry.Tape (CheckpointFullTrial.Coin slack) z) (bits : Retry.Tape (CheckpointWalkTrial.Coin slack) cap)
    (p : World) (root : Sixteen a seed) (alts : CheckpointAllRounds.Alternates a seed)
    (q : World) (alt : Eight a seed)
    (hit : (CheckpointPhysicalFold.run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p).1 =
      some ((root,alts),q,alt)) : ExtractedOrBreak a seed p root alts q alt :=
  CheckpointPhysicalFold.run_result a seed A slack n m k u z cap inner middle sigma lambda rounds bits p root alts q alt hit

/-- Bound the eight-leaf invocations spent on alternatives to the original initial challenge. -/
theorem initial_calls (a : Application) (seed : List UInt8) (A : Producer a seed)
    (N slack n m k u z cap : ℕ) (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointFullTrial.Coin slack) u)
    (rounds : Retry.Tape (CheckpointFullTrial.Coin slack) z)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, 𝔼 bits, ((CheckpointPhysicalFold.run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p).2 : ℝ)) ≤
      N*(1+workBias cap slack) :=
  CheckpointPhysicalCost.initial_calls a seed A N slack n m k u z cap inner middle sigma lambda rounds budget room

end ProtogaLattice.Claims.HistoryPhysicalFold
