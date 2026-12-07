import ProtogaLattice.Proofs.History.Checkpoint.Physical.Pair
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Yield

/-! # Success of two-row extraction from the original accepted producer -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairYield
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation
  CheckpointNestedBlock CheckpointBlockExposure CheckpointPhysicalPair CheckpointBlockWork Finset Fintype
open scoped BigOperators Classical
variable (a : Application) (seed : List UInt8) (A : Producer a seed)

theorem from_original (N n m k u z cap slack : ℕ)
    (budget : MixedBound (guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p, CheckpointBlockYield.accepted a seed A p) - CheckpointPhysicalYield.totalLoss N n m k u z cap slack ≤
      (𝔼 p, 𝔼 inner, if Succeeded a seed A slack n inner p then (1:ℝ) else 0) +
        𝔼 p, 𝔼 inner, 𝔼 middle, 𝔼 sigma, 𝔼 lambda, 𝔼 rounds, 𝔼 bits,
          if FoundBreak a seed A slack n m k u z cap inner middle sigma lambda rounds bits p then (1:ℝ) else 0 := by
  apply (CheckpointPhysicalYield.from_original a seed A N n m k u z cap slack budget room).trans
  let success := fun p inner => if Succeeded a seed A slack n inner p then (1:ℝ) else 0
  let charge := fun p inner middle sigma lambda rounds bits =>
    if FoundBreak a seed A slack n m k u z cap inner middle sigma lambda rounds bits p then (1:ℝ) else 0
  let reduction := fun p inner middle sigma lambda rounds bits =>
    win (CheckpointPhysicalFold.run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p).1
  have point p inner middle sigma lambda rounds bits : reduction p inner middle sigma lambda rounds bits ≤
      success p inner + charge p inner middle sigma lambda rounds bits :=
    project_success a seed A slack n m k u z cap inner middle sigma lambda rounds bits p
  have avg := expect_le_expect (s := univ) fun p _ => expect_le_expect (s := univ) fun i _ =>
    expect_le_expect (s := univ) fun m _ => expect_le_expect (s := univ) fun s _ =>
    expect_le_expect (s := univ) fun l _ => expect_le_expect (s := univ) fun r _ =>
    expect_le_expect (s := univ) fun b _ => point p i m s l r b
  simpa only [expect_add_distrib,Fintype.expect_const] using avg

end ProtogaLattice.Exec.IVC.CheckpointPairYield
