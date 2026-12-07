import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Yield
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Rate
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Fold

/-! # One physical predecessor extraction from the original producer with shared lower retry tapes -/

namespace ProtogaLattice.Exec.IVC.CheckpointPhysicalYield
open Finset Fintype
open scoped BigOperators

theorem shared_rates {W I M S L R B : Type} [Fintype W] [Fintype I] [Fintype M] [Fintype S]
    [Fintype L] [Fintype R] [Fintype B] [Nonempty I] [Nonempty M] [Nonempty S]
    [Nonempty L] [Nonempty R] [Nonempty B]
    (eight : W → I → M → S → ℝ) (probe : W → I → M → S → B → ℝ)
    (collection : W → I → M → S → L → R → ℝ) (fold : W → I → M → S → L → R → B → ℝ)
    (charge : ℝ)
    (loss : ∀ w i m s l r b, collection w i m s l r - fold w i m s l r b ≤ eight w i m s - probe w i m s b)
    (step : ∀ i m s, (𝔼 w, eight w i m s) - charge ≤ 𝔼 w, 𝔼 b, probe w i m s b) :
    (𝔼 w, 𝔼 i, 𝔼 m, 𝔼 s, 𝔼 l, 𝔼 r, collection w i m s l r) - charge ≤
      𝔼 w, 𝔼 i, 𝔼 m, 𝔼 s, 𝔼 l, 𝔼 r, 𝔼 b, fold w i m s l r b := by
  have diff := expect_le_expect (s := univ) fun w _ => expect_le_expect (s := univ) fun i _ =>
    expect_le_expect (s := univ) fun m _ => expect_le_expect (s := univ) fun s _ =>
    expect_le_expect (s := univ) fun l _ => expect_le_expect (s := univ) fun r _ =>
    expect_le_expect (s := univ) fun b _ => loss w i m s l r b
  simp_rw [expect_sub_distrib,Fintype.expect_const] at diff
  have avg := expect_le_expect (s := univ) fun i _ => expect_le_expect (s := univ) fun m _ =>
    expect_le_expect (s := univ) fun s _ => step i m s
  simp_rw [expect_sub_distrib,Fintype.expect_const] at avg
  rw [CheckpointLambdaRate.rotate_four (fun i m s w => eight w i m s),
    CheckpointLambdaRate.rotate_four (fun i m s w => 𝔼 b, probe w i m s b)] at avg
  linarith only [diff,avg]


open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation
  CheckpointNestedBlock CheckpointBlockWork
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8) (A : Producer a seed)

noncomputable def totalLoss (N n m k lambdaCap roundCap initialCap slack : ℕ) : ℝ :=
  CheckpointRoundYield.totalLoss N n m k lambdaCap roundCap slack +
    N * CheckpointInitialRate.stageLoss N initialCap slack

theorem from_original (N n m k lambdaCap roundCap initialCap slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Q^5) :
    (𝔼 p : World, CheckpointBlockYield.accepted a seed A p) -
      totalLoss N n m k lambdaCap roundCap initialCap slack ≤
      𝔼 p, 𝔼 inner, 𝔼 middle, 𝔼 sigma, 𝔼 lambda, 𝔼 rounds, 𝔼 bits,
        win (CheckpointPhysicalFold.run a seed A slack n m k lambdaCap roundCap initialCap
          inner middle sigma lambda rounds bits p).1 := by
  let eight := CheckpointEightProgram.run a seed A slack n m k
  let sixteen := CheckpointLambdaProgram.run a seed A slack n m k lambdaCap
  have combined := shared_rates
    (fun p i o s => win (eight i o s p))
    (fun p i o s b => win (CheckpointInitialTrial.counted a seed A (eight i o s) initialCap slack b p).1)
    (fun p i o s l r => win (CheckpointAllRounds.run a seed A (sixteen i o s l) roundCap slack r p).1)
    (fun p i o s l r b => win (CheckpointPhysicalFold.run a seed A slack n m k lambdaCap roundCap initialCap i o s l r b p).1)
    (N * CheckpointInitialRate.stageLoss N initialCap slack)
    (fun p i o s l r b => CheckpointPhysicalFold.additional_loss a seed A slack n m k lambdaCap roundCap initialCap i o s l r b p)
    (fun i o s => CheckpointInitialRate.after_child a seed A N slack n m k initialCap i o s budget room)
  have lower := CheckpointRoundYield.from_original a seed A N n m k lambdaCap roundCap slack budget room
  change (𝔼 p : World, CheckpointBlockYield.accepted a seed A p) - CheckpointRoundYield.totalLoss N n m k lambdaCap roundCap slack ≤
    𝔼 p, 𝔼 i, 𝔼 m, 𝔼 s, 𝔼 l, 𝔼 r, win (CheckpointAllRounds.run a seed A (sixteen i m s l) roundCap slack r p).1 at lower
  unfold totalLoss
  linarith only [combined,lower]

end ProtogaLattice.Exec.IVC.CheckpointPhysicalYield
