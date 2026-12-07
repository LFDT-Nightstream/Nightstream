import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Rate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Branches.AllRounds

/-! # Combined recovery probability for the 25 physical sumcheck rounds -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundYield
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen
  CheckpointBlockWork CheckpointPermutation CheckpointNestedBlock CheckpointRoundRate Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8) (A : Producer a seed)

theorem after_child (N slack n m k j cap : ℕ) (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m)
    (t : Retry.Tape (Coin slack) k) (b : Retry.Tape (CheckpointFullTrial.Coin slack) j)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Q^5) :
    let child := CheckpointLambdaProgram.run a seed A slack n m k j i o t b
    (𝔼 p : World, win (child p)) - 25*(N*stageLoss N cap slack) ≤
      𝔼 p, 𝔼 bits, win (CheckpointAllRounds.run a seed A child cap slack bits p).1 := by
  intro child
  have marginal := expect_le_expect (s := univ) fun (p : World) _ =>
    expect_le_expect (s := univ) fun bits _ => CheckpointAllRounds.marginal_loss a seed A child cap slack bits p
  simp_rw [expect_sum_comm,expect_sub_distrib,Fintype.expect_const] at marginal
  have each (idx : Fin 25) := CheckpointRoundRate.after_child a seed idx A N slack n m k j cap i o t b budget room
  change ∀ idx : Fin 25, (𝔼 p, win (child p)) - N*stageLoss N cap slack ≤
    𝔼 p, CheckpointStageCharge.measured a seed (CheckpointRoundBlock.rawInput a seed idx) A
      (CheckpointRoundTrial.gain a seed idx child cap slack) p at each
  simp_rw [← CheckpointRoundTrial.win_eq] at each
  have deficit (idx : Fin 25) : (𝔼 p, win (child p)) -
      (𝔼 p, 𝔼 bits, win (CheckpointRoundTrial.run a seed A idx child cap slack bits p)) ≤ N*stageLoss N cap slack := by
    linarith only [each idx]
  have total := sum_le_sum (s := (univ : Finset (Fin 25))) fun idx _ => deficit idx
  simp only [sum_const,Finset.card_fin,nsmul_eq_mul,Nat.cast_ofNat] at total
  linarith only [total,marginal]

noncomputable def totalLoss (N n m k j cap slack : ℕ) : ℝ :=
  CheckpointLambdaRate.totalLoss N n m k j slack + 25*(N*stageLoss N cap slack)

theorem rotate_five {I O T B W : Type} [Fintype I] [Fintype O] [Fintype T] [Fintype B] [Fintype W]
    (v : I → O → T → B → W → ℝ) :
    (𝔼 i, 𝔼 o, 𝔼 t, 𝔼 b, 𝔼 w, v i o t b w) = 𝔼 w, 𝔼 i, 𝔼 o, 𝔼 t, 𝔼 b, v i o t b w := by
  calc
    _ = (𝔼 i, 𝔼 w, 𝔼 o, 𝔼 t, 𝔼 b, v i o t b w) := expect_congr rfl (fun i _ => CheckpointLambdaRate.rotate_four (v i))
    _ = _ := expect_comm univ univ _

theorem from_original (N n m k j cap slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Q^5) :
    let child := CheckpointLambdaProgram.run a seed A slack n m k j
    (𝔼 p : World, CheckpointBlockYield.accepted a seed A p) - totalLoss N n m k j cap slack ≤
      𝔼 p, 𝔼 i, 𝔼 o, 𝔼 t, 𝔼 b, 𝔼 bits, win (CheckpointAllRounds.run a seed A (child i o t b) cap slack bits p).1 := by
  intro child
  have all := expect_le_expect (s := univ) (fun (i : Retry.Tape (Coin slack) n) _ =>
    expect_le_expect (s := univ) (fun (o : Retry.Tape (Coin slack) m) _ =>
      expect_le_expect (s := univ) (fun (t : Retry.Tape (Coin slack) k) _ =>
        expect_le_expect (s := univ) (fun b _ => after_child a seed A N slack n m k j cap i o t b budget room))))
  simp_rw [expect_sub_distrib,Fintype.expect_const] at all
  rw [rotate_five (fun i o t b p => win (child i o t b p)),rotate_five (fun i o t b p =>
    𝔼 bits, win (CheckpointAllRounds.run a seed A (child i o t b) cap slack bits p).1)] at all
  have lower := (CheckpointLambdaExtraction.yield_calls a seed A N n m k j slack budget room).1
  unfold totalLoss
  linarith only [lower,all]

end ProtogaLattice.Exec.IVC.CheckpointRoundYield
