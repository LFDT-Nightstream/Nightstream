import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.RootedChild
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Trial

/-! # Eight-leaf recovery over the original run at the accepted file’s sigma input -/

namespace ProtogaLattice.Exec.IVC.CheckpointEightRate
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockExposure CheckpointFinalBlock CheckpointAlphaBlock
  CheckpointNestedBlock CheckpointFourExperiment CheckpointBlockWork CheckpointBlockVisits
  CheckpointSigmaBlock CheckpointStageCharge CheckpointSigmaTrial RoK.PermQuery RoK.SelectedCheckpoint Finset Fintype
open OracleComp OracleSpec
open scoped BigOperators
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8) (A : Producer a seed)
abbrev Child := World → Option (Four a seed)

def Rooted (child : Child a seed) : Prop := ∀ p out, child p = some out →
  evalWithAnswerFn (answers p) (simulateQ (lower a seed) (CheckpointBlockExposure.verified a seed A)) = some out.1.1 ∧
    ¬escape a seed A p

theorem four_rooted (slack n m : ℕ) (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m) :
    Rooted a seed A (CheckpointFourExperiment.run a seed A slack n m i o) := by
  rintro p ⟨⟨r,u,t⟩,w,g,v,z⟩ hit
  have ev := original_evidence a seed A slack n m i o p r t g z u w v hit
  exact ⟨ev.2.2.1 0,ev.1⟩

theorem source (child : Child a seed) (rooted : Rooted a seed A child)
    (N : ℕ) (bound : (forward (checkedProgram a seed A)).QueryBound N) (room : N < Q^5) (p : World) :
    win (child p) = measured a seed (rawInput a seed) A (base a seed child) p := by
  exact CheckpointRootedChild.source a seed A (absorbedOps a seed) (fun out : Four a seed => out.1.1)
    child (fun q out hit => rooted q out hit) (query a seed) N bound room p

theorem outer_yield (child : Child a seed) (rooted : Rooted a seed A child) (N slack k : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p : World, win (child p)) - N*(CheckpointBlockVisit.loss N k + k*(1/2^slack)) ≤
      𝔼 p : World, measured a seed (rawInput a seed) A (gain a seed child slack k) p := by
  apply retained a seed (rawInput a seed) A (base a seed child) _ _
    (source a seed A child rooted N (mixed_bound a seed _ N budget) room)
    (gain_le a seed child slack k) _ (by unfold CheckpointBlockVisit.loss; positivity) N budget room
  intro x l h f r live le
  apply le_trans (fixed_loss a seed child slack k x l h f r (Classical.choice live))
  exact add_le_add (loss_mono le room k) (le_refl _)

theorem rotate {I O W : Type} [Fintype I] [Fintype O] [Fintype W] (v : I → O → W → ℝ) :
    (𝔼 i, 𝔼 o, 𝔼 w, v i o w) = 𝔼 w, 𝔼 i, 𝔼 o, v i o w := by
  calc
    _ = (𝔼 i, 𝔼 w, 𝔼 o, v i o w) := expect_congr rfl (fun i _ => expect_comm univ univ (v i))
    _ = _ := expect_comm univ univ _

noncomputable def totalLoss (N n m k slack : ℕ) : ℝ :=
  capacityLoss N + N*CheckpointFourRate.retryLoss N n m slack +
    N*(CheckpointBlockVisit.loss N k + k*(1/2^slack))

theorem from_original (N n m k slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p : World, CheckpointBlockYield.accepted a seed A p) - totalLoss N n m k slack ≤
      𝔼 p : World, 𝔼 i, 𝔼 o, measured a seed (rawInput a seed) A
        (gain a seed (CheckpointFourExperiment.run a seed A slack n m i o) slack k) p := by
  let child := CheckpointFourExperiment.run a seed A slack n m
  have both := expect_le_expect (s := univ) (fun (i : Retry.Tape (Coin slack) n) _ =>
    expect_le_expect (s := univ) (fun (o : Retry.Tape (Coin slack) m) _ =>
      outer_yield a seed A (child i o) (four_rooted a seed A slack n m i o) N slack k budget room))
  simp_rw [expect_sub_distrib,Fintype.expect_const] at both
  rw [rotate (fun i o p => win (child i o p)), rotate (fun i o p =>
    measured a seed (rawInput a seed) A (gain a seed (child i o) slack k) p)] at both
  have first := (original_yield a seed A N n m slack budget room).1
  change (_ : ℝ) - _ ≤ 𝔼 p : World, 𝔼 i, 𝔼 o, win (child i o p) at first
  unfold totalLoss
  linarith only [first,both]

end ProtogaLattice.Exec.IVC.CheckpointEightRate
