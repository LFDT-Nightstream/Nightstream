import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.SelectedCharge
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Nested.Block

/-! # Probability and expected report calls for four branches of an adaptively chosen fold -/

namespace ProtogaLattice.Exec.IVC.CheckpointFourRate
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit CheckpointBlockVisits
  CheckpointPermutation CheckpointBlockWork CheckpointSelectedCharge CheckpointNestedBlock CheckpointAlphaBlock
  CheckpointBlockYield CheckpointSampledWork Finset Fintype
open scoped BigOperators
variable (a : Application) (seed : List UInt8)

noncomputable def yieldAt (n m slack : ℕ) : Meter a seed :=
  fun x k h f r p => 𝔼 i, 𝔼 o, win (tree f r (report a seed x k h) slack n m i o p.val)

noncomputable def callsAt (n m slack : ℕ) : Meter a seed :=
  fun x k h f r p => 𝔼 i, 𝔼 o, ((treeCalls p f r (report a seed x k h) slack n m i o) : ℝ)

theorem branch_le {α : Type} {x : Block} {h : List (Block × Block)}
    (p : Completion h) (f : x ∉ h.map Prod.fst) (r : h.length < Params.v1Modulus^5)
    (read : World → Option α) (slack n : ℕ) (coins : Retry.Tape (Coin slack) n) :
    win (branch f r read slack n coins p.val) ≤ win (read p.val) := by
  rw [branch_win]
  unfold win
  split <;> (try split) <;> norm_num

theorem gain_le (n m slack : ℕ) (x k h f r p) :
    yieldAt a seed n m slack x k h f r p ≤ reported a seed x k h f r p := by
  let read := report a seed x k h
  apply expect_le univ_nonempty (fun i _ => ?_)
  apply expect_le univ_nonempty (fun o _ => ?_)
  let alt := fun w : World => branch f r read slack n i (w.trans exchange.symm)
  have outer := branch_le (worldEquiv h p) (fresh_swap h f) (swapRoom r) alt slack m o
  change win (tree f r read slack n m i o p.val) ≤ win (alt (worldEquiv h p).val) at outer
  have base : alt (worldEquiv h p).val = branch f r read slack n i p.val := by
    simp [alt,worldEquiv,Equiv.trans_assoc]
  rw [base] at outer
  exact outer.trans (branch_le p f r read slack n i)

noncomputable def retryLoss (N n m slack : ℕ) : ℝ :=
  (loss N n + n*(1/2^slack)) + (loss N m + m*(1/2^slack))

noncomputable def reportCalls (n m slack : ℕ) : ℝ :=
  1 + (1 + workBias n slack) + (n+1)*(1+workBias m slack)

theorem yield_and_work (A : Producer a seed) (N n m slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, accepted a seed A p) - (capacityLoss N + N*retryLoss N n m slack) ≤
      (𝔼 p : World, measured a seed A (yieldAt a seed n m slack) p) ∧
    (𝔼 p : World, measured a seed A (callsAt a seed n m slack) p) ≤ N*reportCalls n m slack := by
  constructor
  · apply recovery a seed A _ (gain_le a seed n m slack) _ (by unfold retryLoss CheckpointBlockVisit.loss; positivity) N budget room
    intro x k h f r live le
    have low := nested_yield (Classical.choice live) f r (report a seed x k h) slack n m
    have h₁ := loss_mono le room n
    have h₂ := loss_mono le room m
    change (𝔼 p : Completion h, win (report a seed x k h p.val)) -
      (𝔼 p : Completion h, 𝔼 i, 𝔼 o, win (tree f r (report a seed x k h) slack n m i o p.val)) ≤ _
    unfold retryLoss
    linarith
  · refine original_mean a seed A (callsAt a seed n m slack) ?_ (reportCalls n m slack) ?_ N budget room ?_
    · intro x k h f r p
      unfold callsAt
      exact expect_nonneg (fun i _ => expect_nonneg (fun o _ => Nat.cast_nonneg _))
    · unfold reportCalls
      have h₁ := workBias_nonneg n slack
      have h₂ := workBias_nonneg m slack
      positivity
    · intro x k h f r live _
      exact nested_calls (Classical.choice live) f r (report a seed x k h) slack n m

end ProtogaLattice.Exec.IVC.CheckpointFourRate
