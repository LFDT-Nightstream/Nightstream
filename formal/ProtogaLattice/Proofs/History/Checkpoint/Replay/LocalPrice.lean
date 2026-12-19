import ProtogaLattice.Proofs.History.Checkpoint.Replay.DrawCost

/-! # Counting only addresses visited in one checkpoint -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.FinalResponse
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Protocols.IVC Finset Fintype RoK
  ChallengeWords AddressCharge
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet Hit

variable {K α : Type} {seed : List UInt8} {s : Statement seed}
  (src : Source K) (m n : ℕ) (ready : Ready src s)

noncomputable def extraRuns (ready : Ready src s) (n : ℕ) (i : Coins K m)
    (t : Tape (Coins K m) n) : ℕ :=
  (replay src.pick m i.1 i.2).2 +
    prefixCost (executions src m) n t (Checkpoint.run (draw src m ready) n i t).2

include ready in
theorem extra_off (i : Coins K m) (t : Tape (Coins K m) n) (off : src.pick i.1 = none) :
    extraRuns src m ready n i t = 0 := by
  have empty : draw src m ready i = none := by
    unfold draw
    split
    next k U sel found => rw [off] at sel; contradiction
    next => rfl
  simp [extraRuns,Checkpoint.run,empty,prefix_zero,replay,off]

variable [Fintype K] (book : Book K) (A : OracleComp K Word α) (final : K → Prop)
  (selected : Selected src.pick A final)
include ready selected

theorem extra_price :
    (𝔼 i, 𝔼 t : Tape (Coins K m) n, (extraRuns src m ready n i t:ℝ)) ≤
      (𝔼 J, 2 * eligible A final J) + 1 := by
  have inner : (𝔼 i : Coins K m, ((replay src.pick m i.1 i.2).2:ℝ)) ≤ 𝔼 J, eligible A final J := by
    unfold Coins
    rw [← univ_product_univ,expect_product]
    exact replay_price src.pick m A final selected
  have outer := outer_cost (executions src m) (draw src m ready) n
  simp only [executions,Nat.cast_add,Nat.cast_one,expect_add_distrib,Fintype.expect_const] at outer
  simp only [extraRuns,Nat.cast_add,expect_add_distrib,Fintype.expect_const,← Finset.mul_expect]
  linarith only [inner,outer]

theorem loss_price (log : Logged src book A) :
    (𝔼 i, 𝔼 t : Tape (Coins K m) n, missed src m ready n i t) ≤
      (𝔼 J, (eligible A final J * penalty m + bill book A J)) + 1/(n+1) := by
  have lo : 0 ≤ 𝔼 J, bill book A J :=
    expect_nonneg fun _ _ => sum_nonneg fun _ _ => fee_nonneg _
  have inner : (𝔼 i : Coins K m, failure src.pick m i.1 i.2) ≤
      𝔼 J, eligible A final J * penalty m := by
    unfold Coins
    rw [← univ_product_univ,expect_product]
    exact failure_price src.pick m A final selected
  simp only [partition,expect_add_distrib,Fintype.expect_const,add_assoc]
  refine add_le_add inner (weighted _ n _ lo (allowed src m ready) ?_)
  intro w
  unfold fixedHit Coins
  rw [← univ_product_univ,expect_product,Finset.expect_comm]
  exact Finset.expect_le univ_nonempty fun t _ =>
    table_hits book A _ (recorded src m book A ready log t) w

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.FinalResponse
