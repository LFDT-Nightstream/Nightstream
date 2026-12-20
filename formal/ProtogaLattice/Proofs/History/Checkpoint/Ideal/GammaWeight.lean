import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnSearch
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Trials.EntryRetry
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Work
import ProtogaLattice.Proofs.History.Checkpoint.Block.Chosen

/-! # Acceptance-weighted cost and failure of a fresh gamma search -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped Classical BigOperators

variable {α : Type} (test : α → Bool) (n : ℕ)

variable [Fintype α] [Nonempty α]

theorem weighted_miss [DecidableEq α] :
    (𝔼 g : α, if test g then (𝔼 t : Retry.Tape α n,
      Retry.miss (fun y => decide (g = y)) (Retry.search test n t).1) else 0) ≤
      1/((n:ℝ)+1) + 1/(Fintype.card α:ℝ) := by
  have atom (g : α) : (𝔼 y, if y = g then (1:ℝ) else 0) ≤ 1/(Fintype.card α:ℝ) := by
    rw [Fintype.expect_eq_sum_div_card]
    simp
  simpa only [id_eq, eq_comm] using (CheckpointEntryRetry.retry_test test id n _ atom).1

theorem weighted_work :
    (𝔼 g : α, if test g then (𝔼 t : Retry.Tape α n, ((Retry.search test n t).2:ℝ)) else 0) ≤ 1 := by
  simp_rw [Retry.cost]
  rw [weighted_const, mul_comm, Retry.calls_times_success]
  have hr : 0 ≤ Retry.rejects test := expect_nonneg fun _ _ => by split <;> norm_num
  exact sub_le_self _ (pow_nonneg hr n)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
