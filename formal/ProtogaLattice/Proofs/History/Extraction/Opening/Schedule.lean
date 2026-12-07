import ProtogaLattice.Proofs.History.Extraction.Chain.Loss

/-! # Stage-specific bounds for the first failed opening in a finite chain -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryOpeningSchedule

open Protocols.IVC CompactRecursiveChain HistoryChainLoss HistoryChainSoundness

/-- At each stage, bound the mass that reaches its first failed opening. -/
def Within {s : TapeState} {n : ℕ} (ch : Chain s n) (eligible : s.Tape → Prop) (stage : ℕ)
    (allowance : ℕ → ℚ) : Prop :=
  match ch with
  | .nil _ => True
  | .cons k _ _ answer _ _ rest =>
    mass (fun u : s.Tape × Coins k => eligible u.1 ∧ ¬ Opens (s.record u.1) (answer u.1 u.2)) ≤ allowance stage ∧
      Within rest (fun u => eligible u.1 ∧ Opens (s.record u.1) (answer u.1 u.2)) (stage+1) allowance

/-- Finite accumulation of stage errors, following the approach of
`Tower.sum_gam_le` in Anthropic's invariant-subspace formalization.
https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/Minimal/Tower.lean#L152 -/
theorem sum_le {s : TapeState} {n : ℕ} (ch : Chain s n) (eligible : s.Tape → Prop)
    (stage : ℕ) (allowance : ℕ → ℚ) (bound : Within ch eligible stage allowance) :
    firstFailureSum ch eligible ≤ ∑ j ∈ Finset.range n, allowance (stage+j) := by
  induction ch generalizing stage with
  | nil => simp [firstFailureSum]
  | cons k ext run answer admitted correct rest ih =>
    rw [firstFailureSum,Finset.sum_range_succ']
    have tail := ih _ (stage+1) bound.2
    simpa only [Nat.add_zero, add_assoc, add_left_comm, add_comm] using add_le_add bound.1 tail

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryOpeningSchedule
