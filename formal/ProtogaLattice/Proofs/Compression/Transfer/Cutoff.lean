import ProtogaLattice.Proofs.Compression.Transfer.ReportMachine

/-! # Probability lost by capping a solver's cost -/

namespace ProtogaLattice.Exec.IVC.Lane.ReplayWork.Solver

open Finset Compression.Game
open scoped Classical BigOperators

variable {α : Type} (a : Solver) (H : ℕ) (verify : List Bool → Option α)

noncomputable def cut (r : a.Coins) : Option α :=
  if a.cost r ≤ H then verify (a.output r) else none

theorem cutoff_sharp (E : Option α → Prop) :
    chance (fun r => E (verify (a.output r))) ≤ chance (fun r => E (a.cut H verify r)) +
      chance (fun r => H < a.cost r ∧ E (verify (a.output r)) ∧ ¬ E none) := by
  unfold chance
  rw [← expect_add_distrib]
  refine expect_le_expect fun r _ => ?_
  by_cases h : a.cost r ≤ H
  · simp [cut, h, not_lt.mpr h]
  · by_cases yes : E (verify (a.output r)) <;> by_cases empty : E none <;>
      simp [cut, h, lt_of_not_ge h, yes, empty]

theorem cutoff (E : Option α → Prop) :
    chance (fun r => E (verify (a.output r))) ≤
      chance (fun r => E (a.cut H verify r)) + a.mean / ((H : ℝ) + 1) := by
  refine (a.cutoff_sharp H verify E).trans (add_le_add le_rfl ?_)
  rw [chance, mean, expect_div]
  refine expect_le_expect fun r _ => ?_
  split
  next hit =>
    rw [le_div_iff₀ (by positivity), one_mul]
    exact_mod_cast (Nat.succ_le_of_lt hit.1)
  · positivity

end ProtogaLattice.Exec.IVC.Lane.ReplayWork.Solver
