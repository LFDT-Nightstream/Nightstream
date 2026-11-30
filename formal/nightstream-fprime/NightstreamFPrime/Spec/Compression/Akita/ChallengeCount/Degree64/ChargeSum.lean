import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-! The sum of a charge inequality over a finite set. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ChargeSum

open Finset

theorem sumCharge {α : Type} (pool : Finset α) (charged : α → Prop) [DecidablePred charged]
    (paid budget : α → ℕ)
    (per : ∀ a ∈ pool, (if charged a then 55 else 0) + 3 * paid a ≤ 5 * budget a) :
    55 * (pool.filter charged).card + 3 * (∑ a ∈ pool, paid a) ≤ 5 * (∑ a ∈ pool, budget a) := by
  have count : (∑ a ∈ pool, if charged a then 55 else 0) = 55 * (pool.filter charged).card := by
    rw [← Finset.sum_filter]
    simp [Nat.mul_comm]
  have aggregation : (∑ a ∈ pool, ((if charged a then 55 else 0) + 3 * paid a)) ≤
      ∑ a ∈ pool, 5 * budget a :=
    Finset.sum_le_sum per
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, count] at aggregation
  exact aggregation

theorem sumChargeOfTotals {α : Type} (pool : Finset α) (charged : α → Prop) [DecidablePred charged]
    (paid budget : α → ℕ) (paidTotal budgetTotal : ℕ)
    (paidSum : (∑ a ∈ pool, paid a) = paidTotal)
    (budgetSum : (∑ a ∈ pool, budget a) = budgetTotal)
    (per : ∀ a ∈ pool, (if charged a then 55 else 0) + 3 * paid a ≤ 5 * budget a) :
    55 * (pool.filter charged).card + 3 * paidTotal ≤ 5 * budgetTotal := by
  rw [← paidSum, ← budgetSum]
  exact sumCharge pool charged paid budget per

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ChargeSum
