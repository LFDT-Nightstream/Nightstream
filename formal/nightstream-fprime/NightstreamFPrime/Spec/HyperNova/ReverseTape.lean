import Mathlib.Algebra.Order.BigOperators.Expect
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Basic.Real.Basic

set_option autoImplicit false

namespace NightstreamFPrime.Spec.HyperNova.ReverseTape

open scoped BigOperators

variable {Row : Type*} [Fintype Row] [Nonempty Row]

def takeRows {n j : ℕ} (within : j ≤ n) (tape : Fin n → Row) : Fin j → Row :=
  fun i => tape (Fin.castLE within i)

omit [Nonempty Row] in
theorem expect_snoc (n : ℕ) (f : (Fin (n+1) → Row) → ℝ) :
    𝔼 tape, f tape = 𝔼 past : Fin n → Row, 𝔼 fresh : Row, f (Fin.snoc past fresh) := by
  rw [Finset.expect_comm]
  rw [← Finset.expect_product' Finset.univ Finset.univ (fun fresh past => f (Fin.snoc past fresh)),
    Finset.univ_product_univ]
  exact Fintype.expect_equiv (Fin.snocEquiv fun _ => Row).symm _ _ fun tape => by
    simp [Fin.snocEquiv, Fin.snoc_init_self]

theorem expect_prefix {j n : ℕ} (within : j ≤ n) (f : (Fin j → Row) → ℝ) :
    (𝔼 tape : Fin n → Row, f (takeRows within tape)) = 𝔼 past, f past := by
  induction n, within using Nat.le_induction with
  | base => rfl
  | succ n h ih =>
    rw [expect_snoc n]
    have same (past : Fin n → Row) (fresh : Row) :
        takeRows (h.step) (Fin.snoc past fresh) = takeRows h past := by
      funext i
      exact Fin.snoc_castSucc (α := fun _ => Row) fresh past (Fin.castLE h i)
    simp_rw [same, Finset.expect_const Finset.univ_nonempty]
    exact ih

theorem expect_stage {j n : ℕ} (within : j < n) (f : (Fin j → Row) → Row → ℝ) :
    (𝔼 tape : Fin n → Row, f (takeRows within.le tape) (tape ⟨j, within⟩)) =
      𝔼 past, 𝔼 fresh, f past fresh := by
  have truncate := expect_prefix within (fun tape : Fin (j+1) → Row => f (Fin.init tape) (tape (Fin.last j)))
  change (𝔼 tape : Fin n → Row,
    f (Fin.init (takeRows within tape)) (takeRows within tape (Fin.last j))) = _
  rw [truncate, expect_snoc j]
  simp only [Fin.init_snoc, Fin.snoc_last]

end NightstreamFPrime.Spec.HyperNova.ReverseTape
