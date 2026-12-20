import ProtogaLattice.Proofs.Security.Oracle.Trace
import Mathlib.Algebra.Order.BigOperators.Expect
import Mathlib.Basic.Real.Basic

/-!
# Charging distinct oracle addresses in arbitrary query order

Akita (ePrint 2026/1983), Appendix E.2, Claim 1.
-/

namespace ProtogaLattice.RoK.AddressCharge

open scoped BigOperators Classical
open Finset

variable {K B α : Type}

noncomputable def visited (A : OracleComp K B α) (J : K → B) : Finset K :=
  ((A.trace J).map Prod.fst).toFinset

theorem mem_visited_update (A : OracleComp K B α) (J : K → B) (k : K) (b : B) :
    k ∈ visited A (Function.update J k b) ↔ k ∈ visited A J := by
  induction A with
  | pure => simp [visited, OracleComp.trace]
  | query t f ih =>
    by_cases h : t = k
    · simp [visited, OracleComp.trace, h]
    · simpa only [visited, OracleComp.trace, List.map_cons, List.toFinset_cons, mem_insert,
        Ne.symm h, false_or, Function.update_of_ne h] using ih (J t)

theorem card_le (A : OracleComp K B α) (J : K → B) (Q : ℕ) (h : A.QueryBound Q) :
    (visited A J).card ≤ Q := by
  refine (List.toFinset_card_le _).trans ?_
  rw [List.length_map]
  induction h with
  | pure => simp [OracleComp.trace]
  | @query t f Q _ ih => exact Nat.succ_le_succ (ih (J t))

variable [Fintype K] [Fintype B] [Nonempty B]

theorem expect_update (k : K) (f : (K → B) → ℝ) :
    (𝔼 J : K → B, f J) = 𝔼 J : K → B, 𝔼 b : B, f (Function.update J k b) := by
  let swap : (K → B) × B → (K → B) × B := fun p => (Function.update p.1 k p.2, p.1 k)
  have inv : Function.Involutive swap := by
    rintro ⟨J, b⟩
    simp [swap]
  have eq := Fintype.expect_equiv (inv.toPerm swap) (fun p => f (Function.update p.1 k p.2))
    (fun p => f p.1) (fun _ => rfl)
  rw [← univ_product_univ, expect_product, expect_product] at eq
  simpa only [Fintype.expect_const] using eq.symm

theorem sum_bound (A : OracleComp K B α) (price weight : (K → B) → K → ℝ)
    (stable : ∀ (J : K → B) k,
      (𝔼 b : B, price (Function.update J k b) k) ≤ 𝔼 b : B, weight (Function.update J k b) k) :
    (𝔼 J : K → B, ∑ k ∈ visited A J, price J k) ≤
      𝔼 J : K → B, ∑ k ∈ visited A J, weight J k := by
  have expand (s : Finset K) (f : K → ℝ) :
      ∑ k ∈ s, f k = ∑ k, if k ∈ s then f k else 0 := by
    rw [← sum_filter, filter_mem_eq_inter, univ_inter]
  simp only [expand (visited A _), expect_sum_comm]
  refine sum_le_sum fun k _ => ?_
  rw [expect_update k]
  conv_rhs => rw [expect_update k]
  refine expect_le_expect fun J _ => ?_
  by_cases h : k ∈ visited A J
  · simpa only [mem_visited_update, h, ↓reduceIte] using stable J k
  · simp [mem_visited_update, h]

theorem charge (A : OracleComp K B α) (bad : (K → B) → K → Prop) (weight : (K → B) → K → ℝ)
    (stable : ∀ (J : K → B) k,
      (𝔼 b : B, if bad (Function.update J k b) k then (1 : ℝ) else 0) ≤
        𝔼 b : B, weight (Function.update J k b) k) :
    (𝔼 J : K → B, if ∃ k ∈ visited A J, bad J k then (1 : ℝ) else 0) ≤
      𝔼 J : K → B, ∑ k ∈ visited A J, weight J k := by
  calc
    _ ≤ 𝔼 J : K → B, ∑ k ∈ visited A J, if bad J k then (1 : ℝ) else 0 := by
      refine expect_le_expect fun J _ => ?_
      have nonneg (k : K) (_ : k ∈ visited A J) :
          0 ≤ if bad J k then (1 : ℝ) else 0 := by split <;> simp
      split
      · next h =>
        obtain ⟨k, hk, hb⟩ := h
        simpa only [hb, ↓reduceIte] using single_le_sum nonneg hk
      · exact sum_nonneg nonneg
    _ ≤ _ := sum_bound A (fun J k => if bad J k then 1 else 0) weight stable

end ProtogaLattice.RoK.AddressCharge
