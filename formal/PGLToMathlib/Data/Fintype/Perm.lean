module

public import Mathlib.Data.Fintype.Perm
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# Permutations that extend a partial injection

A permutation of a finite type `α` drawn uniformly, conditioned on its values on a finite set `s`,
is lazily sampled: the conditioned permutations send a new point to every unused value equally
often, and they take every unused point to a given unused value equally often.

* `Equiv.Perm.card_eqOn_apply_eq`: for `x ∉ s` and values `y, y'` outside `f '' s`, as many
  permutations that agree with `f` on `s` send `x` to `y` as send `x` to `y'`.
* `Equiv.Perm.card_eqOn_symm_apply_eq`: for a value `y` outside `f '' s` and points `x, x' ∉ s`, as
  many of them send `x` to `y` as send `x'` to `y`.
* `Equiv.Perm.card_eqOn`: when `f` is injective on `s`, there are `(card α − #s)!` permutations
  that agree with `f` on `s`.
-/

@[expose] public section

open Finset

namespace Equiv.Perm

variable {α : Type*} [Fintype α] [DecidableEq α]

/-- Swapping two values outside `f '' s` after a permutation preserves agreement with `f` on `s`
and moves `x`'s value from one to the other. -/
theorem card_eqOn_apply_eq {s : Finset α} {f : α → α} {x y y' : α}
    (hy : y ∉ s.image f) (hy' : y' ∉ s.image f) :
    #{σ : Perm α | (∀ z ∈ s, σ z = f z) ∧ σ x = y} =
      #{σ : Perm α | (∀ z ∈ s, σ z = f z) ∧ σ x = y'} := by
  have key : ∀ {a b : α}, a ∉ s.image f → b ∉ s.image f → ∀ σ : Perm α,
      ((∀ z ∈ s, σ z = f z) ∧ σ x = a) →
        (∀ z ∈ s, (swap a b * σ) z = f z) ∧ (swap a b * σ) x = b := by
    intro a b ha hb σ ⟨hs, hx⟩
    refine ⟨fun z hz => ?_, by simp [hx]⟩
    have hfa : f z ≠ a := fun h => ha (mem_image.mpr ⟨z, hz, h⟩)
    have hfb : f z ≠ b := fun h => hb (mem_image.mpr ⟨z, hz, h⟩)
    simp [hs z hz, swap_apply_of_ne_of_ne hfa hfb]
  refine card_bij (fun σ _ => swap y y' * σ) (fun σ hσ => ?_) (fun σ _ τ _ h => ?_)
    (fun τ hτ => ?_)
  · simp only [mem_filter, mem_univ, true_and] at hσ ⊢
    exact key hy hy' σ hσ
  · exact mul_left_cancel h
  · simp only [mem_filter, mem_univ, true_and] at hτ
    refine ⟨swap y' y * τ, ?_, ?_⟩
    · simp only [mem_filter, mem_univ, true_and]
      exact key hy' hy τ hτ
    · rw [← mul_assoc, swap_comm y y', swap_mul_self, one_mul]

/-- Swapping two points outside `s` before a permutation preserves agreement with `f` on `s` and
moves the point sent to `y` from one to the other. -/
theorem card_eqOn_symm_apply_eq {s : Finset α} {f : α → α} {x x' y : α}
    (hx : x ∉ s) (hx' : x' ∉ s) :
    #{σ : Perm α | (∀ z ∈ s, σ z = f z) ∧ σ x = y} =
      #{σ : Perm α | (∀ z ∈ s, σ z = f z) ∧ σ x' = y} := by
  have key : ∀ {a b : α}, a ∉ s → b ∉ s → ∀ σ : Perm α,
      ((∀ z ∈ s, σ z = f z) ∧ σ a = y) →
        (∀ z ∈ s, (σ * swap a b) z = f z) ∧ (σ * swap a b) b = y := by
    intro a b ha hb σ ⟨hs, hy⟩
    refine ⟨fun z hz => ?_, by simp [hy]⟩
    have hza : z ≠ a := fun h => ha (h ▸ hz)
    have hzb : z ≠ b := fun h => hb (h ▸ hz)
    simp [swap_apply_of_ne_of_ne hza hzb, hs z hz]
  refine card_bij (fun σ _ => σ * swap x x') (fun σ hσ => ?_) (fun σ _ τ _ h => ?_)
    (fun τ hτ => ?_)
  · simp only [mem_filter, mem_univ, true_and] at hσ ⊢
    exact key hx hx' σ hσ
  · exact mul_right_cancel h
  · simp only [mem_filter, mem_univ, true_and] at hτ
    refine ⟨τ * swap x' x, ?_, ?_⟩
    · simp only [mem_filter, mem_univ, true_and]
      exact key hx' hx τ hτ
    · rw [mul_assoc, swap_comm x' x, swap_mul_self, mul_one]

/-- The permutations that agree with `f` on `s` and send a new point `x` to a value already taken
by `f` on `s`: none. -/
theorem card_eqOn_apply_eq_of_mem {s : Finset α} {f : α → α} {x y : α} (hx : x ∉ s)
    (hy : y ∈ s.image f) : #{σ : Perm α | (∀ z ∈ s, σ z = f z) ∧ σ x = y} = 0 := by
  rw [card_eq_zero, filter_eq_empty_iff]
  rintro σ - ⟨hs, hσ⟩
  obtain ⟨z, hz, rfl⟩ := mem_image.mp hy
  exact hx (σ.injective (hσ.trans (hs z hz).symm) ▸ hz)

/-- Every unused value is taken by `x` on a `1/(card α − #s)` share of the permutations that agree
with an injective `f` on `s`: there are `(card α − #s)!` of them in all. -/
theorem card_eqOn {s : Finset α} {f : α → α} (hf : Set.InjOn f s) :
    #{σ : Perm α | ∀ z ∈ s, σ z = f z} = (Fintype.card α - #s).factorial := by
  induction s using Finset.induction_on with
  | empty => simp [Fintype.card_perm]
  | insert x s hx ih =>
    have hfs : Set.InjOn f s := hf.mono (by simp)
    have hfx : f x ∉ s.image f := by
      intro h
      obtain ⟨z, hz, hzx⟩ := mem_image.mp h
      exact hx (hf (by simp [hz]) (by simp) hzx ▸ hz)
    have hsize : #(s.image f) = #s := card_image_of_injOn hfs
    have hlt : #s < Fintype.card α := by
      calc #s = #(s.image f) := hsize.symm
        _ < #(insert (f x) (s.image f)) := by rw [card_insert_of_notMem hfx]; omega
        _ ≤ Fintype.card α := card_le_univ _
    -- Split the permutations that extend `f` on `s` by the value they give `x`.
    have hsplit : #{σ : Perm α | ∀ z ∈ s, σ z = f z} =
        ∑ y ∈ (s.image f)ᶜ, #{σ : Perm α | (∀ z ∈ s, σ z = f z) ∧ σ x = y} := by
      rw [card_eq_sum_card_fiberwise (f := fun σ : Perm α => σ x) (t := (s.image f)ᶜ)]
      · exact sum_congr rfl fun y _ => by rw [filter_filter]
      · intro σ hσ
        simp only [coe_filter, Set.mem_ofPred_eq, mem_univ, true_and] at hσ
        rw [mem_coe, mem_compl]
        intro h
        obtain ⟨z, hz, hzx⟩ := mem_image.mp h
        exact hx ((σ.injective ((hσ z hz).trans hzx)).symm ▸ hz)
    rw [sum_const_nat (m := #{σ : Perm α | (∀ z ∈ s, σ z = f z) ∧ σ x = f x})
      (fun y hy => card_eqOn_apply_eq (mem_compl.mp hy) hfx), card_compl, hsize, ih hfs] at hsplit
    have hcard : Fintype.card α - #(insert x s) + 1 = Fintype.card α - #s := by
      rw [card_insert_of_notMem hx]; omega
    have hfilter : #{σ : Perm α | ∀ z ∈ insert x s, σ z = f z} =
        #{σ : Perm α | (∀ z ∈ s, σ z = f z) ∧ σ x = f x} := by
      congr 1
      ext σ
      simp [and_comm]
    rw [hfilter]
    rw [← hcard, Nat.factorial_succ] at hsplit
    exact (Nat.eq_of_mul_eq_mul_left (Nat.succ_pos _) hsplit.symm)

end Equiv.Perm
