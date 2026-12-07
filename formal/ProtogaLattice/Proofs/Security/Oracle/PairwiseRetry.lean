import Mathlib.GroupTheory.Index
import Mathlib.Algebra.BigOperators.Expect
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith

/-!
# Generating pairwise independent retry indices from a short list of group elements

A seed consists of a uniform offset and one independent uniform mask for each index bit.
Two different retry indices give a uniform pair, over any finite additive commutative group.
-/

namespace ProtogaLattice.RoK.PairwiseRetry

open Finset
open scoped BigOperators

variable {G : Type*} [AddCommGroup G] {k : ℕ}

abbrev Seed (G : Type*) (k : ℕ) := G × (Fin k → G)

def draw (i : Fin k → Bool) : Seed G k →+ G where
  toFun s := s.1 + ∑ j, if i j then s.2 j else 0
  map_zero' := by simp
  map_add' a b := by
    have distribute (j : Fin k) : (if i j then a.2 j + b.2 j else 0) =
        (if i j then a.2 j else 0) + (if i j then b.2 j else 0) := by cases i j <;> simp
    simp only [Prod.fst_add,Prod.snd_add,Pi.add_apply,distribute,Finset.sum_add_distrib]
    abel

def pair (i j : Fin k → Bool) : Seed G k →+ G × G := (draw i).prod (draw j)

theorem draw_single (i : Fin k → Bool) (a b : G) (j : Fin k) :
    draw i (a,Pi.single j b) = a + if i j then b else 0 := by
  change a + ∑ l, (if i l then Pi.single j b l else 0) = _
  rw [Finset.sum_eq_single j]
  · simp
  · intro h _ ne
    rw [Pi.single_eq_of_ne ne]; simp
  · simp

theorem draw_surjective (i : Fin k → Bool) : Function.Surjective (draw (G := G) i) := by
  intro a
  exact ⟨(a,0), by simp [draw]⟩

theorem pair_surjective {i j : Fin k → Bool} (different : i ≠ j) :
    Function.Surjective (pair (G := G) i j) := by
  obtain ⟨d,hd⟩ := Function.ne_iff.mp different
  rintro ⟨a,b⟩
  cases h : i d <;> cases v : j d
  · exact (hd (h.trans v.symm)).elim
  · exact ⟨(a,Pi.single d (b-a)),Prod.ext (by simp [pair,draw_single,h]) (by simp [pair,draw_single,v])⟩
  · exact ⟨(b,Pi.single d (a-b)),Prod.ext (by simp [pair,draw_single,h]) (by simp [pair,draw_single,v])⟩
  · exact (hd (h.trans v.symm)).elim

variable {A B : Type*} [AddCommGroup A] [AddCommGroup B] [Fintype A] [Fintype B] [DecidableEq B]

theorem uniform_preimage (f : A →+ B) (onto : Function.Surjective f) (s : Finset B) :
    (univ.filter (fun a => f a ∈ s)).card * Fintype.card B = s.card * Fintype.card A := by
  let copies := (univ.filter (fun a => f a = 0)).card
  have fibers (b : B) : (univ.filter (fun a => f a = b)).card = copies :=
    AddMonoidHom.card_fiber_eq_of_mem_range f (onto b) (onto 0)
  have counts (t : Finset B) : (univ.filter (fun a => f a ∈ t)).card = t.card * copies := by
    rw [← sum_card_fiberwise_eq_card_filter univ t f]
    simp only [fibers,sum_const,nsmul_eq_mul,Nat.cast_id]
  have size := counts univ
  simp only [mem_univ,filter_true,card_univ] at size
  rw [counts,size,mul_assoc,mul_comm copies]

theorem draw_law [Fintype G] [DecidableEq G] (i : Fin k → Bool) (s : Finset G) :
    (univ.filter (fun a : Seed G k => draw i a ∈ s)).card * Fintype.card G = s.card * Fintype.card (Seed G k) :=
  uniform_preimage (A := Seed G k) (B := G) (draw i) (draw_surjective i) s

theorem pair_law [Fintype G] [DecidableEq G] {i j : Fin k → Bool} (different : i ≠ j) (s t : Finset G) :
    (univ.filter (fun a : Seed G k => draw i a ∈ s ∧ draw j a ∈ t)).card * (Fintype.card G)^2 =
      (s.card*t.card) * Fintype.card (Seed G k) := by
  simpa only [mem_product,pair,AddMonoidHom.prod_apply,card_product,Fintype.card_prod,pow_two]
    using uniform_preimage (A := Seed G k) (B := G × G) (pair i j) (pair_surjective different) (s ×ˢ t)

end ProtogaLattice.RoK.PairwiseRetry
