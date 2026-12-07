import ProtogaLattice.Proofs.Security.Oracle.Collision
import Mathlib.SetTheory.Cardinal.Finite

/-!
# Counting accepted draws in bins that have few accepting alternatives
-/

namespace ProtogaLattice.RoK.RetryBins

open Finset

variable {B C W : Type*}

open scoped Classical in
noncomputable def successes [Fintype C] (e : (B × C) ≃ W) (accept : W → Prop) (b : B) :=
  univ.filter fun c => accept (e (b,c))

def Sparse [Fintype C] (e : (B × C) ≃ W) (accept : W → Prop) (k : ℕ) (w : W) :=
  accept w ∧ (successes e accept (e.symm w).1).card ≤ k

open scoped Classical in
theorem sparse_count [Finite B] [Fintype C] (e : (B × C) ≃ W) (accept : W → Prop) (k : ℕ) :
    Fintype.card C * Nat.card {w // Sparse e accept k w} ≤ k * Nat.card W := by
  classical
  let _ : Fintype B := Fintype.ofFinite _
  let s := univ.filter fun a : B × C => accept (e a) ∧ (successes e accept a.1).card ≤ k
  have count : Nat.card {w // Sparse e accept k w} = s.card := by
    let transfer := e.subtypeEquiv (p := fun a => accept (e a) ∧ (successes e accept a.1).card ≤ k)
      (q := Sparse e accept k) (fun a => by simp only [Sparse,Equiv.symm_apply_apply])
    rw [← Nat.card_congr transfer,Nat.card_eq_fintype_card,Fintype.card_subtype]
  have bound (b : B) : (s.filter fun z => z.1=b).card ≤ k := by
    by_cases thin : (successes e accept b).card ≤ k
    · apply le_trans _ thin
      apply card_le_card_of_injOn Prod.snd
      · intro z hz
        obtain ⟨hz,eqn⟩ := mem_filter.mp hz
        exact mem_filter.mpr ⟨mem_univ _,eqn ▸ (mem_filter.mp hz).2.1⟩
      · intro z hz y hy eqn
        exact Prod.ext ((mem_filter.mp hz).2.trans (mem_filter.mp hy).2.symm) eqn
    · have empty : (s.filter fun z => z.1=b) = ∅ := by
        apply filter_eq_empty_iff.mpr
        intro z hz eqn
        exact thin (eqn ▸ (mem_filter.mp hz).2.2)
      simp [empty]
  have small : s.card ≤ Fintype.card B*k := by
    rw [card_eq_sum_card_fiberwise (s := s) (f := Prod.fst) (t := univ) (fun _ _ => mem_univ _)]
    simpa using sum_le_sum (s := univ) (fun b _ => bound b)
  rw [count,← Nat.card_congr e,Nat.card_prod,Nat.card_eq_fintype_card,Nat.card_eq_fintype_card]
  exact (Nat.mul_le_mul_left _ small).trans_eq (by ac_rfl)

end ProtogaLattice.RoK.RetryBins
