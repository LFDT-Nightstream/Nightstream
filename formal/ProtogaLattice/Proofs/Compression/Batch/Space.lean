import ProtogaLattice.Proofs.Compression.Batch.Memory

/-! # Each populated word of the solver's scratch memory has a charged access -/

namespace ProtogaLattice.RoK.Batch.Gates

open Finset
open scoped Classical

variable {K ρ α : Type} [Fintype K] {n : ℕ}

def Bank.used (s : Bank K) := univ.filter fun i => (s i).isSome

theorem Bank.insert_bound (s : Bank K) (i : K) (w : Coins) :
    (used (store s i w)).card ≤ (used s).card + 1 := by
  apply le_trans _ (card_insert_le i (used s))
  apply card_le_card
  intro j hj
  by_cases e : j = i
  · exact mem_insert.mpr (.inl e)
  · refine mem_insert.mpr (.inr (mem_filter.mpr ⟨mem_univ _,?_⟩))
    simpa only [store,Function.update_of_ne e] using (mem_filter.mp hj).2

theorem Local.footprint (c : Local K ρ α n) (r : ρ) (s : Bank K) :
    (Bank.used (c.run r s).2).card * fee ≤ (Bank.used s).card * fee + n := by
  induction c generalizing s with
  | wire | fixed => simp only [Local.run,add_zero,le_refl]
  | apply _ _ ih => exact (ih r s).trans (Nat.add_le_add_left (Nat.le_add_right _ _) _)
  | set _ _ ih => exact ih r s
  | pad _ le ih => exact (ih r s).trans (Nat.add_le_add_left le _)
  | pair c d ih ik =>
    have h := ik r (c.run r s).2
    rw [Local.run]
    exact h.trans ((Nat.add_le_add_right (ih r s) _).trans_eq (Nat.add_assoc _ _ _))
  | share c d ih ik =>
    have h := ik (r,(c.run r s).1) (c.run r s).2
    rw [Local.run]
    exact h.trans ((Nat.add_le_add_right (ih r s) _).trans_eq (Nat.add_assoc _ _ _))
  | cell w c ih =>
    rw [Local.run]
    have add := Nat.mul_le_mul_right fee (Bank.insert_bound (c.run r s).2 (c.run r s).1 w)
    rw [Nat.add_mul,one_mul] at add
    exact add.trans ((Nat.add_le_add_right (ih r s) _).trans_eq (Nat.add_assoc _ _ _))

theorem Local.solver_space (c : Local K Key Column (2^116)) (M : Key) :
    (Bank.used (c.run M Bank.empty).2).card ≤ 2^63 := by
  have bound := c.footprint M Bank.empty
  have zero : Bank.used (K := K) Bank.empty = ∅ := by ext; simp [Bank.used,Bank.empty]
  rw [zero,card_empty,zero_mul,zero_add] at bound
  exact (Nat.le_div_iff_mul_le (by decide : 0 < fee)).mpr bound

end ProtogaLattice.RoK.Batch.Gates
