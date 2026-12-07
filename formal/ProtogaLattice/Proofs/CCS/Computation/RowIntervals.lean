import ProtogaLattice.Implementation.CCS.Computation.Field

/-!
# Verification of CCS rows in parallel intervals
-/

namespace ProtogaLattice.Exec.FqCCS

variable {q n M s : ℕ} [NeZero q] (C : FqCCS q n M s)

/-- The original matrices restricted to a worker's half-open interval of public row indices. -/
def rowSlice (lo hi : ℕ) : FqCCS q n M s :=
  { C with mats := fun l => (C.mats l).filter fun c => lo ≤ c.row.val ∧ c.row.val < hi }

theorem rowSlice_mulVec (z : Fin M → Fin q) (l : Fin s) (i : Fin n) {lo hi : ℕ}
    (hlo : lo ≤ i.val) (hhi : i.val < hi) : (C.rowSlice lo hi).mulVecC l z i = C.mulVecC l z i := by
  unfold mulVecC rowSlice
  rw [List.filter_filter]
  congr 1
  apply List.filter_congr
  intro c _
  by_cases h : c.row = i <;> simp [h, hlo, hhi]

theorem rowSlice_value (z : Fin M → Fin q) (i : Fin n) {lo hi : ℕ}
    (hlo : lo ≤ i.val) (hhi : i.val < hi) : (C.rowSlice lo hi).rowValC z i = C.rowValC z i := by
  unfold rowValC
  have terms : (C.rowSlice lo hi).terms = C.terms := rfl
  simp only [terms, rowSlice_mulVec C z _ i hlo hhi]

open Fin.CommRing in
theorem rowValC_past_last (z : Fin M → Fin q) (i : Fin n) (used : ℕ)
    (past : used ≤ i.val) (bound : ∀ l, ∀ c ∈ C.mats l, c.row.val < used)
    (nonempty : ∀ t ∈ C.terms, t.2 ≠ []) : C.rowValC z i = 0 := by
  have zero (l : Fin s) : C.mulVecC l z i = 0 := by
    have empty : (C.mats l).filter (fun c => decide (c.row = i)) = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro c hc
      have lt := bound l c hc
      simp only [decide_eq_true_eq]
      intro eq
      rw [eq] at lt
      omega
    simp [mulVecC, empty]
  unfold rowValC
  apply List.sum_eq_zero
  intro v hv
  obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hv
  obtain ⟨a, as, ha⟩ := List.exists_cons_of_ne_nil (nonempty t ht)
  simp [ha, zero]

/-- Splitting the populated rows among workers and combining their acceptance bits checks the
original relation. Every term contains a matrix, so the rows above the last cell vanish. -/
theorem satC_rowSlices (z : Fin M → Fin q) (used : ℕ) (parts : List (ℕ × ℕ))
    (covers : ∀ i : Fin n, i.val < used → ∃ p ∈ parts, p.1 ≤ i.val ∧ i.val < p.2)
    (bound : ∀ l, ∀ c ∈ C.mats l, c.row.val < used)
    (nonempty : ∀ t ∈ C.terms, t.2 ≠ []) :
    C.satC z = true ↔ ∀ p ∈ parts, ∀ i : Fin n, p.1 ≤ i.val → i.val < p.2 →
      (C.rowSlice p.1 p.2).rowValC z i = 0 := by
  simp only [satC, List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq]
  constructor
  · intro good p _ i lo hi
    simpa only [rowSlice_value C z i lo hi] using good i
  · intro good i
    by_cases h : i.val < used
    · obtain ⟨p, hp, lo, hi⟩ := covers i h
      simpa only [rowSlice_value C z i lo hi] using good p hp i lo hi
    · exact rowValC_past_last C z i used (Nat.le_of_not_lt h) bound nonempty

end ProtogaLattice.Exec.FqCCS
