import ProtogaLattice.Spec.IVC.Scheme.V1

/-! # Zero extension of the clear decider witness -/

namespace ProtogaLattice.Relations

open Matrix

/-- An arbitrary opening on the first `n` columns of an Ajtai key has the same commitment
when extended by zero to the full key width. -/
theorem mulVec_padZero {R : Type*} [CommRing R] {κ n m : ℕ} (h : n ≤ m)
    (A : Matrix (Fin κ) (Fin m) R) (v : Fin n → R) :
    A *ᵥ padZero v = A.submatrix id (Fin.castLE h) *ᵥ v := by
  funext i
  simp only [mulVec, dotProduct, submatrix_apply, id]
  rw [← Finset.sum_subset (Finset.subset_univ
    ((Finset.univ : Finset (Fin n)).map (Fin.castLEEmb h))), Finset.sum_map]
  · simp [padZero]
  · intro j _ hj
    have hjn : ¬ j.val < n := fun hlt => hj (Finset.mem_map.mpr
      ⟨⟨j.val, hlt⟩, Finset.mem_univ _, Fin.ext rfl⟩)
    simp [padZero, hjn]

end ProtogaLattice.Relations

namespace ProtogaLattice.Exec.IVC.LaneIVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t live : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (NonSquare q r)] [NeZero N] (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- DR-018’s final check on a live witness uses its prefix for the commitment and norm,
and supplies zero past the prefix to the lane row equation. -/
theorem finalCheck_padZero (h : live ≤ 2 ^ ℓ₁) (n : ℕ) (U : X.types.Running)
    (w : Fin live → RqC q N) :
    X.finalCheck n U (padZero w) ↔
      n ≤ X.L ∧ X.key.submatrix id (Fin.castLE h) *ᵥ w = U.cm ∧
      (∑ c : Fin 2, pow U.β c * laneRowsC X.lay X.idx X.bits X.dk.cs U (padZero w) c) = U.e ∧
      ∀ j, RqC.infNorm (w j) ≤ n * X.T * (X.b - 1) := by
  simp only [finalCheck, laneDecide, withTab, Bool.and_eq_true, decide_eq_true_eq,
    List.all_eq_true, List.mem_finRange, true_implies, mulVec_padZero h]
  have norm : (∀ j : Fin (2 ^ ℓ₁), RqC.infNorm (padZero w j) ≤ n * X.T * (X.b - 1)) ↔
      ∀ j, RqC.infNorm (w j) ≤ n * X.T * (X.b - 1) := by
    constructor
    · intro allNorm j
      simpa [padZero] using allNorm (Fin.castLE h j)
    · intro prefixNorm j
      unfold padZero
      split_ifs with hj
      · exact prefixNorm _
      · rw [show RqC.infNorm (0 : RqC q N) = 0 from (rqcNorm q N).norm_zero]
        exact Nat.zero_le _
  rw [norm]
  tauto

end ProtogaLattice.Exec.IVC.LaneIVC
