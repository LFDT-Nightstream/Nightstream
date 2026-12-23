import ProtogaLattice.Spec.Accumulation.Hash.Family
import ProtogaLattice.Proofs.Accumulation.Hash.EquationSystem

/-!
# Padded families of instances

Paper: ePrint 2025/753, Theorem 9.1 and Remark 9.3.

* `padCube_of_lt`, `padCube_symm`, `padCube_forall`: the values of a padded family.
* `familySat_padCube_iff`: a family of at most `2^λ` pairs padded with a satisfying pair is
  satisfying exactly when the family is.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.Exec

section Pad

variable {α : Type*} {l lam : ℕ}

theorem padCube_of_lt (fill : α) (v : Fin l → α) {i : Fin lam → Bool}
    (h : (binEquiv lam i).val < l) : padCube fill v i = v ⟨(binEquiv lam i).val, h⟩ :=
  dite_eq_left h

/-- Value `j` of the family sits at the point of index `j`. -/
theorem padCube_symm (fill : α) (v : Fin l → α) (h : l ≤ 2 ^ lam) (j : Fin l) :
    padCube fill v ((binEquiv lam).symm ⟨j.val, j.isLt.trans_le h⟩) = v j := by
  have hj : (binEquiv lam ((binEquiv lam).symm ⟨j.val, j.isLt.trans_le h⟩)).val < l := by
    rw [Equiv.apply_symm_apply]
    exact j.isLt
  rw [padCube_of_lt fill v hj]
  exact congrArg v (Fin.ext (show (binEquiv lam ((binEquiv lam).symm _)).val = j.val from
    congrArg Fin.val ((binEquiv lam).apply_symm_apply _)))

theorem padCube_forall {P : α → Prop} {fill : α} {v : Fin l → α} (hf : P fill)
    (hv : ∀ j, P (v j)) (i : Fin lam → Bool) : P (padCube fill v i) := by
  unfold padCube
  split_ifs
  · exact hv _
  · exact hf

end Pad

/-- A family of at most `2^λ` pairs padded with a satisfying pair is satisfying exactly when the
family is. -/
theorem familySat_padCube_iff {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k l lam : ℕ}
    (S : EquationSystem F m κ k) (h : l ≤ 2 ^ lam) {xf : Fin κ → K} {wf : Fin k → K}
    (hf : S.Sat xf wf) (xs : Fin l → Fin κ → K) (ws : Fin l → Fin k → K) :
    (∀ i : Fin lam → Bool, S.Sat (padCube (xf, wf) (fun j => (xs j, ws j)) i).1
      (padCube (xf, wf) (fun j => (xs j, ws j)) i).2) ↔ S.FamilySat xs ws := by
  constructor
  · intro hp j
    have := hp ((binEquiv lam).symm ⟨j.val, j.isLt.trans_le h⟩)
    rwa [padCube_symm _ _ h j] at this
  · intro hs
    exact padCube_forall (P := fun p : (Fin κ → K) × (Fin k → K) => S.Sat p.1 p.2) hf hs

end ProtogaLattice.Protocols.HashAccumulation
