import tests.Research.SingleRefresh.Rebase

/-! # Light subtraction and weighted refresh recomposition -/

namespace ProtogaLattice.Research.TwoAccumulator.LocalWalk
variable {R W Y : Type} [Ring R] [AddCommGroup W] [Module R W] [AddCommGroup Y] [Module R Y]

theorem light_predecessor (cm : W →ₗ[R] Y) (a : R) (out fresh : W) (parent freshCm : Y)
    (hout : cm out = parent + a • freshCm) (hf : cm fresh = freshCm) :
    cm (out - a • fresh) = parent ∧ out = (out - a • fresh) + a • fresh := by
  exact ⟨by rw [map_sub, map_smul, hout, hf, add_sub_cancel_right], (sub_add_cancel _ _).symm⟩

theorem weighted_predecessor {digits : ℕ} (cm : W →ₗ[R] Y) (weights : Fin digits → R)
    (child : Fin digits → W) (childCm : Fin digits → Y) (parent : Y)
    (h : ∀ i, cm (child i) = childCm i)
    (recompose : ∑ i, weights i • childCm i = parent) :
    cm (∑ i, weights i • child i) = parent := by
  simp only [map_sum, map_smul, h, recompose]

theorem refresh_predecessor (cm : W →ₗ[R] Y) (weights : Fin 14 → R)
    (child : Fin 14 → W) (childCm : Fin 14 → Y) (parent : Y)
    (h : ∀ i, cm (child i) = childCm i)
    (recompose : ∑ i, weights i • childCm i = parent) :
    cm (∑ i, weights i • child i) = parent :=
  weighted_predecessor cm weights child childCm parent h recompose

end ProtogaLattice.Research.TwoAccumulator.LocalWalk
