import Mathlib.Probability.ProbabilityMassFunction.Constructions

/-! # Uniform laws on finite tapes and their marginals -/

namespace ProtogaLattice.Protocols.TwoSlot
open scoped ENNReal

variable {α β : Type} [Fintype α] [Nonempty α] [Fintype β] [Nonempty β]

noncomputable def uniform (α : Type) [Fintype α] [Nonempty α] : PMF α :=
  PMF.ofFintype (fun _ => (Fintype.card α : ℝ≥0∞)⁻¹) (by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    exact ENNReal.mul_inv_cancel (by exact_mod_cast Fintype.card_ne_zero)
      (ENNReal.natCast_ne_top _))

theorem uniform_apply (a : α) : uniform α a = (Fintype.card α : ℝ≥0∞)⁻¹ := rfl

open Classical in
theorem uniform_measure (s : Set α) :
    (uniform α).toOuterMeasure s = (Finset.univ.filter (· ∈ s)).card / Fintype.card α := by
  rw [uniform, PMF.toOuterMeasure_ofFintype_apply, tsum_fintype]
  simp only [Set.indicator_apply]
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, div_eq_mul_inv]

open Classical in
theorem uniform_fst : (uniform (α × β)).map Prod.fst = uniform α := by
  ext a
  rw [← PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_map_apply, uniform_measure,
    uniform_apply]
  have fiber : (Finset.univ.filter (· ∈ (Prod.fst : α × β → α) ⁻¹' {a})) =
      ({a} : Finset α) ×ˢ (Finset.univ : Finset β) := by
    ext ⟨x, y⟩
    simp [eq_comm]
  rw [fiber, Finset.card_product, Finset.card_singleton, one_mul, Finset.card_univ,
    Fintype.card_prod, Nat.cast_mul]
  have hb : (Fintype.card β : ℝ≥0∞) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [ENNReal.div_eq_inv_mul, ENNReal.mul_inv (Or.inr (ENNReal.natCast_ne_top _))
    (Or.inl (ENNReal.natCast_ne_top _)), mul_assoc,
    ENNReal.inv_mul_cancel hb (ENNReal.natCast_ne_top _), mul_one]

end ProtogaLattice.Protocols.TwoSlot
