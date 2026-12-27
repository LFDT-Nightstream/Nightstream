import tests.Whiteout.ResidualForms

/-! # Cancellation probability for a fixed residual input -/

namespace Whiteout.Residual

noncomputable section

variable {K : Type} [Field K]

abbrev Labels (r : Relation K) := Fin (forms r).length → K

def extend (r : Relation K) (w : Labels r) (i : ℕ) : K :=
  if h : i < (forms r).length then w ⟨i, h⟩ else 0

abbrev CancelledLabels (r : Relation K) (pads : Slots K) :=
  {w : Labels r // cancelled r pads (extend r w)}

private theorem extend_get (r : Relation K) (w : Labels r) (i : Fin (forms r).length) :
    extend r w i.val = w i := by simp [extend, i.isLt]

private def required (r : Relation K) (pads : Slots K) (i : Fin (forms r).length)
    (w : Labels r) : K :=
  -(∑ j ∈ Finset.univ.erase i, w j * value r pads j) / value r pads i

private theorem required_update (r : Relation K) (pads : Slots K)
    (i : Fin (forms r).length) (w : Labels r) (x : K) :
    required r pads i (Function.update w i x) = required r pads i w := by
  unfold required
  congr 2
  exact Finset.sum_congr rfl (fun j hj => by rw [Function.update_of_ne (Finset.mem_erase.mp hj).1])

private theorem required_iff [DecidableEq K] (r : Relation K) (pads : Slots K)
    (i : Fin (forms r).length) (bad : value r pads i ≠ 0) (w : Labels r) :
    cancelled r pads (extend r w) ↔ w i = required r pads i w := by
  have invalid : r.check pads ≠ true :=
    fun ok => bad ((forms_iff r pads).mpr ok _ (List.get_mem _ i))
  rw [cancelled_iff, and_iff_left invalid, aggregate_apply]
  simp only [extend_get, required]
  rw [eq_div_iff bad, ← add_eq_zero_iff_eq_neg,
    Finset.add_sum_erase _ (fun j => w j * value r pads j) (Finset.mem_univ i)]

private def replaceLabel [DecidableEq K] (r : Relation K) (pads : Slots K)
    (i : Fin (forms r).length) (bad : value r pads i ≠ 0) :
    CancelledLabels r pads × K ≃ Labels r where
  toFun pair := Function.update pair.1.val i pair.2
  invFun w :=
    (⟨Function.update w i (required r pads i w), by
      rw [required_iff r pads i bad, Function.update_self, required_update]⟩, w i)
  left_inv pair := by
    obtain ⟨⟨w, h⟩, x⟩ := pair
    simp only [required_update, Function.update_self, Function.update_idem,
      ← (required_iff r pads i bad w).mp h, Function.update_eq_self]
  right_inv w := by simp only [Function.update_idem, Function.update_eq_self]

theorem cancelled_card [Fintype K] [DecidableEq K] (r : Relation K) (pads : Slots K)
    (invalid : r.check pads ≠ true) :
    Nat.card (CancelledLabels r pads) * Fintype.card K = Fintype.card K ^ (forms r).length := by
  rw [ne_eq, ← forms_iff] at invalid
  push Not at invalid
  obtain ⟨f, hf, bad⟩ := invalid
  obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hf
  have count := Nat.card_congr (replaceLabel r pads i bad)
  rw [Nat.card_prod, Nat.card_eq_fintype_card (α := K), Nat.card_eq_fintype_card (α := Labels r),
    Fintype.card_fun, Fintype.card_fin] at count
  exact count

theorem cancelled_bound [Fintype K] [DecidableEq K] (r : Relation K) (pads : Slots K) :
    Nat.card (CancelledLabels r pads) * Fintype.card K ≤ Fintype.card K ^ (forms r).length := by
  by_cases ok : r.check pads = true
  · have : IsEmpty (CancelledLabels r pads) :=
      ⟨fun w => ((cancelled_iff r pads _).mp w.property).2 ok⟩
    simp
  · exact le_of_eq (cancelled_card r pads ok)

end
end Whiteout.Residual
