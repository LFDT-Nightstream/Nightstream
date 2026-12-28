import tests.Whiteout.ResidualShape

/-! # Bilinear representation of the residual rows -/

namespace Whiteout.Residual

noncomputable section

abbrev Form (K : Type) [Field K] := (K × Slots K) →ₗ[K] (K × Slots K) →ₗ[K] K

variable {K : Type} [Field K]

private def coordinate (i : Fin 359) : (K × Slots K) →ₗ[K] K :=
  (LinearMap.proj i).comp (LinearMap.snd K K (Slots K))

def Affine.linear (a : Affine K) : (K × Slots K) →ₗ[K] K :=
  a.constant • LinearMap.fst K K (Slots K) + (a.terms.map fun t => t.2 • coordinate t.1).sum

def Affine.form (a : Affine K) : Form K :=
  (LinearMap.fst K K (Slots K)).smulRight a.linear

def ProductPair.form (p : ProductPair K) : Form K :=
  (p.masked • LinearMap.fst K K (Slots K) - coordinate p.pad).smulRight p.y.linear

def ProductRow.form (q : ProductRow K) : Form K :=
  ((q.first :: q.rest).map ProductPair.form).sum - q.z.form

def forms (r : Relation K) : List (Form K) :=
  r.affine.form :: r.products.map ProductRow.form

theorem forms_length (p : Inputs K) (eq : Fin 2 → K) (g : K) (wire : Slots K) :
    (forms (build p eq g wire)).length = 15 := by
  rw [forms, List.length_cons, List.length_map, (build_counts p eq g wire).1]

private theorem sum_apply {M : Type} [AddCommMonoid M] [Module K M]
    (xs : List ((K × Slots K) →ₗ[K] M)) (v : K × Slots K) :
    xs.sum v = (xs.map fun f => f v).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih => rw [List.sum_cons, LinearMap.add_apply, ih, List.map_cons, List.sum_cons]

theorem Affine.linear_apply (a : Affine K) (pads : Slots K) :
    a.linear (1, pads) = a.eval pads := by
  simp only [linear, LinearMap.add_apply, LinearMap.smul_apply, LinearMap.fst_apply, smul_eq_mul,
    mul_one, sum_apply, List.map_map, Function.comp_def, coordinate, LinearMap.comp_apply,
    LinearMap.proj_apply, LinearMap.snd_apply, eval]

theorem Affine.form_apply (a : Affine K) (pads : Slots K) :
    a.form (1, pads) (1, pads) = a.eval pads := by
  simp only [form, LinearMap.smulRight_apply, LinearMap.fst_apply, one_smul, linear_apply]

theorem ProductPair.form_apply (p : ProductPair K) (pads : Slots K) :
    p.form (1, pads) (1, pads) = p.eval pads := by
  simp only [form, LinearMap.smulRight_apply, LinearMap.sub_apply, LinearMap.smul_apply,
    LinearMap.fst_apply, smul_eq_mul, mul_one, coordinate, LinearMap.comp_apply,
    LinearMap.proj_apply, LinearMap.snd_apply, Affine.linear_apply, eval]

theorem ProductRow.form_apply (q : ProductRow K) (pads : Slots K) :
    q.form (1, pads) (1, pads) = q.eval pads := by
  simp only [form, LinearMap.sub_apply, sum_apply, List.map_map, Function.comp_def,
    ProductPair.form_apply, Affine.form_apply, eval]

theorem forms_iff [DecidableEq K] (r : Relation K) (pads : Slots K) :
    (∀ f ∈ forms r, f (1, pads) (1, pads) = 0) ↔ r.check pads = true := by
  simp [forms, Relation.check, Affine.form_apply, ProductRow.form_apply]

def aggregate (r : Relation K) (weights : ℕ → K) : Form K :=
  ∑ i : Fin (forms r).length, weights i.val • (forms r).get i

def value (r : Relation K) (pads : Slots K) (i : Fin (forms r).length) : K :=
  (forms r).get i (1, pads) (1, pads)

theorem aggregate_apply (r : Relation K) (weights : ℕ → K) (pads : Slots K) :
    aggregate r weights (1, pads) (1, pads) =
      ∑ i, weights i.val * value r pads i := by
  simp only [aggregate, LinearMap.sum_apply, LinearMap.smul_apply, smul_eq_mul, value]

def cancelled (r : Relation K) (pads : Slots K) (weights : ℕ → K) : Prop :=
  ∃ i, value r pads i ≠ 0 ∧ weights i.val =
    -(∑ j ∈ Finset.univ.erase i, weights j.val * value r pads j) / value r pads i

theorem vanish (r : Relation K) (pads : Slots K) (weights : ℕ → K)
    (good : ¬cancelled r pads weights)
    (zero : aggregate r weights (1, pads) (1, pads) = 0) :
    ∀ f ∈ forms r, f (1, pads) (1, pads) = 0 := by
  intro f hf
  obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hf
  by_contra bad
  change value r pads i ≠ 0 at bad
  apply good
  refine ⟨i, bad, ?_⟩
  rw [eq_div_iff bad, ← add_eq_zero_iff_eq_neg, Finset.add_sum_erase _
    (fun j => weights j.val * value r pads j) (Finset.mem_univ i)]
  exact (aggregate_apply r weights pads).symm.trans zero

theorem cancelled_iff [DecidableEq K] (r : Relation K) (pads : Slots K) (weights : ℕ → K) :
    cancelled r pads weights ↔ aggregate r weights (1, pads) (1, pads) = 0 ∧ r.check pads ≠ true := by
  constructor
  · rintro ⟨i, bad, h⟩
    rw [eq_div_iff bad, ← add_eq_zero_iff_eq_neg, Finset.add_sum_erase _
      (fun j => weights j.val * value r pads j) (Finset.mem_univ i)] at h
    refine ⟨(aggregate_apply r weights pads).trans h, ?_⟩
    intro ok
    exact bad ((forms_iff r pads).mpr ok _ (List.get_mem _ i))
  · rintro ⟨zero, bad⟩
    by_contra good
    exact bad ((forms_iff r pads).mp (vanish r pads weights good zero))

end
end Whiteout.Residual
