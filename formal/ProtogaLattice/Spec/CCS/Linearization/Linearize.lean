import ProtogaLattice.Proofs.Folding.Range.NC

/-!
# A CCS over a field and its polynomial

Decision record: `paper/decisions/DR-010-field-circuits-ccs-linearization.md`, item 3. Source:
Cyclo's Figure 4 and Theorem 5
(`docs/Cyclo-Lightweight-Lattice-based-Folding-via-Partial-Range-Checks_2026-359.md`, Section 7.3),
which follows HyperNova's linearization. The ProtogaLattice paper names it at line 314.

Setting as in `Proofs.Folding.Range.NC`: a base field `K` and an extension `E`. A CCS over `K`
(`FieldCCS`) has `2^ℓn` rows, `2^ℓz` columns, matrices `M_0, …, M_{s−1}` and terms `(c_j, S_j)`.
Row `x` of `z` is `F_x(z) = ∑_j c_j ∏_{l ∈ S_j} (M_l z)_x` (`rowVal`), and `z` satisfies the CCS
when every row is zero (`Sat`).

`poly C z` is `F(X) = ∑_j c_j ∏_{l ∈ S_j} \widetilde{M_l z}(X)` over `E`, of degree at most
`deg = max_j |S_j|` in each variable (`degreeOf_poly_le`), and `F` is `rowVal` on the cube
(`eval_cube_poly`). DR-015's merged sum-check (`Spec.Folding.Merged.FrontEnd`) carries `F` as one of its
terms; standalone Π_CCS, a sum-check on `eq(X, τ) · F(X)` alone, is not part of v1.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.RoK

section ListBounds

variable {σ R : Type*} [CommSemiring R]

theorem degreeOf_list_prod_le (L : List (MvPolynomial σ R)) (j : σ) :
    L.prod.degreeOf j ≤ (L.map (degreeOf j)).sum := by
  induction L with
  | nil => simp [degreeOf_one]
  | cons p L ih =>
    rw [List.prod_cons, List.map_cons, List.sum_cons]
    exact (degreeOf_mul_le _ _ _).trans (add_le_add le_rfl ih)

theorem degreeOf_list_sum_le (L : List (MvPolynomial σ R)) (j : σ) {k : ℕ}
    (h : ∀ p ∈ L, p.degreeOf j ≤ k) : L.sum.degreeOf j ≤ k := by
  induction L with
  | nil => simp [degreeOf_zero]
  | cons p L ih =>
    rw [List.sum_cons]
    exact (degreeOf_add_le _ _ _).trans
      (max_le (h p List.mem_cons_self) (ih fun p hp => h p (List.mem_cons_of_mem _ hp)))

theorem le_foldr_max {L : List ℕ} {a : ℕ} (h : a ∈ L) : a ≤ L.foldr max 0 := by
  induction L with
  | nil => simp at h
  | cons b L ih =>
    rw [List.foldr_cons]
    rcases List.mem_cons.mp h with rfl | h
    · exact le_max_left _ _
    · exact (ih h).trans (le_max_right _ _)

end ListBounds

variable {K E : Type*} [Field K] [Field E] [Algebra K E] {ℓn ℓz s : ℕ}

/-- A CCS over `K` with `2^ℓn` rows and `2^ℓz` columns: matrices `M_0, …, M_{s−1}` and terms
`(c_j, S_j)`, with `S_j` a list of matrix indices. -/
structure FieldCCS (K : Type*) (ℓn ℓz s : ℕ) where
  M : Fin s → (Fin ℓn → Bool) → (Fin ℓz → Bool) → K
  terms : List (K × List (Fin s))

namespace FieldCCS

variable (C : FieldCCS K ℓn ℓz s)

/-- `(M_l z)_x`. -/
def mulVec (l : Fin s) (z : (Fin ℓz → Bool) → K) (x : Fin ℓn → Bool) : K :=
  ∑ b, C.M l x b * z b

/-- Row `x`: `F_x(z) = ∑_j c_j ∏_{l ∈ S_j} (M_l z)_x`. -/
def rowVal (z : (Fin ℓz → Bool) → K) (x : Fin ℓn → Bool) : K :=
  (C.terms.map fun T => T.1 * (T.2.map fun l => C.mulVec l z x).prod).sum

/-- `z` satisfies the CCS: every row is zero. -/
def Sat (z : (Fin ℓz → Bool) → K) : Prop :=
  ∀ x, C.rowVal z x = 0

/-- `deg = max_j |S_j|`. -/
def degree : ℕ :=
  (C.terms.map fun T => T.2.length).foldr max 0

/-- `∑_j c_j ∏_{l ∈ S_j} y_l` over `E`. -/
def combine (y : Fin s → E) : E :=
  (C.terms.map fun T => algebraMap K E T.1 * (T.2.map y).prod).sum

/-- `F(X) = ∑_j c_j ∏_{l ∈ S_j} \widetilde{M_l z}(X)` over `E`. -/
noncomputable def poly (z : (Fin ℓz → Bool) → K) : MvPolynomial (Fin ℓn) E :=
  (C.terms.map fun T => MvPolynomial.C (algebraMap K E T.1) *
    (T.2.map fun l => mle (E := E) (C.mulVec l z)).prod).sum

theorem eval_poly (z : (Fin ℓz → Bool) → K) (r : Fin ℓn → E) :
    eval r (C.poly (E := E) z) = C.combine fun l => eval r (mle (C.mulVec l z)) := by
  simp only [poly, combine, map_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp only [Function.comp_apply, eval_mul, eval_C, map_list_prod, List.map_map]
  rfl

theorem eval_cube_poly (z : (Fin ℓz → Bool) → K) (x : Fin ℓn → Bool) :
    eval (cube x) (C.poly (E := E) z) = algebraMap K E (C.rowVal z x) := by
  rw [eval_poly]
  simp only [combine, rowVal, eval_cube_mle, map_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp only [Function.comp_apply, map_mul, map_list_prod, List.map_map]
  rfl

theorem degreeOf_poly_le (z : (Fin ℓz → Bool) → K) (j : Fin ℓn) :
    (C.poly (E := E) z).degreeOf j ≤ C.degree := by
  refine degreeOf_list_sum_le _ j fun p hp => ?_
  obtain ⟨T, hT, rfl⟩ := List.mem_map.mp hp
  refine (degreeOf_C_mul_le _ _ _).trans ((degreeOf_list_prod_le _ j).trans ?_)
  refine (List.sum_le_length_nsmul _ 1 fun a ha => ?_).trans ?_
  · obtain ⟨p, hp, rfl⟩ := List.mem_map.mp ha
    obtain ⟨l, -, rfl⟩ := List.mem_map.mp hp
    exact degreeOf_mle_le _ j
  · simp only [List.length_map, smul_eq_mul, mul_one]
    exact le_foldr_max (List.mem_map_of_mem hT)

end FieldCCS

end ProtogaLattice.Protocols
