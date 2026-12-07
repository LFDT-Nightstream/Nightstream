import ProtogaLattice.Foundations.Polynomials.Computation.UPoly
import ProtogaLattice.Foundations.Polynomials.Homog

/-!
# Constraint systems in CCS form

DR-002 (`paper/decisions/DR-002-v1-scope.md`) scopes v1 to constraint maps with `f(0) = 0`, as in
R1CS and CCS. A `CCS R n s σ` has `n` rows, `s` matrices `M_0, …, M_{s−1}` with columns `σ`, and
terms `(c_j, S_j)`. Row `i` is the polynomial `∑_j c_j ∏_{l ∈ S_j} (M_l z)_i` in `z : σ → R`. In
the fold, `σ = Fin m_RP ⊕ Fin m` and `z = (x_RP, w)`. There is no constant entry in `z`: a public
input fixed to `1` plays that role, so R1CS fits (`r1cs`).

Representation:

* a matrix is a list of sparse cells `(row, col, val)` with typed indices, so no entry lies out of
  range; repeated cells add;
* `S_j` is a nonempty multiset of matrix indices, as a list. Nonemptiness rules out a constant
  term, so `f(0) = 0` holds for every CCS (`eval_zero`).

Executable evaluations, each proved equal to Mathlib's evaluation of the polynomial they denote:

* `eval z i = f_i(z)` (`eval_toMvPoly`);
* `evalH d u z i = ∑_j c_j u^{d − |S_j|} ∏_l (M_l z)_i = f_i^h(u, z)` when every `|S_j| ≤ d`
  (`eval_homogenize_toMvPoly`), with DR-001's `f_i^h = homogenize d f_i`;
* `lineH d u₀ u₁ z₀ z₁ i`, the coefficient list of `c ↦ f_i^h(u₀ + c u₁, z₀ + c z₁)`, which is
  `homogenize d f_i` composed with the line `c ↦ (u₀, z₀) + c (u₁, z₁)` (`toPoly_lineH`).

`toMvPoly` is the noncomputable spec. Each term is homogeneous of degree `|S_j|`, which gives the
degree bound `deg f_i ≤ max_j |S_j|` (`totalDegree_toMvPoly_le`) and the closed form of
`homogenize d f_i` (`homogenize_toMvPoly`).
-/

namespace ProtogaLattice.Exec

open MvPolynomial ProtogaLattice.Math

variable {R : Type*} [CommRing R] {n s : ℕ} {σ : Type*}

/-- A sparse matrix entry `M[row, col] = val`. -/
structure Cell (R : Type*) (n : ℕ) (σ : Type*) where
  row : Fin n
  col : σ
  val : R

/-- A CCS term `coeff · ∏_{l ∈ S} M_l z`, with `S` a nonempty multiset of matrix indices. -/
structure Term (R : Type*) (s : ℕ) where
  coeff : R
  S : List (Fin s)
  S_ne_nil : S ≠ []

/-- A constraint system in CCS form: matrices `M_l` with `n` rows and columns `σ`, and terms. -/
structure CCS (R : Type*) (n s : ℕ) (σ : Type*) where
  M : Fin s → List (Cell R n σ)
  terms : List (Term R s)

theorem totalDegree_list_sum_le {L : List (MvPolynomial σ R)} {k : ℕ}
    (h : ∀ p ∈ L, p.totalDegree ≤ k) : L.sum.totalDegree ≤ k := by
  induction L with
  | nil => simp
  | cons p L ih =>
    rw [List.sum_cons]
    exact (totalDegree_add _ _).trans (max_le (h p List.mem_cons_self)
      (ih fun q hq => h q (List.mem_cons_of_mem _ hq)))

namespace CCS

/-- `(M z)_i`, from the cells of row `i`. -/
def mulVecAt (M : List (Cell R n σ)) (z : σ → R) (i : Fin n) : R :=
  (M.map fun e => if e.row = i then e.val * z e.col else 0).sum

/-- Row `i` of the constraint map at `z`: `∑_j c_j ∏_{l ∈ S_j} (M_l z)_i`. -/
def eval (ccs : CCS R n s σ) (z : σ → R) (i : Fin n) : R :=
  (ccs.terms.map fun T => T.coeff * (T.S.map fun l => mulVecAt (ccs.M l) z i).prod).sum

/-- Row `i` of the homogenized map: `∑_j c_j u^{d − |S_j|} ∏_{l ∈ S_j} (M_l z)_i`. -/
def evalH (ccs : CCS R n s σ) (d : ℕ) (u : R) (z : σ → R) (i : Fin n) : R :=
  (ccs.terms.map fun T =>
    T.coeff * u ^ (d - T.S.length) * (T.S.map fun l => mulVecAt (ccs.M l) z i).prod).sum

/-- Row `i` of the homogenized map along the line `c ↦ (u₀ + c u₁, z₀ + c z₁)`, as a polynomial
in `c`. -/
def lineH (ccs : CCS R n s σ) (d : ℕ) (u₀ u₁ : R) (z₀ z₁ : σ → R) (i : Fin n) : UPoly R :=
  UPoly.sum (ccs.terms.map fun T => T.coeff • (UPoly.pow ⟨[u₀, u₁]⟩ (d - T.S.length) *
    UPoly.prod (T.S.map fun l => ⟨[mulVecAt (ccs.M l) z₀ i, mulVecAt (ccs.M l) z₁ i]⟩)))

/-- The largest `|S_j|`, and `0` without terms. -/
def degree (ccs : CCS R n s σ) : ℕ :=
  (ccs.terms.map fun T => T.S.length).foldr max 0

/-- `(M z)_i` as a linear form in `z`. -/
noncomputable def rowPoly (M : List (Cell R n σ)) (i : Fin n) : MvPolynomial σ R :=
  (M.map fun e => if e.row = i then C e.val * X e.col else 0).sum

/-- The spec: row `i` as the polynomial `∑_j c_j ∏_{l ∈ S_j} (M_l z)_i`. -/
noncomputable def toMvPoly (ccs : CCS R n s σ) (i : Fin n) : MvPolynomial σ R :=
  (ccs.terms.map fun T => C T.coeff * (T.S.map fun l => rowPoly (ccs.M l) i).prod).sum

theorem eval_rowPoly (M : List (Cell R n σ)) (z : σ → R) (i : Fin n) :
    MvPolynomial.eval z (rowPoly M i) = mulVecAt M z i := by
  simp only [rowPoly, mulVecAt, map_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun e _ => ?_
  simp only [Function.comp_apply]
  split_ifs <;> simp

/-- The executable `eval` computes Mathlib's evaluation of `toMvPoly`. -/
theorem eval_toMvPoly (ccs : CCS R n s σ) (z : σ → R) (i : Fin n) :
    MvPolynomial.eval z (ccs.toMvPoly i) = ccs.eval z i := by
  simp only [toMvPoly, eval, map_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp [map_list_prod, List.map_map, Function.comp_def, eval_rowPoly]

theorem mulVecAt_zero (M : List (Cell R n σ)) (i : Fin n) : mulVecAt M 0 i = 0 := by
  simp [mulVecAt]

/-- No constant term: `f(0) = 0`. -/
theorem eval_zero (ccs : CCS R n s σ) (i : Fin n) : ccs.eval 0 i = 0 := by
  refine List.sum_eq_zero fun x hx => ?_
  obtain ⟨T, -, rfl⟩ := List.mem_map.mp hx
  obtain ⟨l, hl⟩ := List.exists_mem_of_ne_nil T.S T.S_ne_nil
  rw [List.prod_eq_zero (List.mem_map.mpr ⟨l, hl, mulVecAt_zero _ i⟩), mul_zero]

theorem isHomogeneous_rowPoly (M : List (Cell R n σ)) (i : Fin n) :
    (rowPoly M i).IsHomogeneous 1 := by
  induction M with
  | nil => exact isHomogeneous_zero _ _ _
  | cons e M ih =>
    simp only [rowPoly, List.map_cons, List.sum_cons] at ih ⊢
    refine IsHomogeneous.add ?_ ih
    split_ifs
    · exact isHomogeneous_C_mul_X _ _
    · exact isHomogeneous_zero _ _ _

theorem isHomogeneous_prod_rowPoly (M : Fin s → List (Cell R n σ)) (S : List (Fin s))
    (i : Fin n) : ((S.map fun l => rowPoly (M l) i).prod).IsHomogeneous S.length := by
  induction S with
  | nil => exact isHomogeneous_one _ _
  | cons l S ih =>
    have h := (isHomogeneous_rowPoly (M l) i).mul ih
    rw [Nat.add_comm] at h
    simpa only [List.map_cons, List.prod_cons, List.length_cons] using h

/-- Term `j` of row `i` is homogeneous of degree `|S_j|`. -/
theorem isHomogeneous_term (ccs : CCS R n s σ) (T : Term R s) (i : Fin n) :
    (C T.coeff * (T.S.map fun l => rowPoly (ccs.M l) i).prod).IsHomogeneous T.S.length :=
  (isHomogeneous_prod_rowPoly ccs.M T.S i).C_mul _

omit [CommRing R] in
theorem length_le_degree (ccs : CCS R n s σ) {T : Term R s} (hT : T ∈ ccs.terms) :
    T.S.length ≤ ccs.degree := by
  unfold degree
  generalize ccs.terms = Ts at hT ⊢
  induction Ts with
  | nil => simp at hT
  | cons T' Ts ih =>
    simp only [List.map_cons, List.foldr_cons]
    rcases List.mem_cons.mp hT with rfl | hT
    · exact le_max_left _ _
    · exact le_max_of_le_right (ih hT)

omit [CommRing R] in
theorem degree_le_iff (ccs : CCS R n s σ) (d : ℕ) :
    ccs.degree ≤ d ↔ ∀ T ∈ ccs.terms, T.S.length ≤ d := by
  refine ⟨fun h T hT => (length_le_degree ccs hT).trans h, fun h => ?_⟩
  unfold degree
  generalize ccs.terms = Ts at h ⊢
  induction Ts with
  | nil => simp
  | cons T Ts ih =>
    simp only [List.map_cons, List.foldr_cons]
    exact max_le (h T List.mem_cons_self) (ih fun T' hT' => h T' (List.mem_cons_of_mem _ hT'))

/-- The degree bound `deg f_i ≤ max_j |S_j|`. -/
theorem totalDegree_toMvPoly_le (ccs : CCS R n s σ) (i : Fin n) :
    (ccs.toMvPoly i).totalDegree ≤ ccs.degree := by
  refine totalDegree_list_sum_le fun p hp => ?_
  obtain ⟨T, hT, rfl⟩ := List.mem_map.mp hp
  exact (isHomogeneous_term ccs T i).totalDegree_le.trans (length_le_degree ccs hT)

/-- With every `|S_j| ≤ d`, `f_i^h = ∑_j c_j u^{d − |S_j|} ∏_{l ∈ S_j} (M_l z)_i` as a polynomial
in `(u, z)`, where `u` is the variable `none`. -/
theorem homogenize_toMvPoly (ccs : CCS R n s σ) {d : ℕ} (hd : ccs.degree ≤ d) (i : Fin n) :
    homogenize d (ccs.toMvPoly i) = (ccs.terms.map fun T => C T.coeff * X none ^ (d - T.S.length) *
      (T.S.map fun l => rename some (rowPoly (ccs.M l) i)).prod).sum := by
  rw [toMvPoly, homogenize_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun T hT => ?_
  rw [Function.comp_apply, homogenize_of_isHomogeneous (isHomogeneous_term ccs T i)
    ((length_le_degree ccs hT).trans hd), map_mul, rename_C, map_list_prod, List.map_map]
  simp only [Function.comp_def]
  ring

/-- With every `|S_j| ≤ d`, the executable `evalH` computes `f_i^h(u, z)`, Mathlib's evaluation of
`homogenize d (toMvPoly i)` at `(u, z)`. -/
theorem eval_homogenize_toMvPoly (ccs : CCS R n s σ) {d : ℕ} (hd : ccs.degree ≤ d) (u : R)
    (z : σ → R) (i : Fin n) :
    MvPolynomial.eval (Option.elim' u z) (homogenize d (ccs.toMvPoly i)) = ccs.evalH d u z i := by
  rw [homogenize_toMvPoly ccs hd, evalH, map_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp [map_list_prod, List.map_map, Function.comp_def, eval_rename, eval_rowPoly]

theorem aeval_rowPoly (M : List (Cell R n σ)) (z₀ z₁ : σ → R) (i : Fin n) :
    aeval (fun v => Polynomial.C (z₀ v) + Polynomial.X * Polynomial.C (z₁ v)) (rowPoly M i) =
      Polynomial.C (mulVecAt M z₀ i) + Polynomial.X * Polynomial.C (mulVecAt M z₁ i) := by
  induction M with
  | nil => simp [rowPoly, mulVecAt]
  | cons e M ih =>
    simp only [rowPoly, mulVecAt, List.map_cons, List.sum_cons] at ih ⊢
    rw [map_add, ih]
    split_ifs
    · simp only [map_mul, aeval_C, aeval_X, Polynomial.algebraMap_eq, map_add]
      ring
    · simp

/-- With every `|S_j| ≤ d`, `lineH` is the coefficient list of `f_i^h` composed with the line
`c ↦ (u₀, z₀) + c (u₁, z₁)`. -/
theorem toPoly_lineH (ccs : CCS R n s σ) {d : ℕ} (hd : ccs.degree ≤ d) (u₀ u₁ : R)
    (z₀ z₁ : σ → R) (i : Fin n) :
    (ccs.lineH d u₀ u₁ z₀ z₁ i).toPoly =
      aeval (fun o => Polynomial.C (Option.elim' u₀ z₀ o) +
        Polynomial.X * Polynomial.C (Option.elim' u₁ z₁ o)) (homogenize d (ccs.toMvPoly i)) := by
  rw [homogenize_toMvPoly ccs hd, lineH, UPoly.toPoly_sum, map_list_sum, List.map_map,
    List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp only [Function.comp_apply, UPoly.toPoly_smul, UPoly.toPoly_mul, UPoly.toPoly_pow,
    UPoly.toPoly_prod, List.map_map, map_mul, map_pow, map_list_prod, aeval_C, aeval_X,
    Polynomial.algebraMap_eq, UPoly.toPoly_cons, UPoly.toPoly_nil, mul_zero, add_zero,
    Option.elim'_none]
  rw [← mul_assoc]
  congr 2
  refine List.map_congr_left fun l _ => ?_
  simp only [Function.comp_apply, aeval_rename, UPoly.toPoly_cons, UPoly.toPoly_nil, mul_zero,
    add_zero, Function.comp_def, Option.elim'_some]
  exact (aeval_rowPoly (ccs.M l) z₀ z₁ i).symm

/-- R1CS `(A z)_i (B z)_i − (C z)_i` as a CCS: matrices `A, B, C`, terms `(1, {0, 1})` and
`(−1, {2})`. -/
def r1cs (A B C : List (Cell R n σ)) : CCS R n 3 σ where
  M := ![A, B, C]
  terms := [⟨1, [0, 1], List.cons_ne_nil _ _⟩, ⟨-1, [2], List.cons_ne_nil _ _⟩]

theorem eval_r1cs (A B C : List (Cell R n σ)) (z : σ → R) (i : Fin n) :
    (r1cs A B C).eval z i = mulVecAt A z i * mulVecAt B z i - mulVecAt C z i := by
  simp [r1cs, eval]
  ring

theorem toMvPoly_r1cs (A B C : List (Cell R n σ)) (i : Fin n) :
    (r1cs A B C).toMvPoly i = rowPoly A i * rowPoly B i - rowPoly C i := by
  simp [r1cs, toMvPoly]
  ring

theorem degree_r1cs (A B C : List (Cell R n σ)) : (r1cs A B C).degree = 2 := rfl

end CCS

end ProtogaLattice.Exec
