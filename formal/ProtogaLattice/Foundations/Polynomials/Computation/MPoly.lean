import ProtogaLattice.Foundations.Polynomials.Slice

/-!
# Multivariate polynomials in few variables

PGL-Boot's prover computes with polynomials in `Y_0, …, Y_k` of small degree: `H(Y)`, the defect
`H − ∑_j L_j e_j` and its quotients `K_rs` (Figure 3, lines 640–715 of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`). Two computable forms serve
it, each with a map `toMv` to `MvPolynomial (Fin n) R`.

* `MPoly R n` is a list of terms `(e, c)`, read as `∑ c Y^e` with an exponent vector
  `e : Fin n → ℕ`. Nothing is merged: `p + q` appends the lists and `p * q` multiplies every pair
  of terms, so an exponent may repeat. Each operation is one list map, and each proof that `toMv`
  preserves it is one induction on a list (`toMv_add`, `toMv_mul`, `toMv_smul`, `toMv_C`,
  `toMv_X`, `eval_toMv`, `coeff_toMv`). The prover's polynomials have few terms, so merging
  would buy nothing. `degree` is the largest `|e|` over the terms, an upper bound for the total degree
  (`totalDegree_toMv_le`), and `degree_le_iff` reads it term by term. `slice0` substitutes
  `Y_0 = 1` (`toMv_slice0`, against `Algebra.sliceOne`).
* `DPoly R n D` is a polynomial of total degree at most `D` by its coefficients on `monos n D`,
  the exponents of total degree at most `D`, each once, in a fixed order (`mem_monos`,
  `nodup_monos`), `binom(n + D, n)` of them (`length_monos`). It is the wire format of PGL-Boot's
  quotients: its size is fixed, a polynomial of degree at most `D` loses nothing in it
  (`toMv_ofMPoly`), and the verifier's degree check holds for every message
  (`DPoly.totalDegree_toMv_le`). `monos (n + 1) D` lists the power of
  `Y_0` first, ascending, and within it `monos n` of the rest; at `n = 1` it is
  `1, Y_0, …, Y_0^D`.

`UPoly` is not reused. It is univariate, and nesting it would need a ring structure on `UPoly R`,
which it lacks: its `toPoly` is not injective.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Algebra

/-- An exponent vector: `e i` is the power of `Y_i`. -/
abbrev Mono (n : ℕ) := Fin n → ℕ

/-- An exponent vector as a Mathlib monomial. -/
noncomputable def Mono.toFs {n : ℕ} (e : Mono n) : Fin n →₀ ℕ :=
  Finsupp.equivFunOnFinite.symm e

@[simp] theorem Mono.coe_toFs {n : ℕ} (e : Mono n) : ⇑e.toFs = e :=
  rfl

theorem Mono.toFs_add {n : ℕ} (e e' : Mono n) : (e + e').toFs = e.toFs + e'.toFs :=
  Finsupp.ext fun _ => rfl

theorem Mono.toFs_zero {n : ℕ} : (0 : Mono n).toFs = 0 :=
  Finsupp.ext fun _ => rfl

theorem Mono.toFs_single {n : ℕ} (i : Fin n) :
    Mono.toFs (Pi.single i 1 : Mono n) = Finsupp.single i 1 :=
  Finsupp.equivFunOnFinite_symm_single i 1

theorem Mono.sum_toFs {n : ℕ} (e : Mono n) : (e.toFs.sum fun _ k => k) = ∑ i, e i :=
  Finsupp.sum_fintype _ _ fun _ => rfl

/-- A polynomial in `Y_0, …, Y_{n−1}` as a list of terms `(e, c)`, read as `∑ c Y^e`. Terms are
not merged, so an exponent may repeat. -/
structure MPoly (R : Type*) (n : ℕ) where
  terms : List (Mono n × R)

namespace MPoly

section Basic

variable {R : Type*} {n : ℕ}

instance : Zero (MPoly R n) := ⟨⟨[]⟩⟩

instance : Add (MPoly R n) := ⟨fun p q => ⟨p.terms ++ q.terms⟩⟩

/-- The constant `a`. -/
def C (a : R) : MPoly R n := ⟨[(0, a)]⟩

/-- `∑_j p_j`. -/
def sum (ps : List (MPoly R n)) : MPoly R n := ps.foldr (· + ·) 0

/-- The largest `|e| = ∑_i e_i` over the terms, `0` without terms. -/
def degree (p : MPoly R n) : ℕ :=
  (p.terms.map fun t => ∑ i, t.1 i).foldr max 0

/-- `Y_0 ↦ 1`: every exponent loses its first entry. -/
def slice0 (p : MPoly R (n + 1)) : MPoly R n :=
  ⟨p.terms.map fun t => (Fin.tail t.1, t.2)⟩

theorem foldr_max_le_iff {L : List ℕ} {D : ℕ} : L.foldr max 0 ≤ D ↔ ∀ x ∈ L, x ≤ D := by
  induction L with
  | nil => simp
  | cons x L ih => simp [ih]

/-- `degree p ≤ D` says every term has `|e| ≤ D`. -/
theorem degree_le_iff {p : MPoly R n} {D : ℕ} :
    p.degree ≤ D ↔ ∀ t ∈ p.terms, ∑ i, t.1 i ≤ D := by
  rw [degree, foldr_max_le_iff, List.forall_mem_map]

theorem degree_add_le {p q : MPoly R n} {D : ℕ} (hp : p.degree ≤ D) (hq : q.degree ≤ D) :
    (p + q).degree ≤ D := by
  rw [degree_le_iff] at hp hq ⊢
  intro t ht
  rcases List.mem_append.mp ht with h | h
  · exact hp t h
  · exact hq t h

theorem degree_C (a : R) : (C a : MPoly R n).degree = 0 := by
  simp [degree, C]

theorem degree_sum_le {ps : List (MPoly R n)} {D : ℕ} (h : ∀ p ∈ ps, p.degree ≤ D) :
    (sum ps).degree ≤ D := by
  induction ps with
  | nil => exact Nat.zero_le D
  | cons p ps ih =>
    exact degree_add_le (h p List.mem_cons_self)
      (ih fun q hq => h q (List.mem_cons_of_mem _ hq))

theorem degree_slice0_le (p : MPoly R (n + 1)) : (slice0 p).degree ≤ p.degree := by
  have h : ∀ t ∈ p.terms, ∑ i, t.1 i ≤ p.degree := degree_le_iff.mp le_rfl
  rw [degree_le_iff]
  intro t ht
  obtain ⟨t', ht', rfl⟩ := List.mem_map.mp ht
  refine le_trans ?_ (h t' ht')
  rw [Fin.sum_univ_succ]
  exact Nat.le_add_left _ _

end Basic

variable {R : Type*} [CommRing R] {n : ℕ}

instance : Neg (MPoly R n) := ⟨fun p => ⟨p.terms.map fun t => (t.1, -t.2)⟩⟩

instance : Sub (MPoly R n) := ⟨fun p q => p + -q⟩

instance : SMul R (MPoly R n) := ⟨fun a p => ⟨p.terms.map fun t => (t.1, a * t.2)⟩⟩

instance : Mul (MPoly R n) :=
  ⟨fun p q => ⟨p.terms.flatMap fun t => q.terms.map fun t' => (t.1 + t'.1, t.2 * t'.2)⟩⟩

/-- The variable `Y_i`. -/
def X (i : Fin n) : MPoly R n := ⟨[(Pi.single i 1, 1)]⟩

instance : One (MPoly R n) := ⟨C 1⟩

/-- `∏_j p_j`. -/
def prod (ps : List (MPoly R n)) : MPoly R n := ps.foldr (· * ·) 1

/-- `p(x) = ∑ c ∏_i x_i^{e_i}`. -/
def eval (x : Fin n → R) (p : MPoly R n) : R :=
  (p.terms.map fun t => t.2 * ∏ i, x i ^ t.1 i).sum

/-- The coefficient of `Y^e`: the sum of the terms with exponent `e`. -/
def coeff (e : Mono n) (p : MPoly R n) : R :=
  (p.terms.map fun t => if t.1 = e then t.2 else 0).sum

/-- The Mathlib polynomial `∑ c Y^e`. -/
noncomputable def toMv (p : MPoly R n) : MvPolynomial (Fin n) R :=
  (p.terms.map fun t => monomial t.1.toFs t.2).sum

theorem toMv_cons (t : Mono n × R) (l : List (Mono n × R)) :
    toMv ⟨t :: l⟩ = monomial t.1.toFs t.2 + toMv ⟨l⟩ := by
  simp [toMv]

@[simp] theorem toMv_zero : toMv (0 : MPoly R n) = 0 :=
  rfl

@[simp] theorem toMv_add (p q : MPoly R n) : toMv (p + q) = toMv p + toMv q := by
  show toMv ⟨p.terms ++ q.terms⟩ = _
  simp [toMv]

@[simp] theorem toMv_neg (p : MPoly R n) : toMv (-p) = -toMv p := by
  obtain ⟨l⟩ := p
  show toMv ⟨l.map _⟩ = _
  induction l with
  | nil => simp [toMv]
  | cons t l ih =>
    rw [List.map_cons, toMv_cons, toMv_cons, ih, neg_add, map_neg]

@[simp] theorem toMv_sub (p q : MPoly R n) : toMv (p - q) = toMv p - toMv q := by
  show toMv (p + -q) = _
  rw [toMv_add, toMv_neg, sub_eq_add_neg]

@[simp] theorem toMv_smul (a : R) (p : MPoly R n) : toMv (a • p) = MvPolynomial.C a * toMv p := by
  obtain ⟨l⟩ := p
  show toMv ⟨l.map _⟩ = _
  induction l with
  | nil => simp [toMv]
  | cons t l ih =>
    rw [List.map_cons, toMv_cons, toMv_cons, ih, mul_add, C_mul_monomial]

@[simp] theorem toMv_C (a : R) : toMv (C a : MPoly R n) = MvPolynomial.C a := by
  show toMv ⟨[(0, a)]⟩ = _
  rw [toMv_cons, Mono.toFs_zero, ← C_apply]
  exact add_zero _

@[simp] theorem toMv_one : toMv (1 : MPoly R n) = 1 := by
  show toMv (C 1) = 1
  rw [toMv_C, map_one]

@[simp] theorem toMv_X (i : Fin n) : toMv (X i : MPoly R n) = MvPolynomial.X i := by
  show toMv ⟨[(Pi.single i 1, 1)]⟩ = _
  rw [toMv_cons, Mono.toFs_single]
  exact add_zero _

theorem toMv_map_mul (t : Mono n × R) (q : MPoly R n) :
    toMv ⟨q.terms.map fun t' => (t.1 + t'.1, t.2 * t'.2)⟩ = monomial t.1.toFs t.2 * toMv q := by
  obtain ⟨l⟩ := q
  induction l with
  | nil => simp [toMv]
  | cons t' l ih =>
    rw [List.map_cons, toMv_cons, toMv_cons, ih, mul_add, monomial_mul_monomial, Mono.toFs_add]

@[simp] theorem toMv_mul (p q : MPoly R n) : toMv (p * q) = toMv p * toMv q := by
  obtain ⟨l⟩ := p
  show toMv ⟨l.flatMap _⟩ = _
  induction l with
  | nil => simp [toMv]
  | cons t l ih =>
    have h : (⟨(t :: l).flatMap fun t => q.terms.map fun t' => (t.1 + t'.1, t.2 * t'.2)⟩ :
        MPoly R n) = ⟨q.terms.map fun t' => (t.1 + t'.1, t.2 * t'.2)⟩ +
          ⟨l.flatMap fun t => q.terms.map fun t' => (t.1 + t'.1, t.2 * t'.2)⟩ := by
      rw [List.flatMap_cons]
      rfl
    rw [h, toMv_add, toMv_map_mul, ih, toMv_cons, add_mul]

theorem toMv_sum (ps : List (MPoly R n)) : toMv (sum ps) = (ps.map toMv).sum := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    show toMv (p + sum ps) = _
    rw [toMv_add, ih, List.map_cons, List.sum_cons]

theorem toMv_prod (ps : List (MPoly R n)) : toMv (prod ps) = (ps.map toMv).prod := by
  induction ps with
  | nil => exact toMv_one
  | cons p ps ih =>
    show toMv (p * prod ps) = _
    rw [toMv_mul, ih, List.map_cons, List.prod_cons]

/-- The executable `eval` computes Mathlib's evaluation of `toMv`. -/
theorem eval_toMv (x : Fin n → R) (p : MPoly R n) : MvPolynomial.eval x (toMv p) = p.eval x := by
  obtain ⟨l⟩ := p
  induction l with
  | nil => simp [toMv, eval]
  | cons t l ih =>
    rw [toMv_cons, map_add, ih, eval_monomial, Finsupp.prod_fintype _ _ fun _ => pow_zero _]
    simp [eval]

/-- The executable `coeff` reads Mathlib's coefficients of `toMv`. -/
theorem coeff_toMv (s : Fin n →₀ ℕ) (p : MPoly R n) : (toMv p).coeff s = p.coeff s := by
  obtain ⟨l⟩ := p
  induction l with
  | nil => simp [toMv, coeff]
  | cons t l ih =>
    rw [toMv_cons, AddMonoidAlgebra.coeff_add, Finsupp.add_apply, ih, coeff_monomial]
    have h : t.1.toFs = s ↔ t.1 = ⇑s :=
      ⟨fun h => by rw [← h, Mono.coe_toFs], fun h => Finsupp.ext fun i => by rw [h]; rfl⟩
    simp only [coeff, List.map_cons, List.sum_cons]
    congr 1
    exact if_congr h rfl rfl

/-- `degree` bounds the total degree. -/
theorem totalDegree_toMv_le (p : MPoly R n) : (toMv p).totalDegree ≤ p.degree := by
  obtain ⟨l⟩ := p
  induction l with
  | nil => simp [toMv]
  | cons t l ih =>
    rw [toMv_cons]
    refine (totalDegree_add _ _).trans (max_le ?_ (ih.trans ?_))
    · refine (totalDegree_monomial_le _ _).trans ?_
      have h := Mono.sum_toFs t.1
      simp only [degree, List.map_cons, List.foldr_cons]
      exact (le_of_eq h).trans (le_max_left _ _)
    · simp only [degree, List.map_cons, List.foldr_cons]
      exact le_max_right _ _

theorem degree_neg_le {p : MPoly R n} {D : ℕ} (hp : p.degree ≤ D) : (-p).degree ≤ D := by
  rw [degree_le_iff] at hp ⊢
  intro t ht
  obtain ⟨t', ht', rfl⟩ := List.mem_map.mp ht
  exact hp t' ht'

theorem degree_sub_le {p q : MPoly R n} {D : ℕ} (hp : p.degree ≤ D) (hq : q.degree ≤ D) :
    (p - q).degree ≤ D :=
  degree_add_le hp (degree_neg_le hq)

theorem degree_smul_le (a : R) {p : MPoly R n} {D : ℕ} (hp : p.degree ≤ D) :
    (a • p).degree ≤ D := by
  rw [degree_le_iff] at hp ⊢
  intro t ht
  obtain ⟨t', ht', rfl⟩ := List.mem_map.mp ht
  exact hp t' ht'

theorem degree_mul_le {p q : MPoly R n} {D D' : ℕ} (hp : p.degree ≤ D) (hq : q.degree ≤ D') :
    (p * q).degree ≤ D + D' := by
  rw [degree_le_iff] at hp hq ⊢
  intro t ht
  obtain ⟨t₁, ht₁, ht⟩ := List.mem_flatMap.mp ht
  obtain ⟨t₂, ht₂, rfl⟩ := List.mem_map.mp ht
  simp only [Pi.add_apply, Finset.sum_add_distrib]
  exact Nat.add_le_add (hp t₁ ht₁) (hq t₂ ht₂)

theorem degree_X_le (i : Fin n) : (X i : MPoly R n).degree ≤ 1 := by
  rw [degree_le_iff]
  intro t ht
  rw [List.mem_singleton.mp ht]
  simp [Finset.sum_pi_single']

theorem degree_prod_le {ps : List (MPoly R n)} (h : ∀ p ∈ ps, p.degree ≤ 1) :
    (prod ps).degree ≤ ps.length := by
  induction ps with
  | nil => exact (degree_C (1 : R)).le
  | cons p ps ih =>
    have h' := degree_mul_le (h p List.mem_cons_self) (ih fun q hq => h q (List.mem_cons_of_mem _ hq))
    rw [List.length_cons, Nat.add_comm]
    exact h'

theorem toMv_slice0 (p : MPoly R (n + 1)) : toMv (slice0 p) = sliceOne R n (toMv p) := by
  obtain ⟨l⟩ := p
  induction l with
  | nil => simp [slice0, toMv]
  | cons t l ih =>
    have hs : slice0 ⟨t :: l⟩ = ⟨(Fin.tail t.1, t.2) :: (slice0 ⟨l⟩).terms⟩ := rfl
    rw [hs, toMv_cons, toMv_cons, map_add, ← ih]
    congr 1
    rw [sliceOne, aeval_monomial, Finsupp.prod_fintype _ _ fun _ => pow_zero _, Fin.prod_univ_succ,
      monomial_eq, Finsupp.prod_fintype _ _ fun _ => pow_zero _, algebraMap_eq]
    simp [Fin.tail]

end MPoly

/-! ## Dense polynomials of bounded degree -/

/-- The exponents of `n` variables with total degree at most `D`: the power of `Y_0` ascending,
and within it the exponents of the other variables. -/
def monos : (n D : ℕ) → List (Mono n)
  | 0, _ => [fun i => i.elim0]
  | n + 1, D => (List.range (D + 1)).flatMap fun a =>
      (monos n (D - a)).map fun e => (Fin.cons a e : Mono (n + 1))

theorem mem_monos : ∀ {n D : ℕ} {e : Mono n}, e ∈ monos n D ↔ ∑ i, e i ≤ D
  | 0, D, e => by
    simp only [monos, List.mem_singleton, univ_eq_empty, sum_empty, Nat.zero_le, iff_true]
    exact funext fun i => i.elim0
  | n + 1, D, e => by
    simp only [monos, List.mem_flatMap, List.mem_range, List.mem_map, mem_monos,
      Fin.sum_univ_succ]
    constructor
    · rintro ⟨a, ha, e', he', rfl⟩
      simp only [Fin.cons_zero, Fin.cons_succ]
      omega
    · intro h
      refine ⟨e 0, by omega, Fin.tail e, ?_, Fin.cons_self_tail e⟩
      simp only [Fin.tail]
      omega

theorem nodup_monos : ∀ (n D : ℕ), (monos n D).Nodup
  | 0, _ => List.nodup_singleton _
  | n + 1, D => by
    rw [monos, List.nodup_flatMap]
    refine ⟨fun a _ => (nodup_monos n _).map fun e e' h => Fin.cons_right_injective (α := fun _ => ℕ) a h, ?_⟩
    refine (List.pairwise_lt_range (n := D + 1)).imp fun {a a'} hlt => ?_
    refine List.disjoint_left.mpr fun {x} hx hx' => ?_
    obtain ⟨e, -, rfl⟩ := List.mem_map.mp hx
    obtain ⟨e', -, he'⟩ := List.mem_map.mp hx'
    have h0 := congrFun he' 0
    simp only [Fin.cons_zero] at h0
    omega

/-- `monos n D` has `binom(n + D, n)` entries, the dimension of the polynomials of degree at most
`D` in `n` variables. -/
theorem length_monos : ∀ n D : ℕ, (monos n D).length = (n + D).choose n
  | 0, D => by simp [monos]
  | n + 1, D => by
    rw [monos, List.length_flatMap]
    simp only [List.length_map, length_monos n]
    rw [← List.sum_toFinset _ List.nodup_range, List.toFinset_range, ← Finset.sum_range_reflect,
      show n + 1 + D = D + n + 1 by omega, ← Nat.sum_range_add_choose D n]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [Finset.mem_range] at hi
    rw [show D - (D + 1 - 1 - i) = i by omega, Nat.add_comm]

/-- A polynomial of degree at most `D` in `n` variables by its coefficients on `monos n D`:
coefficient `i` belongs to the exponent `(monos n D)[i]`. Missing coefficients are `0` and extra
ones are ignored. -/
structure DPoly (R : Type*) (n D : ℕ) where
  coeffs : List R

namespace DPoly

variable {R : Type*} [CommRing R] {n D : ℕ}

/-- The terms `(monos n D)[i], coeffs[i]`. -/
def toMPoly (p : DPoly R n D) : MPoly R n :=
  ⟨(monos n D).zip p.coeffs⟩

/-- `p(x)`. -/
def eval (x : Fin n → R) (p : DPoly R n D) : R :=
  p.toMPoly.eval x

/-- The Mathlib polynomial. -/
noncomputable def toMv (p : DPoly R n D) : MvPolynomial (Fin n) R :=
  p.toMPoly.toMv

/-- The dense coefficients of `p`, read on `monos n D`. -/
def ofMPoly (D : ℕ) (p : MPoly R n) : DPoly R n D :=
  ⟨(monos n D).map fun e => p.coeff e⟩

theorem length_coeffs_ofMPoly (p : MPoly R n) : (ofMPoly D p).coeffs.length = (monos n D).length :=
  List.length_map _

theorem eval_toMv (x : Fin n → R) (p : DPoly R n D) : MvPolynomial.eval x p.toMv = p.eval x :=
  MPoly.eval_toMv x p.toMPoly

omit [CommRing R] in
theorem degree_toMPoly_le (p : DPoly R n D) : p.toMPoly.degree ≤ D := by
  rw [MPoly.degree_le_iff]
  intro t ht
  exact mem_monos.mp (List.of_mem_zip ht).1

/-- Every dense polynomial passes the degree check: `deg ≤ D`. -/
theorem totalDegree_toMv_le (p : DPoly R n D) : p.toMv.totalDegree ≤ D :=
  (MPoly.totalDegree_toMv_le _).trans p.degree_toMPoly_le

theorem zip_map_self {α β : Type*} (g : α → β) :
    ∀ l : List α, l.zip (l.map g) = l.map fun a => (a, g a)
  | [] => rfl
  | a :: l => by rw [List.map_cons, List.zip_cons_cons, zip_map_self g l, List.map_cons]

/-- A polynomial of degree at most `D` is its dense coefficients: `ofMPoly` loses nothing. -/
theorem toMv_ofMPoly {p : MPoly R n} (hp : p.degree ≤ D) : (ofMPoly D p).toMv = p.toMv := by
  classical
  set P := p.toMv
  have hP : P.totalDegree ≤ D := (MPoly.totalDegree_toMv_le p).trans hp
  set emb : Mono n ↪ (Fin n →₀ ℕ) := Finsupp.equivFunOnFinite.symm.toEmbedding
  have hsum : (ofMPoly D p).toMv = ∑ s ∈ (monos n D).toFinset.map emb, monomial s (P.coeff s) := by
    rw [Finset.sum_map, List.sum_toFinset _ (nodup_monos n D)]
    simp only [DPoly.toMv, toMPoly, ofMPoly, zip_map_self, MPoly.toMv, List.map_map]
    congr 1
    refine List.map_congr_left fun e _ => ?_
    simp only [Function.comp_apply]
    rw [MPoly.coeff_toMv]
    rfl
  rw [hsum]
  conv_rhs => rw [as_sum P]
  refine (Finset.sum_subset (fun s hs => ?_) fun s _ hs => ?_).symm
  · have h1 := (le_totalDegree hs).trans hP
    rw [Finsupp.sum_fintype _ _ fun _ => rfl] at h1
    refine Finset.mem_map.mpr ⟨⇑s, List.mem_toFinset.mpr (mem_monos.mpr h1), ?_⟩
    exact Finsupp.equivFunOnFinite.symm_apply_apply s
  · rw [MvPolynomial.notMem_support_iff.mp hs, monomial_zero]

end DPoly

end ProtogaLattice.Exec
