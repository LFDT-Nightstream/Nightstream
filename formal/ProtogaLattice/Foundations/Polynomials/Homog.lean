import PGLToMathlib.Algebra.MvPolynomial.Grid
import Mathlib.RingTheory.MvPolynomial.Homogeneous
import Mathlib.Algebra.Polynomial.Degree.Lemmas

/-!
# Homogenization and affine substitution

DR-001 (`paper/decisions/DR-001-homogenized-fold.md`), items 1, 4 and 6.

`homogenize d f` is `f^h(u, ω) = ∑_{l ≤ d} u^{d − l} f_l(ω)`, where `f_l` is Mathlib's
`homogeneousComponent l f`. It is a polynomial over `Option σ`, in which `none` is the slack `u`
and `some v` is the variable `v` of `f`. The point `(u, ω)` is `Option.elim' u ω`. For
`deg f ≤ d`:

* `f^h` is homogeneous of degree `d` (`isHomogeneous_homogenize`);
* `f^h(1, ω) = f(ω)` (`eval_homogenize_one`);
* if `f(0) = 0`, then `f^h(u, 0) = 0` for every `u` (`eval_homogenize_zero`).

`affSubst a b p` substitutes `c ↦ a + ∑_j c_j b_j` into `p`, which gives a polynomial in
`c_1, …, c_k`. Its total degree is at most that of `p` (`totalDegree_affSubst_le`), its value at
`c` is `p(a + ∑_j c_j b_j)` (`eval_affSubst`), and its constant coefficient is `p(a)`
(`coeff_zero_affSubst`). If `p` is homogeneous of degree `d`, the coefficient of `c_j^d` is
`p(b_j)` (`coeff_single_affSubst`). The proof restricts to the `j`-th axis
(`coeff_aeval_single_X`) and reads off the leading coefficient along a line (`coeff_aeval_line`).
With `p = f^h`, `a = (u_0, ω_0)` and `b_j = (1, ω_j)`, the constant term is `f^h(u_0, ω_0)` and
the `c_j^d` coefficient is `f(ω_j)`. DR-001's round 3 and its soundness step rest on these two
facts.
-/

namespace ProtogaLattice.Math

open MvPolynomial Finset

variable {R : Type*} [CommRing R]

section Line

/-- The coefficient of `X^{∑_i n_i}` in `∏_i q_i^{n_i}` is `∏_i (q_i)_1^{n_i}` when every `q_i` has
degree at most 1. -/
theorem coeff_prod_pow_of_natDegree_le_one {ι : Type*} (s : Finset ι) (q : ι → Polynomial R)
    (n : ι → ℕ) (hq : ∀ i ∈ s, (q i).natDegree ≤ 1) :
    (∏ i ∈ s, q i ^ n i).coeff (∑ i ∈ s, n i) = ∏ i ∈ s, (q i).coeff 1 ^ n i := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    have hqa := hq a (mem_insert_self a s)
    have hqs : ∀ i ∈ s, (q i).natDegree ≤ 1 := fun i hi => hq i (mem_insert_of_mem hi)
    have h1 : (q a ^ n a).natDegree ≤ n a := by
      simpa using Polynomial.natDegree_pow_le_of_le (n a) hqa
    have h2 : (∏ i ∈ s, q i ^ n i).natDegree ≤ ∑ i ∈ s, n i :=
      (Polynomial.natDegree_prod_le _ _).trans (sum_le_sum fun i hi => by
        simpa using Polynomial.natDegree_pow_le_of_le (n i) (hqs i hi))
    rw [prod_insert ha, sum_insert ha, prod_insert ha,
      Polynomial.coeff_mul_add_eq_of_natDegree_le h1 h2, ih hqs]
    congr 1
    simpa using Polynomial.coeff_pow_of_natDegree_le (m := n a) hqa

/-- Along the line `X ↦ a + X b`, a polynomial that is homogeneous of degree `d` has `X^d`
coefficient `p(b)`. -/
theorem coeff_aeval_line {τ : Type*} {p : MvPolynomial τ R} {d : ℕ} (hp : p.IsHomogeneous d)
    (a b : τ → R) :
    (aeval (fun o => Polynomial.C (a o) + Polynomial.X * Polynomial.C (b o)) p).coeff d =
      eval b p := by
  have hq : ∀ o, (Polynomial.C (a o) + Polynomial.X * Polynomial.C (b o)).natDegree ≤ 1 :=
    fun o => (Polynomial.natDegree_add_le _ _).trans (max_le (by simp)
      ((Polynomial.natDegree_mul_C_le _ _).trans Polynomial.natDegree_X_le))
  have hq1 : ∀ o, (Polynomial.C (a o) + Polynomial.X * Polynomial.C (b o)).coeff 1 = b o :=
    fun o => by simp [Polynomial.coeff_C]
  rw [aeval_def, eval₂_eq, eval_eq, Polynomial.finsetSum_coeff]
  refine sum_congr rfl fun s hs => ?_
  rw [Polynomial.algebraMap_eq, Polynomial.coeff_C_mul, hp.degree_eq_sum_deg_support hs,
    coeff_prod_pow_of_natDegree_le_one _ _ _ fun o _ => hq o]
  simp only [hq1]

/-- Restricting to the `j`-th axis, `c ↦ (0, …, X, …, 0)`, reads off the coefficients of the pure
powers `c_j^n`. -/
theorem coeff_aeval_single_X {k : ℕ} (j : Fin k) (Q : MvPolynomial (Fin k) R) (n : ℕ) :
    (aeval (Pi.single j Polynomial.X) Q).coeff n = Q.coeff (Finsupp.single j n) := by
  induction Q using MvPolynomial.induction_on' with
  | monomial s r =>
    rw [aeval_monomial, Polynomial.algebraMap_eq, Polynomial.coeff_C_mul, coeff_monomial]
    by_cases hs : ∀ i, i ≠ j → s i = 0
    · have hsj : s = Finsupp.single j (s j) := Finsupp.ext fun i => by
        by_cases hij : i = j
        · subst hij
          simp
        · rw [hs i hij, Finsupp.single_eq_of_ne hij]
      have hprod : (s.prod fun i e =>
          (Pi.single j (Polynomial.X : Polynomial R) : Fin k → Polynomial R) i ^ e) =
            Polynomial.X ^ s j := by
        conv_lhs => rw [hsj]
        rw [Finsupp.prod_single_index (by simp)]
        simp
      rw [hprod, Polynomial.coeff_X_pow]
      by_cases hn : n = s j
      · rw [ite_eq_left hn, ite_eq_left (hn ▸ hsj), mul_one]
      · rw [ite_eq_right hn, ite_eq_right fun h => hn (by rw [h, Finsupp.single_eq_same]), mul_zero]
    · push Not at hs
      obtain ⟨i, hij, hsi⟩ := hs
      have hprod : (s.prod fun i e =>
          (Pi.single j (Polynomial.X : Polynomial R) : Fin k → Polynomial R) i ^ e) = 0 :=
        Finset.prod_eq_zero (Finsupp.mem_support_iff.mpr hsi) (by
          dsimp only
          rw [Pi.single_eq_of_ne hij, zero_pow hsi])
      rw [hprod, Polynomial.coeff_zero, mul_zero, ite_eq_right fun h => hsi (by
        rw [h, Finsupp.single_eq_of_ne hij])]
  | add p q hp hq => simp [hp, hq]

end Line

section Affine

variable {τ : Type*} {k : ℕ}

/-- The affine substitution `c ↦ a + ∑_j c_j b_j`, from polynomials over `τ` to polynomials in
`c_1, …, c_k`. -/
noncomputable def affSubst (a : τ → R) (b : Fin k → τ → R) :
    MvPolynomial τ R →ₐ[R] MvPolynomial (Fin k) R :=
  aeval fun o => C (a o) + ∑ j, X j * C (b j o)

theorem eval_affSubst (a : τ → R) (b : Fin k → τ → R) (p : MvPolynomial τ R) (c : Fin k → R) :
    eval c (affSubst a b p) = eval (a + ∑ j, c j • b j) p := by
  rw [affSubst, MvPolynomial.eval_aeval_eq_eval]
  congr 2
  funext o
  simp [Finset.sum_apply]

theorem totalDegree_affSubst_le (a : τ → R) (b : Fin k → τ → R) (p : MvPolynomial τ R) :
    (affSubst a b p).totalDegree ≤ p.totalDegree := by
  have h := MvPolynomial.totalDegree_aeval_le (D := 1) (g := fun o => C (a o) + ∑ j, X j * C (b j o))
    (fun o => (totalDegree_add _ _).trans (max_le (by simp) (totalDegree_finsetSum_le fun j _ =>
      (totalDegree_mul _ _).trans (by simpa using MvPolynomial.totalDegree_X_le (R := R) j)))) p
  rw [affSubst]
  simpa using h

/-- The constant coefficient of `p(a + ∑_j c_j b_j)` is `p(a)`. -/
theorem coeff_zero_affSubst (a : τ → R) (b : Fin k → τ → R) (p : MvPolynomial τ R) :
    (affSubst a b p).coeff 0 = eval a p := by
  have h := eval_affSubst a b p 0
  rw [eval_zero] at h
  simp only [Pi.zero_apply, zero_smul, sum_const_zero, add_zero] at h
  exact (constantCoeff_eq _).symm.trans h

/-- For `p` homogeneous of degree `d`, the coefficient of `c_j^d` in `p(a + ∑_j c_j b_j)` is
`p(b_j)`. -/
theorem coeff_single_affSubst {p : MvPolynomial τ R} {d : ℕ} (hp : p.IsHomogeneous d)
    (a : τ → R) (b : Fin k → τ → R) (j : Fin k) :
    (affSubst a b p).coeff (Finsupp.single j d) = eval (b j) p := by
  have hline : (fun o => aeval (Pi.single j Polynomial.X) (C (a o) + ∑ i, X i * C (b i o))) =
      fun o => Polynomial.C (a o) + Polynomial.X * Polynomial.C (b j o) := by
    funext o
    simp [Pi.single_apply]
  rw [← coeff_aeval_single_X, affSubst, comp_aeval_apply, hline]
  exact coeff_aeval_line hp a (b j)

end Affine

section Homogenize

variable {σ : Type*}

/-- DR-001 item 1: `f^h(u, ω) = ∑_{l ≤ d} u^{d − l} f_l(ω)`, with `f_l` the homogeneous component
of degree `l` of `f`. The variable `none` is `u`. -/
noncomputable def homogenize (d : ℕ) (f : MvPolynomial σ R) : MvPolynomial (Option σ) R :=
  ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l f)

theorem isHomogeneous_homogenize (d : ℕ) (f : MvPolynomial σ R) :
    (homogenize d f).IsHomogeneous d := by
  refine IsHomogeneous.sum _ _ _ fun l hl => ?_
  have h := (isHomogeneous_X_pow (R := R) (none : Option σ) (d - l)).mul
    ((homogeneousComponent_isHomogeneous l f).rename_isHomogeneous (f := some))
  rwa [Nat.sub_add_cancel (Nat.lt_succ_iff.mp (mem_range.mp hl))] at h

theorem totalDegree_homogenize_le (d : ℕ) (f : MvPolynomial σ R) :
    (homogenize d f).totalDegree ≤ d :=
  (isHomogeneous_homogenize d f).totalDegree_le

theorem eval_homogenize (d : ℕ) (f : MvPolynomial σ R) (u : R) (ω : σ → R) :
    eval (Option.elim' u ω) (homogenize d f) =
      ∑ l ∈ range (d + 1), u ^ (d - l) * eval ω (homogeneousComponent l f) := by
  simp [homogenize, eval_rename, Function.comp_def]

/-- For `deg f ≤ d`, the homogeneous components of degree at most `d` sum to `f`. -/
theorem sum_homogeneousComponent_of_le {d : ℕ} {f : MvPolynomial σ R} (hf : f.totalDegree ≤ d) :
    ∑ l ∈ range (d + 1), homogeneousComponent l f = f := by
  rw [← sum_subset (range_subset_range.mpr (Nat.succ_le_succ hf)) fun l hl hl' =>
    homogeneousComponent_eq_zero l f (by simp only [mem_range, not_lt] at hl'; omega)]
  exact sum_homogeneousComponent f

/-- `f^h(1, ω) = f(ω)` for `deg f ≤ d`. -/
theorem eval_homogenize_one {d : ℕ} {f : MvPolynomial σ R} (hf : f.totalDegree ≤ d) (ω : σ → R) :
    eval (Option.elim' 1 ω) (homogenize d f) = eval ω f := by
  rw [eval_homogenize]
  simp only [one_pow, one_mul, ← map_sum, sum_homogeneousComponent_of_le hf]

/-- With `f(0) = 0`, `f^h(u, 0) = 0` for every `u`, so `ω ↦ f^h(u, ω)` has no constant term
(DR-001 item 8). -/
theorem eval_homogenize_zero {f : MvPolynomial σ R} (hf : eval 0 f = 0) (d : ℕ) (u : R) :
    eval (Option.elim' u 0) (homogenize d f) = 0 := by
  rw [eval_homogenize]
  refine sum_eq_zero fun l _ => ?_
  have h0 : f.coeff 0 = 0 := by rwa [eval_zero, constantCoeff_eq] at hf
  rw [eval_zero, constantCoeff_eq, coeff_homogeneousComponent]
  split_ifs <;> simp [h0]

/-- For `d ≥ 1`, `f^h` vanishes at `u = 0`, `ω = 0`, whatever `f(0)` is: it is homogeneous of
degree `d`, so it has no constant term. -/
theorem eval_homogenize_zero_zero {d : ℕ} (hd : 1 ≤ d) (f : MvPolynomial σ R) :
    eval (Option.elim' 0 0) (homogenize d f) = 0 := by
  have h0 : (Option.elim' 0 0 : Option σ → R) = 0 := funext fun o => by cases o <;> rfl
  rw [h0, eval_zero, constantCoeff_eq]
  exact (isHomogeneous_homogenize d f).coeff_eq_zero (by simp; omega)

theorem homogenize_add (d : ℕ) (p q : MvPolynomial σ R) :
    homogenize d (p + q) = homogenize d p + homogenize d q := by
  simp only [homogenize, map_add, mul_add, Finset.sum_add_distrib]

theorem homogenize_sub (d : ℕ) (p q : MvPolynomial σ R) :
    homogenize d (p - q) = homogenize d p - homogenize d q := by
  simp only [homogenize, map_sub, mul_sub, Finset.sum_sub_distrib]

theorem homogenize_list_sum (d : ℕ) (L : List (MvPolynomial σ R)) :
    homogenize d L.sum = (L.map (homogenize d)).sum := by
  induction L with
  | nil => simp [homogenize]
  | cons p L ih => rw [List.sum_cons, homogenize_add, ih, List.map_cons, List.sum_cons]

theorem homogenize_sum {ι : Type*} (s : Finset ι) (f : ι → MvPolynomial σ R) (d : ℕ) :
    homogenize d (∑ i ∈ s, f i) = ∑ i ∈ s, homogenize d (f i) := by
  simp only [homogenize, map_sum, mul_sum]
  exact sum_comm

/-- A polynomial that is homogeneous of degree `l ≤ d` homogenizes to `u^{d − l} p`. -/
theorem homogenize_of_isHomogeneous {p : MvPolynomial σ R} {l d : ℕ} (hp : p.IsHomogeneous l)
    (hl : l ≤ d) : homogenize d p = X none ^ (d - l) * rename some p := by
  rw [homogenize, Finset.sum_eq_single l]
  · rw [homogeneousComponent_of_mem hp, ite_eq_left rfl]
  · intro j _ hj
    rw [homogeneousComponent_of_mem hp, ite_eq_right hj, map_zero, mul_zero]
  · exact fun h => absurd (Finset.mem_range.mpr (Nat.lt_succ_of_le hl)) h

/-- A product of `K` affine factors `a_s + L_s`, each `L_s` homogeneous of degree `1`, times a
constant `c` and a homogeneous `M` of degree `e`, homogenizes factor by factor: each `a_s` becomes
`a_s u`, and `u^{d − K − e}` makes up the degree. -/
theorem homogenize_C_mul_prod_affine_mul {K e d : ℕ} (c : R) (a : Fin K → R)
    (L : Fin K → MvPolynomial σ R) (hL : ∀ s, (L s).IsHomogeneous 1) {M : MvPolynomial σ R}
    (hM : M.IsHomogeneous e) (hd : K + e ≤ d) :
    homogenize d (C c * (∏ s, (C (a s) + L s)) * M) =
      C c * X none ^ (d - (K + e)) * (∏ s, (C (a s) * X none + rename some (L s))) *
        rename some M := by
  have hhom : ∀ t ∈ (univ : Finset (Fin K)).powerset,
      (C c * ((∏ i ∈ t, C (a i)) * ∏ i ∈ univ \ t, L i) * M).IsHomogeneous
        ((univ \ t).card + e) := fun t _ => by
    have h1 : (C c * ((∏ i ∈ t, C (a i)) * ∏ i ∈ univ \ t, L i)).IsHomogeneous
        (0 + (∑ _i ∈ t, 0 + ∑ _i ∈ univ \ t, 1)) :=
      (isHomogeneous_C σ c).mul ((IsHomogeneous.prod _ _ _ fun i _ => isHomogeneous_C σ (a i)).mul
        (IsHomogeneous.prod _ _ _ fun i _ => hL i))
    simp only [sum_const_zero, zero_add, sum_const, smul_eq_mul, mul_one] at h1
    exact h1.mul hM
  rw [Finset.prod_add, mul_sum, sum_mul, homogenize_sum, Finset.prod_add, mul_sum, sum_mul]
  refine sum_congr rfl fun t ht => ?_
  have hcard : (univ \ t).card + t.card = K := by
    rw [card_univ_sdiff, Fintype.card_fin]
    have := card_le_univ t
    rw [Fintype.card_fin] at this
    omega
  rw [homogenize_of_isHomogeneous (hhom t ht) (by omega)]
  simp only [map_mul, map_prod, rename_C, prod_mul_distrib, prod_const]
  rw [show d - ((univ \ t).card + e) = d - (K + e) + t.card by omega, pow_add]
  ring

/-- Homogenizing commutes with renaming the variables: `u` stays `u`. -/
theorem homogenize_rename {τ : Type*} (d : ℕ) (ι : σ → τ) (f : MvPolynomial σ R) :
    homogenize d (rename ι f) = rename (Option.map ι) (homogenize d f) := by
  simp only [homogenize, map_sum, map_mul, map_pow, rename_X, Option.map_none,
    ← rename_homogeneousComponent, rename_rename]
  rfl

/-- `X v` homogenizes to `u^{d − 1} X v` for `1 ≤ d`. -/
theorem homogenize_X {d : ℕ} (hd : 1 ≤ d) (v : σ) :
    homogenize d (X v : MvPolynomial σ R) = X none ^ (d - 1) * X (some v) := by
  rw [homogenize_of_isHomogeneous (isHomogeneous_X R v) hd, rename_X]

end Homogenize

end ProtogaLattice.Math
