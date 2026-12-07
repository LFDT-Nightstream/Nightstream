module

public import Mathlib.Algebra.MvPolynomial.Equiv
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Algebra.Polynomial.Div

/-!
# Polynomials that vanish on a grid of a sampling set

`R` is any commutative ring and `S` a finite *sampling set*: the difference of two distinct
elements is a non-zero-divisor. A set whose differences are units is one
(`IsUnit.mem_nonZeroDivisors`). With `d < |S|`:

* a univariate polynomial of degree at most `d` that vanishes on `S` is zero
  (`Polynomial.eq_zero_of_eval_eq_zero`), because `∏_{a ∈ S} (X − a)` divides it
  (`Polynomial.prod_X_sub_C_dvd`);
* a polynomial in `n` variables of degree at most `d` in each variable that vanishes at every point
  of `S^n` is zero (`MvPolynomial.eq_zero_of_eval_grid`), by induction on `n` through
  `finSuccEquiv`.

Mathlib's `MvPolynomial.eq_zero_of_eval_zero_at_prod_finset` assumes an integral domain; these hold
over any commutative ring, such as a quotient `K[X]/(f)` with `f` reducible.

The file also bounds the total degree of a substitution (`MvPolynomial.totalDegree_aeval_le`).
-/

@[expose] public section

open Finset

namespace Polynomial

variable {R : Type*} [CommRing R] {S : Finset R}

/-- A polynomial that vanishes on a sampling set `S` is divisible by `∏_{a ∈ S} (X − a)`. -/
theorem prod_X_sub_C_dvd (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) {p : R[X]}
    (hp : ∀ a ∈ S, p.eval a = 0) : (∏ a ∈ S, (X - C a)) ∣ p := by
  classical
  induction S using Finset.induction_on generalizing p with
  | empty => simp
  | insert a S ha ih =>
    obtain ⟨q, rfl⟩ := ih (fun x hx y hy => hS x (mem_insert_of_mem hx) y (mem_insert_of_mem hy))
      fun x hx => hp x (mem_insert_of_mem hx)
    have hreg : ∏ s ∈ S, (a - s) ∈ nonZeroDivisors R :=
      prod_mem fun s hs =>
        hS a (mem_insert_self a S) s (mem_insert_of_mem hs) fun h => ha (h ▸ hs)
    have hq : q.eval a = 0 := by
      have h := hp a (mem_insert_self a S)
      simp only [eval_mul, eval_prod, eval_sub, eval_X, eval_C] at h
      exact (mul_left_mem_nonZeroDivisors_eq_zero_iff hreg).mp h
    obtain ⟨q', rfl⟩ := dvd_iff_isRoot.mpr hq
    exact ⟨q', by rw [prod_insert ha]; ring⟩

/-- Univariate grid lemma: a polynomial of degree below `|S|` that vanishes on a sampling set `S`
is zero. -/
theorem eq_zero_of_eval_eq_zero (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R)
    {p : R[X]} (hdeg : p.natDegree < S.card) (hp : ∀ a ∈ S, p.eval a = 0) : p = 0 := by
  nontriviality R
  obtain ⟨q, hq⟩ := prod_X_sub_C_dvd hS hp
  by_contra hne
  have hq0 : q ≠ 0 := by
    rintro rfl
    exact hne (by rw [hq, mul_zero])
  have hdeg' := (monic_prod_of_monic S _ fun a _ => monic_X_sub_C a).natDegree_mul' hq0
  rw [← hq, natDegree_prod_of_monic S _ fun a _ => monic_X_sub_C a] at hdeg'
  simp only [natDegree_X_sub_C, sum_const, smul_eq_mul, mul_one] at hdeg'
  omega

end Polynomial

namespace MvPolynomial

variable {R : Type*} [CommRing R] {S : Finset R}

/-- Multivariate grid lemma: a polynomial in `n` variables of degree at most `d` in each variable
that vanishes at every point of `S^n` is zero, for a sampling set `S` with `d < |S|`. -/
theorem eq_zero_of_eval_grid (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) {d : ℕ}
    (hcard : d < S.card) :
    ∀ {n : ℕ} {p : MvPolynomial (Fin n) R}, (∀ i, p.degreeOf i ≤ d) →
      (∀ x : Fin n → R, (∀ i, x i ∈ S) → eval x p = 0) → p = 0
  | 0, p, _, hp => by
    rw [eq_C_of_isEmpty p] at hp ⊢
    simpa using hp Fin.elim0 fun i => i.elim0
  | n + 1, p, hdeg, hp => by
    have hcoeff : ∀ i, (finSuccEquiv R n p).coeff i = 0 := fun i => by
      refine eq_zero_of_eval_grid hS hcard
        (fun j => (degreeOf_coeff_finSuccEquiv p j i).trans (hdeg j.succ)) fun x hx => ?_
      have hmap : (finSuccEquiv R n p).map (eval x) = 0 := by
        refine Polynomial.eq_zero_of_eval_eq_zero hS ?_ fun a ha => ?_
        · exact Polynomial.natDegree_map_le.trans_lt
            ((natDegree_finSuccEquiv p).trans_lt ((hdeg 0).trans_lt hcard))
        · rw [← eval_eq_eval_mv_eval']
          exact hp _ fun i => Fin.cases (by simpa using ha) (fun j => by simpa using hx j) i
      simpa [Polynomial.coeff_map] using congrArg (AddMonoidAlgebra.coeff · i) hmap
    have hQ : finSuccEquiv R n p = 0 := AddMonoidAlgebra.ext <| Finsupp.ext fun i => by simp [hcoeff i]
    simpa using congrArg (finSuccEquiv R n).symm hQ

theorem totalDegree_X_le {σ : Type*} (i : σ) : (X i : MvPolynomial σ R).totalDegree ≤ 1 :=
  (totalDegree_monomial_le _ _).trans (by simp)

/-- Evaluating a substitution: `(aeval g p)(y) = p(i ↦ g_i(y))`. -/
theorem eval_aeval_eq_eval {σ τ : Type*} (g : σ → MvPolynomial τ R) (p : MvPolynomial σ R)
    (y : τ → R) : eval y (aeval g p) = eval (fun i => eval y (g i)) p := by
  induction p using MvPolynomial.induction_on with
  | C a => simp
  | add p q hp hq => simp [hp, hq]
  | mul_X p i hp => simp [hp]

/-- Substituting polynomials of total degree at most `D` multiplies the total degree by at most
`D`. -/
theorem totalDegree_aeval_le {σ τ : Type*} {g : σ → MvPolynomial τ R} {D : ℕ}
    (hg : ∀ i, (g i).totalDegree ≤ D) (p : MvPolynomial σ R) :
    (aeval g p).totalDegree ≤ p.totalDegree * D := by
  rw [aeval_def, eval₂_eq]
  refine totalDegree_finsetSum_le fun s hs => ?_
  refine (totalDegree_mul _ _).trans ?_
  rw [algebraMap_eq, totalDegree_C, zero_add]
  refine (totalDegree_finsetProd _ _).trans ?_
  calc ∑ i ∈ s.support, (g i ^ s i).totalDegree ≤ ∑ i ∈ s.support, s i * D :=
        sum_le_sum fun i _ => (totalDegree_pow _ _).trans (Nat.mul_le_mul_left _ (hg i))
    _ = (s.sum fun _ e => e) * D := by rw [Finsupp.sum, sum_mul]
    _ ≤ p.totalDegree * D := Nat.mul_le_mul_right _ (le_totalDegree hs)

end MvPolynomial
