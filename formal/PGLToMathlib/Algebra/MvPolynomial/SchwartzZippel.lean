module

public import PGLToMathlib.Algebra.MvPolynomial.Grid
public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Algebra.MvPolynomial.Variables
public import Mathlib.Algebra.Order.GroupWithZero.Finset
public import Mathlib.Algebra.Order.Ring.Finset
public import Mathlib.Data.Fin.Tuple.Finset

/-!
# The Schwartz–Zippel lemma over sampling sets

`R` is any commutative ring. A finite `S ⊆ R` is a sampling set when the difference of two distinct
elements is a non-zero-divisor, written `∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R`. The
zeros of `p` in `S^n` are the points of `Fintype.piFinset fun _ => S` at which `p` evaluates to
`0`.

* A nonzero univariate polynomial has at most `natDegree` roots in a sampling set
  (`Polynomial.card_roots_le_natDegree`).
* `MvPolynomial.card_zeros_div_le_sup_sum` is Mathlib's `MvPolynomial.schwartz_zippel_sup_sum` with
  the integral domain replaced by a sampling set in each coordinate. The proof is Mathlib's (Bolton
  Bailey, Yaël Dillies, Andrew Yang; `Mathlib/Algebra/MvPolynomial/SchwartzZippel.lean`, Apache 2.0)
  with three changes: `Polynomial.card_roots'`, which needs a domain, is replaced by
  `Polynomial.card_roots_le_natDegree`; the side goals `0 ≤ c` that `gcongr` and `positivity`
  discharged are closed by `zero_le`; and the split of the zero set uses
  `card_filter_add_card_filter_not`.
* Total-degree form: at most `totalDegree p · |S|^(n−1)` zeros
  (`MvPolynomial.card_zeros_le_totalDegree_mul`); with every `degreeOf i p ≤ d`, at most
  `d·n·|S|^(n−1)` (`MvPolynomial.card_zeros_le_of_degreeOf_le`), so the fraction of zeros is at
  most `d·n / |S|` (`MvPolynomial.card_zeros_div_le`).
-/

@[expose] public section

open Finset Fin Fintype

local notation:70 s:70 " ^^ " n:71 => piFinset fun i : Fin n ↦ s i

variable {R : Type*} [CommRing R]

namespace Nat

/-- Clearing the denominator of a fraction of zeros: `c / s^n ≤ D / s` with `c ≤ s^n` gives
`c ≤ D · s^(n−1)`. -/
theorem le_mul_pow_pred_of_div_le {c D s n : ℕ} (hc : c ≤ s ^ n)
    (h : (c : ℚ≥0) / s ^ n ≤ D / s) : c ≤ D * s ^ (n - 1) := by
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · rcases n with _ | n
    · simp at h
      omega
    · simp at hc
      simp [hc]
  · rw [div_le_div_iff₀ (by positivity) (by exact_mod_cast hs)] at h
    have h' : c * s ≤ D * s ^ n := by exact_mod_cast h
    rcases n with _ | n
    · simp only [pow_zero, mul_one, Nat.zero_sub] at h' ⊢
      exact le_trans (Nat.le_mul_of_pos_right c hs) h'
    · rw [pow_succ, ← mul_assoc] at h'
      simpa using Nat.le_of_mul_le_mul_right h' hs

end Nat

namespace Polynomial

variable [DecidableEq R]

/-- A nonzero polynomial has at most `natDegree` roots in a sampling set. -/
theorem card_roots_le_natDegree {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) {p : Polynomial R} (hp : p ≠ 0) :
    #{a ∈ S | p.eval a = 0} ≤ p.natDegree := by
  by_contra! h
  exact hp (Polynomial.eq_zero_of_eval_eq_zero
    (fun a ha b hb => hS a (mem_filter.1 ha).1 b (mem_filter.1 hb).1) h
    fun a ha => (mem_filter.1 ha).2)

end Polynomial

namespace MvPolynomial

/-- A polynomial of degree at most `d` in each of `n` variables has total degree at most `d·n`. -/
theorem totalDegree_le_of_degreeOf_le {n d : ℕ} {p : MvPolynomial (Fin n) R}
    (h : ∀ i, p.degreeOf i ≤ d) : p.totalDegree ≤ d * n := by
  refine Finset.sup_le fun s hs => ?_
  rw [Finsupp.sum_fintype _ _ fun _ => rfl]
  calc ∑ i, s i ≤ ∑ _i : Fin n, d := sum_le_sum fun i _ => (monomial_le_degreeOf i hs).trans (h i)
    _ = d * n := by simp [mul_comm]

variable [DecidableEq R]

/-- Schwartz–Zippel over sampling sets, sharpest form: the fraction of the points of
`∏_i S_i` at which a nonzero `p` vanishes is at most the largest `∑_i s_i / |S_i|` over the
monomials `s` of `p`. -/
theorem card_zeros_div_le_sup_sum :
    ∀ {n} {p : MvPolynomial (Fin n) R} (S : Fin n → Finset R),
      (∀ i, ∀ a ∈ S i, ∀ b ∈ S i, a ≠ b → a - b ∈ nonZeroDivisors R) → p ≠ 0 →
      #{x ∈ S ^^ n | eval x p = 0} / ∏ i, (#(S i) : ℚ≥0) ≤
        p.support.sup fun s ↦ ∑ i, (s i / #(S i) : ℚ≥0)
  | 0, p, S, _, hp => by
    rw [p.eq_C_of_isEmpty] at *
    simp [C_ne_zero.mp hp]
  | n + 1, p, S, hS, hp => by
    set p' : Polynomial (MvPolynomial (Fin n) R) := finSuccEquiv R n p with hp'
    set k := p'.natDegree with hk
    set pₖ := p'.leadingCoeff with hpₖ
    have hp'₀ : p' ≠ 0 := EmbeddingLike.map_ne_zero_iff.2 hp
    have hpₖ₀ : pₖ ≠ 0 := by simpa [pₖ, k]
    calc
      #{x ∈ S ^^ (n + 1) | eval x p = 0} / ∏ i, (#(S i) : ℚ≥0)
        = #{x ∈ S ^^ (n + 1) | eval x p = 0 ∧ eval (tail x) pₖ = 0} / ∏ i, (#(S i) : ℚ≥0)
          + #{x ∈ S ^^ (n + 1) | eval x p = 0 ∧ eval (tail x) pₖ ≠ 0} / ∏ i, (#(S i) : ℚ≥0) := by
        rw [← add_div, ← Nat.cast_add, ← filter_filter, ← filter_filter,
          card_filter_add_card_filter_not]
      _ ≤ (pₖ.support.sup fun s ↦ ∑ i, (s i / #(S i.succ) : ℚ≥0)) + p.degreeOf 0 / #(S 0) := ?_
      _ ≤ p.support.sup fun s ↦ ∑ i, (s i / #(S i) : ℚ≥0) := ?_
    · refine add_le_add ?_ ?_
      · calc
          #{x ∈ S ^^ (n + 1) | eval x p = 0 ∧ eval (tail x) pₖ = 0} / ∏ i, (#(S i) : ℚ≥0)
            ≤ #{x ∈ S ^^ (n + 1) | eval (tail x) pₖ = 0} / ∏ i, (#(S i) : ℚ≥0) :=
            div_le_div_of_nonneg_right
              (Nat.cast_le.2 (card_le_card (monotone_filter_right _ fun _ _ => And.right)))
              _root_.zero_le
          _ = #(S 0) * #{xₜ ∈ tail S ^^ n | eval xₜ pₖ = 0}
              / (#(S 0) * (∏ i, #(S (.succ i)) : ℚ≥0)) := by
            rw [card_consEquiv_filter_piFinset S fun x ↦ eval x pₖ = 0, prod_univ_succ, tail_def]
            norm_cast
          _ ≤ #{xₜ ∈ tail S ^^ n | eval xₜ pₖ = 0} / ∏ i, (#(S (.succ i)) : ℚ≥0) :=
            mul_div_mul_left_le _root_.zero_le
          _ ≤ (pₖ.support.sup fun s ↦ ∑ i, (s i / #(S (.succ i)) : ℚ≥0)) :=
            card_zeros_div_le_sup_sum _ (fun i => hS i.succ) hpₖ₀
      · calc
          #{x ∈ S ^^ (n + 1) | eval x p = 0 ∧ eval (tail x) pₖ ≠ 0} / ∏ i, (#(S i) : ℚ≥0)
            ≤ ↑(p.degreeOf 0 * ∏ i, #(S (.succ i))) / ∏ i, (#(S i) : ℚ≥0) := ?_
          _ = p.degreeOf 0 * (∏ i, #(S (.succ i))) / (#(S 0) * ∏ i, #(S (.succ i))) := by
            norm_cast; rw [prod_univ_succ]
          _ ≤ (p.degreeOf 0 / #(S 0) : ℚ≥0) := mul_div_mul_right_le _root_.zero_le
        refine div_le_div_of_nonneg_right (Nat.cast_le.2 ?_) _root_.zero_le
        calc
          #{x ∈ S ^^ (n + 1) | eval x p = 0 ∧ eval (tail x) pₖ ≠ 0}
            = #{x ∈ S ^^ (n + 1) | eval (tail x) pₖ ≠ 0 ∧ eval x p = 0} := by simp_rw [and_comm]
          _ = #({xₜ ∈ tail S ^^ n | eval xₜ pₖ ≠ 0}.biUnion fun xₜ ↦ image (fun x₀ ↦ (x₀, xₜ))
                {x₀ ∈ S 0 | eval (cons x₀ xₜ) p = 0}) := by
            rw [← filter_filter, filter_piFinset_eq_map_consEquiv S (fun r ↦ eval r pₖ ≠ 0),
              filter_map, card_map, product_eq_biUnion_right, filter_biUnion]
            simp [filter_image]
            rfl
          _ ≤ ∑ xₜ ∈ tail S ^^ n with eval xₜ pₖ ≠ 0,
                #(image (fun x₀ ↦ (x₀, xₜ)) {x₀ ∈ S 0 | eval (cons x₀ xₜ) p = 0}) :=
            card_biUnion_le
          _ ≤ ∑ xₜ ∈ tail S ^^ n with eval xₜ pₖ ≠ 0, #{x₀ ∈ S 0 | eval (cons x₀ xₜ) p = 0} :=
            sum_le_sum fun _ _ => card_image_le
          _ ≤ ∑ xₜ ∈ tail S ^^ n with eval xₜ pₖ ≠ 0, p.degreeOf 0 := ?_
          _ ≤ ∑ _xₜ ∈ tail S ^^ n, p.degreeOf 0 := sum_le_sum_of_subset (filter_subset _ _)
          _ = p.degreeOf 0 * ∏ i, #(S (.succ i)) := by simp [mul_comm, tail]
        refine sum_le_sum fun xₜ hxₜ => ?_
        set pₓ := p'.map (eval xₜ) with hpₓ
        have hpₓdeg : pₓ.natDegree = k := by
          rw [hpₓ, hk, Polynomial.natDegree_map_of_leadingCoeff_ne_zero _ (mem_filter.1 hxₜ).2]
        have hpₓ₀ : pₓ ≠ 0 := fun h ↦ (mem_filter.1 hxₜ).2 <| by
          rw [hpₖ, Polynomial.leadingCoeff, ← hk, ← hpₓdeg, h, Polynomial.natDegree_zero,
            ← Polynomial.coeff_map, ← hpₓ, h, Polynomial.coeff_zero]
        calc
          #{x₀ ∈ S 0 | eval (cons x₀ xₜ) p = 0} = #{x₀ ∈ S 0 | pₓ.eval x₀ = 0} := by
            simp only [eval_eq_eval_mv_eval', pₓ, p']
          _ ≤ pₓ.natDegree := Polynomial.card_roots_le_natDegree (hS 0) hpₓ₀
          _ = k := hpₓdeg
          _ ≤ p.degreeOf 0 := by
            have :
              (ofLex (AddMonoidAlgebra.supDegree toLex p'.leadingCoeff)).cons k ∈ p.support := by
              rwa [← mem_support_coeff_finSuccEquiv, mem_support_iff, ← hp', hk,
                ← Polynomial.leadingCoeff, ← hpₖ, ← leadingCoeff_toLex,
                AddMonoidAlgebra.leadingCoeff_ne_zero toLex.injective]
            simpa using monomial_le_degreeOf 0 this
    · rw [Finset.sup_add (support_nonempty.mpr hpₖ₀)]
      apply Finset.sup_le
      rintro i hi
      refine le_sup_of_le (mem_support_coeff_finSuccEquiv.mp hi) ?_
      rw [Fin.sum_univ_succ, add_comm]
      dsimp
      simp [natDegree_finSuccEquiv, p']

/-- Schwartz–Zippel over a sampling set, total-degree form: a nonzero `p` vanishes on at most a
`totalDegree p / |S|` fraction of `S^n`. -/
theorem card_zeros_div_le_totalDegree {n : ℕ} {p : MvPolynomial (Fin n) R} {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) (hp : p ≠ 0) :
    #{x ∈ piFinset fun _ : Fin n ↦ S | eval x p = 0} / (#S ^ n : ℚ≥0) ≤ p.totalDegree / #S :=
  calc
    _ = #{x ∈ piFinset fun _ : Fin n ↦ S | eval x p = 0} / (∏ _i : Fin n, #S : ℚ≥0) := by simp
    _ ≤ p.support.sup fun s ↦ ∑ i, (s i / #S : ℚ≥0) :=
      card_zeros_div_le_sup_sum _ (fun _ => hS) hp
    _ = p.totalDegree / #S := by
      obtain rfl | hs := S.eq_empty_or_nonempty
      · simp
      simp_rw [totalDegree, Nat.cast_finsetSup]
      rw [sup_div₀ _root_.zero_le]
      simp [← sum_div, Finsupp.sum_fintype]

/-- Schwartz–Zippel over a sampling set, total-degree form in counting: a nonzero `p` has at most
`totalDegree p · |S|^(n−1)` zeros in `S^n`. -/
theorem card_zeros_le_totalDegree_mul {n : ℕ} {p : MvPolynomial (Fin n) R} {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) (hp : p ≠ 0) :
    #{x ∈ piFinset fun _ : Fin n ↦ S | eval x p = 0} ≤ p.totalDegree * #S ^ (n - 1) :=
  Nat.le_mul_pow_pred_of_div_le ((card_filter_le _ _).trans (by simp))
    (by exact_mod_cast card_zeros_div_le_totalDegree hS hp)

/-- Lemma 1 in counting form: a nonzero `p` of degree at most `d` in each of its `n` variables has
at most `d·n·|S|^(n−1)` zeros in `S^n`. -/
theorem card_zeros_le_of_degreeOf_le {n d : ℕ} {p : MvPolynomial (Fin n) R} {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) (hp : p ≠ 0)
    (hdeg : ∀ i, p.degreeOf i ≤ d) :
    #{x ∈ piFinset fun _ : Fin n ↦ S | eval x p = 0} ≤ d * n * #S ^ (n - 1) :=
  (card_zeros_le_totalDegree_mul hS hp).trans
    (Nat.mul_le_mul_right _ (totalDegree_le_of_degreeOf_le hdeg))

/-- Lemma 1 as printed: `Pr_{r ← S^n}[p(r) = 0] ≤ d·n / |S|` for a nonzero `p` of degree at most
`d` in each variable, as a rational inequality. -/
theorem card_zeros_div_le {n d : ℕ} {p : MvPolynomial (Fin n) R} {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) (hp : p ≠ 0)
    (hdeg : ∀ i, p.degreeOf i ≤ d) :
    (#{x ∈ piFinset fun _ : Fin n ↦ S | eval x p = 0} : ℚ) / (#S : ℚ) ^ n ≤ d * n / #S := by
  have h : (#{x ∈ piFinset fun _ : Fin n ↦ S | eval x p = 0} : ℚ≥0) / (#S ^ n : ℚ≥0) ≤
      ((d * n : ℕ) : ℚ≥0) / #S :=
    (card_zeros_div_le_totalDegree hS hp).trans <| div_le_div_of_nonneg_right
      (by exact_mod_cast totalDegree_le_of_degreeOf_le hdeg) _root_.zero_le
  have h' := NNRat.coe_le_coe.2 h
  push_cast at h'
  exact h'

end MvPolynomial
