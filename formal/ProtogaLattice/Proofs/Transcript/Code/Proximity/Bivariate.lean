import Mathlib.Algebra.Polynomial.Bivariate
import Mathlib.RingTheory.Polynomial.UniqueFactorization
import Mathlib.RingTheory.Polynomial.Basic
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.LinearAlgebra.Dimension.Constructions

/-!
# Polynomials in two variables: rows, columns and a count for coprime pairs

The algebra behind correlated agreement of Reed-Solomon codes within unique decoding
(`Proofs.Transcript.Code.Proximity.BerlekampWelch`). A polynomial of `F[X][Y]` has rows
`p(X, t) = p.eval (C t)` and columns `p(x, Y) = (swap p).eval (C x)`. Its `Y`-degree is
`natDegree p` and its `X`-degree is `natDegree (swap p)`.

* `eval_C_eq_map_swap`, `eval_eval_swap`: a row is a column of the swapped polynomial.
* `card_filter_eval_C_eq_zero_le`, `eq_zero_of_eval_C_eq_zero`: a nonzero polynomial has at most
  `natDegree` zero rows.
* `biv L M c`: the polynomial with coefficients `c`, of `Y`-degree below `L` and `X`-degree
  below `M`, linear in `c`.
* `relPrime_count`: the count that stands in for the Polishchuk-Spielman lemma (Ben-Sasson,
  Carmon, Ishai, Kopparty and Saraf, ePrint 2020/654, Lemma 4.3). It is Bézout's bound for two
  curves of given degrees in each variable, proved by a count of dimensions.
-/

namespace ProtogaLattice.RoK.Code.Proximity

open Polynomial Finset
open scoped Polynomial.Bivariate

variable {F : Type*} [Field F]

theorem eval_C_eq_map_swap (t : F) (p : F[X][Y]) :
    p.eval (C t) = (Bivariate.swap p).map (evalRingHom t) := by
  induction p using Polynomial.induction_on' with
  | add p q hp hq => simp [hp, hq]
  | monomial n a =>
    rw [Bivariate.swap_monomial, eval_monomial, Polynomial.map_mul, Polynomial.map_map]
    have hid : (evalRingHom t).comp (C : F →+* F[X]) = RingHom.id F := by
      ext r
      simp
    rw [hid, Polynomial.map_id, Polynomial.map_C, coe_evalRingHom, eval_pow, eval_X, C_pow]

theorem map_evalRingHom_eq_eval_swap (x : F) (p : F[X][Y]) :
    p.map (evalRingHom x) = (Bivariate.swap p).eval (C x) := by
  rw [eval_C_eq_map_swap, Bivariate.swap_swap_apply]

theorem natDegree_eval_C_le (t : F) (p : F[X][Y]) :
    (p.eval (C t)).natDegree ≤ (Bivariate.swap p).natDegree := by
  rw [eval_C_eq_map_swap]
  exact natDegree_map_le

theorem card_filter_eval_C_eq_zero_le {τ : Type*} {pt : τ → F} (hpt : Function.Injective pt)
    (T : Finset τ) {p : F[X][Y]} (hp : p ≠ 0) [DecidablePred fun t => p.eval (C (pt t)) = 0] :
    #(T.filter fun t => p.eval (C (pt t)) = 0) ≤ p.natDegree := by
  classical
  have hinj : Function.Injective fun t => (C (pt t) : F[X]) := fun s t h => hpt (C_injective h)
  rw [← card_image_of_injective _ hinj]
  refine (card_le_card fun r hr => ?_).trans ((Multiset.toFinset_card_le _).trans (card_roots' p))
  obtain ⟨t, ht, rfl⟩ := mem_image.mp hr
  exact Multiset.mem_toFinset.mpr ((mem_roots hp).mpr (mem_filter.mp ht).2)

theorem eq_zero_of_eval_C_eq_zero {τ : Type*} {pt : τ → F} (hpt : Function.Injective pt)
    (T : Finset τ) {p : F[X][Y]} (hdeg : p.natDegree < #T)
    (hzero : ∀ t ∈ T, p.eval (C (pt t)) = 0) : p = 0 := by
  classical
  by_contra hp
  have h := card_filter_eval_C_eq_zero_le hpt T hp
  rw [filter_true_of_mem hzero] at h
  omega

/-- The polynomial in two variables with the coefficient `c l i` at `Y ^ l X ^ i`. -/
noncomputable def biv (L M : ℕ) : (Fin L → Fin M → F) →ₗ[F] F[X][Y] where
  toFun c := ∑ l : Fin L, ∑ i : Fin M, monomial (l : ℕ) (monomial (i : ℕ) (c l i))
  map_add' c c' := by simp [sum_add_distrib]
  map_smul' a c := by simp [smul_sum, smul_monomial]

theorem biv_apply (L M : ℕ) (c : Fin L → Fin M → F) :
    biv L M c = ∑ l : Fin L, ∑ i : Fin M, monomial (l : ℕ) (monomial (i : ℕ) (c l i)) := rfl

theorem coeff_coeff_biv {L M : ℕ} (c : Fin L → Fin M → F) (l : Fin L) (i : Fin M) :
    ((biv L M c).coeff l).coeff i = c l i := by
  simp only [biv_apply, finsetSum_coeff, coeff_monomial]
  rw [sum_eq_single l (fun l' _ hl' => by simp [Fin.val_ne_of_ne hl']) (by simp),
    sum_eq_single i (fun i' _ hi' => by simp [Fin.val_ne_of_ne hi']) (by simp)]
  simp

theorem biv_eq_zero {L M : ℕ} {c : Fin L → Fin M → F} (h : biv L M c = 0) : c = 0 := by
  funext l i
  rw [← coeff_coeff_biv c l i, h]
  simp

theorem degree_biv_lt {L M : ℕ} (c : Fin L → Fin M → F) : (biv L M c).degree < L := by
  rw [← mem_degreeLT, biv_apply]
  refine Submodule.sum_mem _ fun l _ => Submodule.sum_mem _ fun i _ => ?_
  rw [mem_degreeLT]
  exact (degree_monomial_le _ _).trans_lt (by exact_mod_cast l.isLt)

theorem swap_biv {L M : ℕ} (c : Fin L → Fin M → F) :
    Bivariate.swap (biv L M c) = biv M L fun i l => c l i := by
  simp only [biv_apply, map_sum, Bivariate.swap_monomial_monomial]
  exact sum_comm

theorem natDegree_biv_mul_lt {L M a D : ℕ} (c : Fin L → Fin M → F) {p : F[X][Y]}
    (hp : p.natDegree ≤ a) (hL : L = D - a) (hD : 0 < D) : (biv L M c * p).natDegree < D := by
  by_cases hc : biv L M c = 0
  · simpa [hc] using hD
  have h1 : (biv L M c).natDegree < L := (natDegree_lt_iff_degree_lt hc).mpr (degree_biv_lt c)
  have h2 := natDegree_mul_le (p := biv L M c) (q := p)
  omega

theorem degree_eval_C_biv_lt {L M : ℕ} (c : Fin L → Fin M → F) (t : F) :
    ((biv L M c).eval (C t)).degree < M := by
  rw [eval_C_eq_map_swap, swap_biv]
  exact degree_map_le.trans_lt (degree_biv_lt _)

theorem degree_eval_C_swap_biv_lt {L M : ℕ} (c : Fin L → Fin M → F) (t : F) :
    ((Bivariate.swap (biv L M c)).eval (C t)).degree < L := by
  rw [swap_biv]
  exact degree_eval_C_biv_lt _ t

theorem eval_eval_swap (p : F[X][Y]) (x α : F) :
    ((Bivariate.swap p).eval (C x)).eval α = (p.eval (C α)).eval x := by
  rw [← map_evalRingHom_eq_eval_swap, map_evalRingHom_eval]

theorem isRelPrime_swap {p q : F[X][Y]} (h : IsRelPrime p q) :
    IsRelPrime (Bivariate.swap p) (Bivariate.swap q) := by
  intro d hdp hdq
  have hp := map_dvd (Bivariate.swap (R := F)) hdp
  have hq := map_dvd (Bivariate.swap (R := F)) hdq
  rw [Bivariate.swap_swap_apply] at hp hq
  have hd := (h hp hq).map (Bivariate.swap (R := F))
  rwa [Bivariate.swap_swap_apply] at hd

theorem swap_ne_zero {p : F[X][Y]} (h : p ≠ 0) : Bivariate.swap p ≠ 0 := fun h0 =>
  h ((Bivariate.swap (R := F)).injective (by simpa using h0))

theorem eq_zero_of_coeff_fin {p : F[X]} {n : ℕ} (hdeg : p.degree < n)
    (h : ∀ i : Fin n, p.coeff i = 0) : p = 0 := by
  ext i
  by_cases hi : i < n
  · simpa using h ⟨i, hi⟩
  · simpa using coeff_eq_zero_of_degree_lt (hdeg.trans_le (by exact_mod_cast not_lt.mp hi))

theorem degree_mul_lt_pred {f g : F[X]} {m q : ℕ} (hf : f.degree < m) (hg : g.degree < q) :
    (f * g).degree < (q + m - 1 : ℕ) := by
  by_cases hf0 : f = 0
  · simp [hf0, bot_lt_iff_ne_bot]
  by_cases hg0 : g = 0
  · simp [hg0, bot_lt_iff_ne_bot]
  have h1 := (natDegree_lt_iff_degree_lt hf0).mpr hf
  have h2 := (natDegree_lt_iff_degree_lt hg0).mpr hg
  rw [← natDegree_lt_iff_degree_lt (mul_ne_zero hf0 hg0), natDegree_mul hf0 hg0]
  omega

/-- **A count of rows for two polynomials with no common factor.** Let `E ≠ 0` and `N` in
`F[X][Y]` have no common factor, with `Y`-degrees at most `a` and `b`, and let `m` be the
`X`-degree of `E`. If on the rows `Y = pt t`, `t ∈ T`, the row of `N` is the row of `E` times a
polynomial of degree below `q`, then
`(#T − a) (q + m − 1) + (#T − b) m ≤ #T (q + m − 1)`.

The proof is a count of dimensions. Otherwise some `α`, `β`, not both zero, of `Y`-degrees below
`#T − a` and `#T − b` and `X`-degrees below `q + m − 1` and `m`, have `α + β Q_t = 0` on each
row. Then `α E + β N` vanishes on `#T` rows and has `Y`-degree below `#T`, so it is zero, and
`E` divides `β`, whose `X`-degree is below that of `E`. This replaces the resultant in the
Polishchuk-Spielman lemma (ePrint 2020/654, Lemma 4.3). -/
theorem relPrime_count {τ : Type*} {pt : τ → F} (hpt : Function.Injective pt) (T : Finset τ)
    {E N : F[X][Y]} (hrel : IsRelPrime E N) (hE : E ≠ 0) {a b q : ℕ} (ha : E.natDegree ≤ a)
    (hb : N.natDegree ≤ b) (Q : τ → F[X]) (hQ : ∀ t ∈ T, (Q t).degree < q)
    (hrow : ∀ t ∈ T, N.eval (C (pt t)) = E.eval (C (pt t)) * Q t) :
    (#T - a) * (q + (Bivariate.swap E).natDegree - 1) +
        (#T - b) * (Bivariate.swap E).natDegree ≤
      #T * (q + (Bivariate.swap E).natDegree - 1) := by
  set m := (Bivariate.swap E).natDegree with hm
  by_contra hlt
  rw [not_le] at hlt
  have hT : 0 < #T := by
    by_contra h0
    simp [Nat.eq_zero_of_not_pos h0] at hlt
  let Θ : ((Fin (#T - a) → Fin (q + m - 1) → F) × (Fin (#T - b) → Fin m → F)) →ₗ[F]
      (T → Fin (q + m - 1) → F) :=
    { toFun := fun p t i =>
        ((biv _ _ p.1).eval (C (pt t)) + (biv _ _ p.2).eval (C (pt t)) * Q t).coeff i
      map_add' := fun p p' => by
        funext t i
        simp only [Prod.fst_add, Prod.snd_add, map_add, eval_add, add_mul, coeff_add,
          Pi.add_apply]
        ring
      map_smul' := fun r p => by
        funext t i
        simp only [Prod.smul_fst, Prod.smul_snd, map_smul, eval_smul, RingHom.id_apply,
          Pi.smul_apply, smul_eq_C_mul, smul_eq_mul]
        rw [mul_assoc, ← mul_add, coeff_C_mul] }
  have hker : LinearMap.ker Θ ≠ ⊥ := LinearMap.ker_ne_bot_of_finrank_lt (by
    simpa [Module.finrank_prod, Module.finrank_pi_fintype] using hlt)
  obtain ⟨p, hpker, hp0⟩ := (Submodule.ne_bot_iff _).mp hker
  have hzero : ∀ t ∈ T,
      (biv _ _ p.1).eval (C (pt t)) + (biv _ _ p.2).eval (C (pt t)) * Q t = 0 := by
    intro t ht
    refine eq_zero_of_coeff_fin (n := q + m - 1) ((degree_add_le _ _).trans_lt (max_lt
      (degree_eval_C_biv_lt _ _) (degree_mul_lt_pred (degree_eval_C_biv_lt _ _) (hQ t ht))))
      fun i => ?_
    exact congrFun (congrFun (LinearMap.mem_ker.mp hpker) ⟨t, ht⟩) i
  have hR : biv _ _ p.1 * E + biv _ _ p.2 * N = 0 := by
    refine eq_zero_of_eval_C_eq_zero hpt T ((natDegree_add_le _ _).trans_lt (max_lt
      (natDegree_biv_mul_lt _ ha rfl hT) (natDegree_biv_mul_lt _ hb rfl hT))) fun t ht => ?_
    rw [eval_add, eval_mul, eval_mul, hrow t ht]
    linear_combination (E.eval (C (pt t))) * hzero t ht
  have hdvd : E ∣ biv _ _ p.2 * N :=
    ⟨-biv _ _ p.1, by linear_combination hR⟩
  have hβ : biv _ _ p.2 = 0 := by
    have hswap := map_dvd (Bivariate.swap (R := F)) (hrel.dvd_of_dvd_mul_right hdvd)
    by_contra hne
    have hsne := swap_ne_zero hne
    refine hsne (eq_zero_of_dvd_of_natDegree_lt hswap ?_)
    rw [natDegree_lt_iff_degree_lt hsne, swap_biv]
    exact degree_biv_lt _
  have hα : biv _ _ p.1 = 0 := by
    rw [hβ, zero_mul, add_zero] at hR
    exact (mul_eq_zero.mp hR).resolve_right hE
  exact hp0 (Prod.ext (biv_eq_zero hα) (biv_eq_zero hβ))

end ProtogaLattice.RoK.Code.Proximity
