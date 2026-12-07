import ProtogaLattice.Foundations.Polynomials.NormalForm
import PGLToMathlib.Algebra.MvPolynomial.Grid
import Mathlib.Algebra.MvPolynomial.CommRing

/-!
# Division by the generators `Z_rs` with a degree bound

Paper: Figure 3's prover step and degree check (lines 662–668), Proposition 1 (lines 477–491).

`quotPart K = ∑_{r ≤ s} Z_rs K_rs` is the quotient part of a decomposition modulo the corrected
ideal. Every `p` splits as `p = quotPart K + ∑_i c_i Y_i` with `deg K_rs ≤ deg p − 2` and
`c = nfCoeff p` (`exists_quotPart_add_ofCoeff`). This is the division algorithm for a graded
order. A monomial of degree at least 2 contains some `Y_r Y_s` with `r ≤ s`, and
`Y_r Y_s = Z_rs + Y_r` lowers its degree by one (`isQuotPart_monomial_sub`). An element of the
ideal has remainder zero (`mem_iff_nfCoeff_eq_zero`), so it equals `quotPart (divQuot p)` with
`deg (divQuot p r s) ≤ deg p − 2` (`quotPart_divQuot`, `totalDegree_divQuot_le`). That is the bound
the honest prover of Figure 3 needs for the check `deg K_rs ≤ d − 2`.

`IsQuotPart n p` says `p = quotPart K` where every nonzero `K_rs` has `deg K_rs + 2 ≤ n`. The bound
is stated for nonzero quotients so that `n < 2` forces `p = 0` instead of truncating `n − 2`.
-/

namespace ProtogaLattice.Algebra

open MvPolynomial Finset

variable {R : Type*} [CommRing R] {k : ℕ}

/-- `∑_{r ≤ s} Z_rs K_rs`. Entries with `r > s` are not read (ERR-PGL-001). -/
noncomputable def quotPart (K : Fin k → Fin k → MvPolynomial (Fin k) R) : MvPolynomial (Fin k) R :=
  ∑ r, ∑ s, if r ≤ s then zPoly R r s * K r s else 0

theorem quotPart_mem (K : Fin k → Fin k → MvPolynomial (Fin k) R) :
    quotPart K ∈ vanishingIdeal R k :=
  sum_mem fun r _ => sum_mem fun s _ => by
    split_ifs with h
    · exact Ideal.mul_mem_right _ _ (zPoly_mem_of_le h)
    · exact zero_mem _

theorem eval_quotPart (v : Fin k → R) (K : Fin k → Fin k → MvPolynomial (Fin k) R) :
    eval v (quotPart K) =
      ∑ r, ∑ s, if r ≤ s then eval v (K r s) * (v r * (v s - 1)) else 0 := by
  simp only [quotPart, map_sum]
  refine sum_congr rfl fun r _ => sum_congr rfl fun s _ => ?_
  split_ifs <;> simp [mul_comm]

theorem quotPart_add (K K' : Fin k → Fin k → MvPolynomial (Fin k) R) :
    quotPart (K + K') = quotPart K + quotPart K' := by
  simp only [quotPart, ← sum_add_distrib]
  refine sum_congr rfl fun r _ => sum_congr rfl fun s _ => ?_
  split_ifs <;> simp [mul_add]

theorem quotPart_mul (a : MvPolynomial (Fin k) R) (K : Fin k → Fin k → MvPolynomial (Fin k) R) :
    quotPart (fun r s => a * K r s) = a * quotPart K := by
  simp only [quotPart, mul_sum]
  refine sum_congr rfl fun r _ => sum_congr rfl fun s _ => ?_
  split_ifs <;> ring

/-- `p = ∑_{r ≤ s} Z_rs K_rs` where every nonzero `K_rs` has `deg K_rs + 2 ≤ n`. -/
def IsQuotPart (n : ℕ) (p : MvPolynomial (Fin k) R) : Prop :=
  ∃ K : Fin k → Fin k → MvPolynomial (Fin k) R,
    (∀ r s, K r s = 0 ∨ (K r s).totalDegree + 2 ≤ n) ∧ p = quotPart K

namespace IsQuotPart

variable {n n' : ℕ} {p q : MvPolynomial (Fin k) R}

theorem zero (n : ℕ) : IsQuotPart n (0 : MvPolynomial (Fin k) R) :=
  ⟨0, fun _ _ => Or.inl rfl, by simp [quotPart]⟩

theorem mono (h : n ≤ n') (hp : IsQuotPart n p) : IsQuotPart n' p :=
  let ⟨K, hK, hp⟩ := hp
  ⟨K, fun r s => (hK r s).imp_right (·.trans h), hp⟩

theorem add (hp : IsQuotPart n p) (hq : IsQuotPart n q) : IsQuotPart n (p + q) := by
  obtain ⟨K, hK, rfl⟩ := hp
  obtain ⟨K', hK', rfl⟩ := hq
  refine ⟨K + K', fun r s => ?_, (quotPart_add K K').symm⟩
  rcases hK r s with h | h <;> rcases hK' r s with h' | h'
  · exact Or.inl (by simp [h, h'])
  · exact Or.inr (by simpa [h] using h')
  · exact Or.inr (by simpa [h'] using h)
  · exact Or.inr ((Nat.add_le_add_right (totalDegree_add _ _) 2).trans (by omega))

theorem mul (a : MvPolynomial (Fin k) R) (hp : IsQuotPart n p) :
    IsQuotPart (a.totalDegree + n) (a * p) := by
  obtain ⟨K, hK, rfl⟩ := hp
  refine ⟨fun r s => a * K r s, fun r s => ?_, (quotPart_mul a K).symm⟩
  rcases hK r s with h | h
  · exact Or.inl (by simp [h])
  · exact Or.inr ((Nat.add_le_add_right (totalDegree_mul _ _) 2).trans (by omega))

end IsQuotPart

theorem isQuotPart_zPoly {r s : Fin k} (h : r ≤ s) : IsQuotPart 2 (zPoly R r s) := by
  classical
  refine ⟨fun r' s' => if r' = r ∧ s' = s then 1 else 0, fun r' s' => ?_, ?_⟩
  · dsimp only
    split_ifs
    · exact Or.inr (by simp)
    · exact Or.inl rfl
  · simp only [quotPart]
    rw [sum_eq_single r (fun r' _ hr' => by simp [hr']) (by simp),
      sum_eq_single s (fun s' _ hs' => by simp [hs']) (by simp)]
    simp [h]

/-- `Y_a^b − Y_a` for `b ≥ 1`. -/
theorem isQuotPart_X_pow_sub (a : Fin k) :
    ∀ {b : ℕ}, b ≠ 0 → IsQuotPart b (X a ^ b - X a : MvPolynomial (Fin k) R)
  | 1, _ => by simpa using IsQuotPart.zero (R := R) (k := k) 1
  | b + 2, _ => by
    have h : (X a ^ (b + 2) - X a : MvPolynomial (Fin k) R) =
        X a * (X a ^ (b + 1) - X a) + zPoly R a a := by
      simp only [zPoly]
      ring
    rw [h]
    refine (((isQuotPart_X_pow_sub a (b := b + 1) (by omega)).mul (X a)).mono ?_).add
      ((isQuotPart_zPoly le_rfl).mono (by omega))
    have := MvPolynomial.totalDegree_X_le (R := R) a
    omega

/-- `Y_a Y_m − Y_{min(a, m)}`, with `Y_k = 1`. -/
theorem isQuotPart_X_mul_yVar (a : Fin k) (m : Fin (k + 1)) :
    IsQuotPart 2 (X a * yVar R k m - yVar R k (min a.castSucc m)) := by
  induction m using Fin.lastCases with
  | last =>
    simpa [min_eq_left (Fin.castSucc_lt_last a).le] using IsQuotPart.zero (R := R) (k := k) 2
  | cast c =>
    rw [yVar_castSucc]
    rcases le_total a c with h | h
    · rw [min_eq_left (Fin.castSucc_le_castSucc_iff.mpr h), yVar_castSucc,
        show (X a * X c - X a : MvPolynomial (Fin k) R) = zPoly R a c by simp only [zPoly]; ring]
      exact isQuotPart_zPoly h
    · rw [min_eq_right (Fin.castSucc_le_castSucc_iff.mpr h), yVar_castSucc,
        show (X a * X c - X c : MvPolynomial (Fin k) R) = zPoly R c a by simp only [zPoly]; ring]
      exact isQuotPart_zPoly h

theorem totalDegree_yVar_le (j : Fin (k + 1)) : (yVar R k j).totalDegree ≤ 1 := by
  induction j using Fin.lastCases with
  | last => simp
  | cast i => simpa using MvPolynomial.totalDegree_X_le (R := R) i

theorem totalDegree_lagrange_le (j : Fin (k + 1)) : (lagrange R k j).totalDegree ≤ 1 := by
  induction j using Fin.cases with
  | zero => simpa using totalDegree_yVar_le (R := R) 0
  | succ i =>
    rw [lagrange_succ]
    exact (totalDegree_sub _ _).trans (max_le (totalDegree_yVar_le _) (totalDegree_yVar_le _))

theorem totalDegree_zPoly_le (r s : Fin k) : (zPoly R r s).totalDegree ≤ 2 := by
  refine (totalDegree_mul _ _).trans ?_
  have h1 := MvPolynomial.totalDegree_X_le (R := R) r
  have h2 : (X s - 1 : MvPolynomial (Fin k) R).totalDegree ≤ 1 :=
    (totalDegree_sub _ _).trans (max_le (MvPolynomial.totalDegree_X_le s) (by simp))
  omega

/-- With `deg K_rs ≤ d − 2` for `r ≤ s` and `d ≥ 2`, the quotient part has degree at most `d`. -/
theorem totalDegree_quotPart_le {K : Fin k → Fin k → MvPolynomial (Fin k) R} {d : ℕ} (hd : 2 ≤ d)
    (hK : ∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) : (quotPart K).totalDegree ≤ d :=
  totalDegree_finsetSum_le fun r _ => totalDegree_finsetSum_le fun s _ => by
    split_ifs with h
    · have := totalDegree_zPoly_le (R := R) r s
      have := hK r s h
      exact (totalDegree_mul _ _).trans (by omega)
    · simp

/-- Every monomial reduces to `Y_{min supp}` (`mk_monomial_one`) with quotients of degree at most
its degree minus 2. -/
theorem isQuotPart_monomial_sub (s : Fin k →₀ ℕ) :
    IsQuotPart (s.sum fun _ e => e) (monomial s (1 : R) - yVar R k (monoIndex s)) := by
  induction s using Finsupp.induction with
  | zero => simpa using IsQuotPart.zero (R := R) (k := k) 0
  | single_add a b f ha hb ih =>
    have hdeg : ((Finsupp.single a b + f).sum fun _ e => e) = b + f.sum fun _ e => e := by
      rw [Finsupp.sum_add_index' (fun _ => rfl) (fun _ _ _ => rfl), Finsupp.sum_single_index rfl]
    rw [hdeg, monoIndex_single_add ha hb, add_comm (Finsupp.single a b), monomial_add_single]
    by_cases hf : f = 0
    · subst hf
      rw [monoIndex_zero, min_eq_left (Fin.castSucc_lt_last a).le, yVar_castSucc]
      simpa using isQuotPart_X_pow_sub (R := R) a hb
    · have hf1 : 1 ≤ f.sum fun _ e => e := by
        obtain ⟨i, hi⟩ := Finsupp.support_nonempty_iff.mpr hf
        exact (Nat.one_le_iff_ne_zero.mpr (Finsupp.mem_support_iff.mp hi)).trans
          (Finset.single_le_sum (f := fun i => f i) (fun _ _ => Nat.zero_le _) hi)
      have hY := totalDegree_yVar_le (R := R) (monoIndex f)
      have hXb : (X a ^ b : MvPolynomial (Fin k) R).totalDegree ≤ b := (totalDegree_pow _ _).trans
        (by simpa using Nat.mul_le_mul_left b (MvPolynomial.totalDegree_X_le (R := R) a))
      have h : monomial f (1 : R) * X a ^ b - yVar R k (min a.castSucc (monoIndex f)) =
          X a ^ b * (monomial f 1 - yVar R k (monoIndex f)) +
            yVar R k (monoIndex f) * (X a ^ b - X a) +
              (X a * yVar R k (monoIndex f) - yVar R k (min a.castSucc (monoIndex f))) := by
        ring
      rw [h]
      refine (((ih.mul _).mono ?_).add (((isQuotPart_X_pow_sub a hb).mul _).mono ?_)).add
        ((isQuotPart_X_mul_yVar a _).mono ?_) <;> omega

/-- The remainder of `p` modulo the ideal, with quotients of degree at most `deg p − 2`. -/
theorem isQuotPart_sub_ofCoeff_nfCoeff (p : MvPolynomial (Fin k) R) :
    IsQuotPart p.totalDegree (p - ofCoeff (nfCoeff p)) := by
  rw [sub_ofCoeff_nfCoeff_eq]
  refine sum_induction _ (IsQuotPart p.totalDegree) (fun _ _ => IsQuotPart.add)
    (IsQuotPart.zero _) fun s hs => ((isQuotPart_monomial_sub s).mul (C (p.coeff s))).mono ?_
  rw [totalDegree_C, zero_add]
  exact le_totalDegree hs

/-- The division algorithm for a graded order: `p = ∑_{r ≤ s} Z_rs K_rs + ∑_i c_i Y_i` with
`deg K_rs ≤ deg p − 2` and `c = nfCoeff p`. -/
theorem exists_quotPart_add_ofCoeff (p : MvPolynomial (Fin k) R) :
    ∃ K : Fin k → Fin k → MvPolynomial (Fin k) R,
      (∀ r s, (K r s).totalDegree ≤ p.totalDegree - 2) ∧ p = quotPart K + ofCoeff (nfCoeff p) := by
  obtain ⟨K, hK, hp⟩ := isQuotPart_sub_ofCoeff_nfCoeff p
  refine ⟨K, fun r s => ?_, by rw [← hp, sub_add_cancel]⟩
  rcases hK r s with h | h
  · simp [h]
  · omega

/-- A fixed choice of the quotients of `exists_quotPart_add_ofCoeff`. -/
noncomputable def divQuot (p : MvPolynomial (Fin k) R) : Fin k → Fin k → MvPolynomial (Fin k) R :=
  (exists_quotPart_add_ofCoeff p).choose

theorem totalDegree_divQuot_le (p : MvPolynomial (Fin k) R) (r s : Fin k) :
    (divQuot p r s).totalDegree ≤ p.totalDegree - 2 :=
  (exists_quotPart_add_ofCoeff p).choose_spec.1 r s

theorem quotPart_divQuot_add (p : MvPolynomial (Fin k) R) :
    quotPart (divQuot p) + ofCoeff (nfCoeff p) = p :=
  (exists_quotPart_add_ofCoeff p).choose_spec.2.symm

/-- An element of the ideal is the quotient part of its own division: `p = ∑_{r ≤ s} Z_rs K_rs`
with `deg K_rs ≤ deg p − 2`. -/
theorem quotPart_divQuot {p : MvPolynomial (Fin k) R} (hp : p ∈ vanishingIdeal R k) :
    quotPart (divQuot p) = p := by
  have h := quotPart_divQuot_add p
  rwa [mem_iff_nfCoeff_eq_zero.mp hp, ofCoeff_zero, add_zero] at h

end ProtogaLattice.Algebra
