import ProtogaLattice.Foundations.Polynomials.Ideal
import Mathlib.RingTheory.Ideal.Quotient.Operations

/-!
# Normal forms modulo the vanishing ideal (Proposition 1 without Gröbner theory)

Paper: Proposition 1 (lines 477–491) and Appendix D.2, Claim 3 (lines 1128–1136). Appendix D.1's
Gröbner bases over rings are not formalized. Instead:

* `mk_monomial_one`: every monomial is congruent to `Y_{min supp}`, or to `1 = Y_k` when constant.
  (The paper's `Y_max` is the Definition 9 orientation; see ERR-PGL-001.)
* `nfCoeff p` is the explicit coefficient vector on `Y_0, …, Y_{k-1}, Y_k = 1`, and
  `sub_ofCoeff_nfCoeff_mem` says `p ≡ ∑ nfCoeff p i • Y_i`.
* `ofCoeff_eq_of_eval_pt`: evaluation at the `k + 1` points `pt k j` is injective on such sums.
* Hence the remainder is unique (`nf_unique`, Proposition 1's uniqueness claim), membership is
  decided by the remainder or by the `k + 1` evaluations, and the quotient ring is `R^{k+1}`
  (`quotientEquivPi`, Claim 3).

Everything holds over an arbitrary commutative ring.
-/

namespace ProtogaLattice.Algebra

open MvPolynomial Finset

variable {R : Type*} [CommRing R] {k : ℕ}

/-- The normal-form index of a monomial: its least variable, or `k` (`Y_k = 1`) if constant. -/
def monoIndex (s : Fin k →₀ ℕ) : Fin (k + 1) :=
  s.support.fold min (Fin.last k) Fin.castSucc

@[simp] theorem monoIndex_zero : monoIndex (0 : Fin k →₀ ℕ) = Fin.last k := by
  simp [monoIndex]

theorem monoIndex_single_add {a : Fin k} {b : ℕ} {f : Fin k →₀ ℕ} (ha : a ∉ f.support)
    (hb : b ≠ 0) : monoIndex (Finsupp.single a b + f) = min a.castSucc (monoIndex f) := by
  rw [monoIndex, Finsupp.support_single_add ha hb, fold_cons]
  rfl

/-- `monoIndex s` is the least variable of `s`, or `k` when `s = 0`. -/
theorem monoIndex_eq (s : Fin k →₀ ℕ) :
    monoIndex s = if h : s.support.Nonempty then (s.support.min' h).castSucc else Fin.last k := by
  split_ifs with h
  · refine le_antisymm ?_ ?_
    · exact (fold_min_le _).mpr (Or.inr ⟨_, s.support.min'_mem h, le_rfl⟩)
    · refine (le_fold_min _).mpr ⟨(Fin.castSucc_lt_last _).le, fun i hi => ?_⟩
      exact Fin.castSucc_le_castSucc_iff.mpr (s.support.min'_le i hi)
  · rw [Finset.not_nonempty_iff_eq_empty] at h
    simp [monoIndex, h]

theorem yVar_monoIndex (s : Fin k →₀ ℕ) :
    yVar R k (monoIndex s) = if h : s.support.Nonempty then X (s.support.min' h) else 1 := by
  rw [monoIndex_eq]
  split_ifs <;> simp

section Quotient

local notation "π" => Ideal.Quotient.mk (vanishingIdeal R k)

theorem mk_X_mul_yVar (a : Fin k) (m : Fin (k + 1)) :
    π (X a) * π (yVar R k m) = π (yVar R k (min a.castSucc m)) := by
  induction m using Fin.lastCases with
  | last => simp [min_eq_left (Fin.castSucc_lt_last a).le]
  | cast c =>
    rw [yVar_castSucc, mk_X_mul_X]
    rcases le_total a c with h | h <;> simp [h]

theorem mk_X_pow (a : Fin k) {b : ℕ} (hb : b ≠ 0) : π (X a ^ b) = π (X a) := by
  induction b with
  | zero => exact absurd rfl hb
  | succ b ih =>
    rcases Nat.eq_zero_or_pos b with rfl | hb'
    · simp
    · rw [pow_succ, map_mul, ih hb'.ne', mk_X_mul_X, min_self]

/-- Every monomial reduces to `Y_{min supp}`, or to `Y_k = 1` when its support is empty. -/
theorem mk_monomial_one (s : Fin k →₀ ℕ) :
    π (monomial s (1 : R)) = π (yVar R k (monoIndex s)) := by
  induction s using Finsupp.induction with
  | zero => simp
  | single_add a b f ha hb ih =>
    rw [monoIndex_single_add ha hb, add_comm, monomial_add_single, map_mul, mul_comm,
      mk_X_pow a hb, ih, mk_X_mul_yVar]

end Quotient

theorem monomial_sub_yVar_mem (s : Fin k →₀ ℕ) :
    monomial s (1 : R) - yVar R k (monoIndex s) ∈ vanishingIdeal R k :=
  Ideal.Quotient.eq.mp (mk_monomial_one s)

/-- Normal-form coefficients of `p` on `Y_0, …, Y_{k-1}, Y_k = 1`. -/
noncomputable def nfCoeff (p : MvPolynomial (Fin k) R) (i : Fin (k + 1)) : R :=
  ∑ s ∈ p.support with monoIndex s = i, p.coeff s

/-- The polynomial `∑_i c_i Y_i` with `Y_k = 1`; its image is the normal-form subspace. -/
noncomputable def ofCoeff (c : Fin (k + 1) → R) : MvPolynomial (Fin k) R :=
  ∑ i, C (c i) * yVar R k i

@[simp] theorem ofCoeff_zero : ofCoeff (0 : Fin (k + 1) → R) = 0 := by
  simp [ofCoeff]

theorem ofCoeff_sub (c c' : Fin (k + 1) → R) : ofCoeff (c - c') = ofCoeff c - ofCoeff c' := by
  simp [ofCoeff, sub_mul, sum_sub_distrib]

theorem ofCoeff_nfCoeff (p : MvPolynomial (Fin k) R) :
    ofCoeff (nfCoeff p) = ∑ s ∈ p.support, C (p.coeff s) * yVar R k (monoIndex s) := by
  simp only [ofCoeff, nfCoeff, map_sum, sum_mul]
  rw [← sum_fiberwise_of_maps_to (g := monoIndex) (t := univ) fun _ _ => mem_univ _]
  refine sum_congr rfl fun i _ => sum_congr rfl fun s hs => ?_
  rw [(mem_filter.mp hs).2]

/-- `p` minus its normal form, monomial by monomial. -/
theorem sub_ofCoeff_nfCoeff_eq (p : MvPolynomial (Fin k) R) :
    p - ofCoeff (nfCoeff p) =
      ∑ s ∈ p.support, C (p.coeff s) * (monomial s 1 - yVar R k (monoIndex s)) := by
  rw [ofCoeff_nfCoeff]
  conv_lhs => arg 1; rw [as_sum p]
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun s _ => ?_
  rw [mul_sub, C_mul_monomial, mul_one]

/-- Existence of the remainder: `p ≡ ∑_i nfCoeff p i • Y_i` modulo the ideal. -/
theorem sub_ofCoeff_nfCoeff_mem (p : MvPolynomial (Fin k) R) :
    p - ofCoeff (nfCoeff p) ∈ vanishingIdeal R k := by
  rw [sub_ofCoeff_nfCoeff_eq]
  exact sum_mem fun s _ => Ideal.mul_mem_left _ _ (monomial_sub_yVar_mem s)

/-- Evaluating a normal form at `pt k j` sums the coefficients of `Y_i` for `i ≥ j`. -/
theorem eval_pt_ofCoeff (c : Fin (k + 1) → R) (j : Fin (k + 1)) :
    eval (pt R k j) (ofCoeff c) = ∑ i, if j ≤ i then c i else 0 := by
  simp [ofCoeff, eval_pt_yVar]

theorem eval_pt_last_ofCoeff (c : Fin (k + 1) → R) :
    eval (pt R k (Fin.last k)) (ofCoeff c) = c (Fin.last k) := by
  simp [eval_pt_ofCoeff, Fin.last_le_iff]

theorem eval_pt_castSucc_sub_succ_ofCoeff (c : Fin (k + 1) → R) (j : Fin k) :
    eval (pt R k j.castSucc) (ofCoeff c) - eval (pt R k j.succ) (ofCoeff c) = c j.castSucc := by
  rw [eval_pt_ofCoeff, eval_pt_ofCoeff, ← sum_sub_distrib]
  calc ∑ i, ((if j.castSucc ≤ i then c i else 0) - if j.succ ≤ i then c i else 0)
      = ∑ i, if j.castSucc = i then c i else 0 := sum_congr rfl fun i _ => by
        simp only [← Fin.castSucc_lt_iff_succ_le]
        rcases lt_trichotomy j.castSucc i with h | rfl | h
        · simp [h.le, h, h.ne]
        · simp
        · simp [not_le.mpr h, not_lt.mpr h.le, h.ne']
    _ = c j.castSucc := by simp

/-- Claim 3 (injectivity): a normal form is determined by its values at the `k + 1` points. -/
theorem ofCoeff_eq_of_eval_pt {c c' : Fin (k + 1) → R}
    (h : ∀ j, eval (pt R k j) (ofCoeff c) = eval (pt R k j) (ofCoeff c')) : c = c' := by
  funext i
  induction i using Fin.lastCases with
  | last => rw [← eval_pt_last_ofCoeff c, ← eval_pt_last_ofCoeff c', h]
  | cast j =>
    rw [← eval_pt_castSucc_sub_succ_ofCoeff c, ← eval_pt_castSucc_sub_succ_ofCoeff c', h, h]

theorem ofCoeff_eq_of_sub_mem {c c' : Fin (k + 1) → R}
    (h : ofCoeff c - ofCoeff c' ∈ vanishingIdeal R k) : c = c' := by
  refine ofCoeff_eq_of_eval_pt fun j => ?_
  have := eval_pt_of_mem h j
  rwa [map_sub, sub_eq_zero] at this

/-- Proposition 1 (uniqueness of the remainder): every `p` has exactly one normal form. -/
theorem nf_unique (p : MvPolynomial (Fin k) R) :
    ∃! c : Fin (k + 1) → R, p - ofCoeff c ∈ vanishingIdeal R k := by
  refine ⟨nfCoeff p, sub_ofCoeff_nfCoeff_mem p, fun c hc => ?_⟩
  refine ofCoeff_eq_of_sub_mem ?_
  have := sub_mem (sub_ofCoeff_nfCoeff_mem p) hc
  rwa [sub_sub_sub_cancel_left] at this

theorem mem_iff_nfCoeff_eq_zero {p : MvPolynomial (Fin k) R} :
    p ∈ vanishingIdeal R k ↔ nfCoeff p = 0 := by
  constructor
  · intro hp
    exact ((nf_unique p).unique (sub_ofCoeff_nfCoeff_mem p) (by simpa using hp))
  · intro h
    simpa [h] using sub_ofCoeff_nfCoeff_mem p

/-- Membership in the corrected ideal is decided by the `k + 1` evaluations. -/
theorem mem_iff_eval_pt {p : MvPolynomial (Fin k) R} :
    p ∈ vanishingIdeal R k ↔ ∀ j, eval (pt R k j) p = 0 := by
  refine ⟨fun hp j => eval_pt_of_mem hp j, fun h => ?_⟩
  have hr := sub_ofCoeff_nfCoeff_mem p
  have h0 : nfCoeff p = 0 := ofCoeff_eq_of_eval_pt fun j => by
    have := eval_pt_of_mem hr j
    rw [map_sub, h j, zero_sub, neg_eq_zero] at this
    simp [this]
  simpa [h0] using hr

/-- Evaluation at the `k + 1` interpolation points. -/
noncomputable def evalPts (k : ℕ) : MvPolynomial (Fin k) R →+* (Fin (k + 1) → R) :=
  RingHom.pi fun j => eval (pt R k j)

@[simp] theorem evalPts_apply (p : MvPolynomial (Fin k) R) (j : Fin (k + 1)) :
    evalPts k p j = eval (pt R k j) p :=
  rfl

theorem ker_evalPts : RingHom.ker (evalPts (R := R) k) = vanishingIdeal R k := by
  ext p
  simp [RingHom.mem_ker, funext_iff, mem_iff_eval_pt]

theorem evalPts_surjective : Function.Surjective (evalPts (R := R) k) := by
  intro v
  refine ⟨∑ i, C (v i) * lagrange R k i, funext fun j => ?_⟩
  simp [eval_pt_lagrange]

/-- Claim 3: the quotient by the corrected ideal is `R^{k+1}`, via the `k + 1` evaluations. -/
noncomputable def quotientEquivPi (k : ℕ) :
    MvPolynomial (Fin k) R ⧸ vanishingIdeal R k ≃+* (Fin (k + 1) → R) :=
  (Ideal.quotEquivOfEq ker_evalPts.symm).trans
    (RingHom.quotientKerEquivOfSurjective evalPts_surjective)

end ProtogaLattice.Algebra
