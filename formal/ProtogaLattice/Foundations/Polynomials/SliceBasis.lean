import ProtogaLattice.Foundations.Polynomials.Slice
import Mathlib.Algebra.Order.Antidiag.FinsuppEquiv
import Mathlib.Data.Fintype.BigOperators

/-!
# A basis of the polynomials that vanish at `(1, …, 1)`

Paper: Figure 2 and Figure 3, whose verifiers use the quotients `K_rs` only through
`Q = ∑_{r ≤ s} K_rs Z_rs` on the slice `Y_0 = 1` (lines 581–587, 668–675, 701); Table 4's prover
message counts (lines 765–776) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

`V_{k,d}` is the set of `P ∈ R[y_1, …, y_k]` with total degree at most `d` and `P(1, …, 1) = 0`.
Over any commutative ring it has the basis `{y^a − 1 : 1 ≤ |a| ≤ d}`:

* `sliceExps k d` is the index set `A_{k,d}` of exponents with `1 ≤ |a| ≤ d`, and
  `|A_{k,d}| = binom(k + d, d) − 1` (`card_sliceExps`);
* `sliceEnc q = ∑_{a ∈ A_{k,d}} q_a (y^a − 1)` and `sliceDec d P`, the coefficients of `P` at
  `A_{k,d}`, are inverse bijections between `A_{k,d} → R` and `V_{k,d}` (`sliceDec_sliceEnc`,
  `sliceEnc_sliceDec`, `range_sliceEnc`). The coefficient of `y^a` in `sliceEnc q` is `q_a`, and
  the constant term is `−∑_a q_a`;
* with `d ≥ 2`, `V_{k,d}` is also the set of slices `∑_{r ≤ s} K_rs(1, y) Z_rs(1, y)` with
  `deg K_rs ≤ d − 2` (`range_sliceEnc_eq`, from `Foundations.Polynomials.Slice`). So a verifier that receives the
  coefficients `q` sees exactly the polynomials it sees when it receives quotients;
* over a finite ring with at least two elements, every map `(Fin n → R) → R[y_1, …, y_k]` whose
  image contains `V_{k,d}` has `n ≥ binom(k + d, d) − 1` (`card_sliceExps_le`): the basis uses
  the fewest ring elements of any encoding of `V_{k,d}`.
-/

namespace ProtogaLattice.Algebra

open MvPolynomial Finset

/-- `A_{k,d}`: the exponents `a ∈ ℕ^k` with `1 ≤ |a| ≤ d`. -/
noncomputable def sliceExps (k d : ℕ) : Finset (Fin k →₀ ℕ) :=
  (Icc 1 d).biUnion fun n => (univ : Finset (Fin k)).finsuppAntidiag n

theorem mem_sliceExps {k d : ℕ} {a : Fin k →₀ ℕ} :
    a ∈ sliceExps k d ↔ 1 ≤ (a.sum fun _ e => e) ∧ (a.sum fun _ e => e) ≤ d := by
  rw [Finsupp.sum_fintype _ _ fun _ => rfl]
  simp [sliceExps]

theorem ne_zero_of_mem_sliceExps {k d : ℕ} {a : Fin k →₀ ℕ} (ha : a ∈ sliceExps k d) : a ≠ 0 := by
  rintro rfl
  simp [mem_sliceExps] at ha

theorem one_le_sum_of_ne_zero {k : ℕ} {a : Fin k →₀ ℕ} (ha : a ≠ 0) : 1 ≤ a.sum fun _ e => e := by
  obtain ⟨i, hi⟩ := Finsupp.support_nonempty_iff.mpr ha
  exact (Nat.one_le_iff_ne_zero.mpr (Finsupp.mem_support_iff.mp hi)).trans
    (single_le_sum (f := fun i => a i) (fun _ _ => Nat.zero_le _) hi)

/-- `∑_{n=1}^{d} binom(k + n − 1, n) = binom(k + d, d) − 1`. -/
theorem sum_Icc_choose (k d : ℕ) : ∑ n ∈ Icc 1 d, (k + n - 1).choose n = (k + d).choose d - 1 := by
  induction d with
  | zero => simp
  | succ d ih =>
    rw [sum_Icc_succ_top (by omega), ih, show k + (d + 1) - 1 = k + d by omega,
      show k + (d + 1) = k + d + 1 by omega, Nat.choose_succ_succ']
    have := Nat.choose_pos (show d ≤ k + d by omega)
    omega

/-- `|A_{k,d}| = binom(k + d, d) − 1`. -/
theorem card_sliceExps (k d : ℕ) : (sliceExps k d).card = (k + d).choose d - 1 := by
  rw [sliceExps, card_biUnion]
  · simp only [card_finsuppAntidiag_nat_eq_choose, card_univ, Fintype.card_fin]
    exact sum_Icc_choose k d
  · intro m _ n _ hmn
    refine Finset.disjoint_left.mpr fun a ham han => hmn ?_
    rw [mem_finsuppAntidiag'] at ham han
    rw [← ham.1, ← han.1]

variable {R : Type*} [CommRing R] {k d : ℕ}

/-- `∑_{a ∈ A_{k,d}} q_a (y^a − 1)`. -/
noncomputable def sliceEnc (q : sliceExps k d → R) : MvPolynomial (Fin k) R :=
  ∑ a : sliceExps k d, C (q a) * (monomial (a : Fin k →₀ ℕ) 1 - 1)

/-- The coefficients of `P` at the exponents of `A_{k,d}`. -/
def sliceDec (d : ℕ) (P : MvPolynomial (Fin k) R) : sliceExps k d → R :=
  fun a => P.coeff a

theorem coeff_sliceEnc (q : sliceExps k d → R) (b : Fin k →₀ ℕ) :
    (sliceEnc q).coeff b = ∑ a : sliceExps k d,
      q a * ((if (a : Fin k →₀ ℕ) = b then 1 else 0) - if 0 = b then 1 else 0) := by
  classical
  simp [sliceEnc, coeff_C_mul, coeff_monomial, coeff_one]

/-- The coefficient of `y^a` in `sliceEnc q` is `q_a`. -/
theorem sliceDec_sliceEnc (q : sliceExps k d → R) : sliceDec d (sliceEnc q) = q := by
  classical
  funext a
  rw [sliceDec, coeff_sliceEnc]
  have h0 : (0 : Fin k →₀ ℕ) ≠ a := (ne_zero_of_mem_sliceExps a.2).symm
  simp only [h0, ite_false, sub_zero, mul_ite, mul_one, mul_zero, Subtype.coe_inj]
  simp

theorem sliceEnc_injective : Function.Injective (sliceEnc (R := R) (k := k) (d := d)) :=
  fun q q' h => by rw [← sliceDec_sliceEnc q, h, sliceDec_sliceEnc]

theorem totalDegree_sliceEnc_le (q : sliceExps k d → R) : (sliceEnc q).totalDegree ≤ d := by
  refine totalDegree_finsetSum_le fun a _ => (totalDegree_mul _ _).trans ?_
  rw [totalDegree_C, zero_add]
  refine (totalDegree_sub _ _).trans (max_le ?_ (by simp))
  exact (totalDegree_monomial_le _ _).trans (mem_sliceExps.mp a.2).2

theorem eval_one_sliceEnc (q : sliceExps k d → R) : eval (fun _ => 1) (sliceEnc q) = 0 := by
  simp [sliceEnc, eval_monomial]

theorem eval_one_eq_sum_coeff (P : MvPolynomial (Fin k) R) :
    eval (fun _ => 1) P = ∑ s ∈ P.support, P.coeff s := by
  simp [eval_eq]

/-- `sliceEnc` is onto `V_{k,d}`: `P = ∑_{a ∈ A_{k,d}} coeff_a(P) (y^a − 1)` whenever
`deg P ≤ d` and `P(1, …, 1) = 0`. -/
theorem sliceEnc_sliceDec {P : MvPolynomial (Fin k) R} (hdeg : P.totalDegree ≤ d)
    (h1 : eval (fun _ => 1) P = 0) : sliceEnc (sliceDec d P) = P := by
  classical
  have hsupp : P.support ⊆ insert 0 (sliceExps k d) := fun s hs => by
    by_cases h0 : s = 0
    · exact mem_insert.mpr (Or.inl h0)
    · exact mem_insert_of_mem (mem_sliceExps.mpr ⟨one_le_sum_of_ne_zero h0,
        (le_totalDegree hs).trans hdeg⟩)
  have h0A : (0 : Fin k →₀ ℕ) ∉ sliceExps k d := fun h => ne_zero_of_mem_sliceExps h rfl
  have hsum : P.coeff 0 + ∑ a : sliceExps k d, P.coeff (a : Fin k →₀ ℕ) = 0 := by
    rw [← h1, eval_one_eq_sum_coeff, sum_coe_sort (sliceExps k d) fun a => P.coeff a,
      ← sum_insert (f := fun s => P.coeff s) h0A]
    exact (sum_subset hsupp fun s _ hs => notMem_support_iff.mp hs).symm
  ext b
  rw [coeff_sliceEnc]
  by_cases hb0 : b = 0
  · subst hb0
    have hne : ∀ a : sliceExps k d, (a : Fin k →₀ ℕ) ≠ 0 := fun a => ne_zero_of_mem_sliceExps a.2
    simp only [hne, ite_false, ite_true, zero_sub, mul_neg, mul_one, sum_neg_distrib, sliceDec]
    exact (eq_neg_of_add_eq_zero_left hsum).symm
  have h0 : (0 : Fin k →₀ ℕ) ≠ b := Ne.symm hb0
  simp only [h0, ite_false, sub_zero, mul_ite, mul_one, mul_zero, sliceDec]
  by_cases hb : b ∈ sliceExps k d
  · rw [sum_eq_single_of_mem ⟨b, hb⟩ (mem_univ _) fun a _ ha => ite_eq_right fun h => ha (Subtype.ext h),
      ite_eq_left rfl]
  · rw [sum_eq_zero fun (a : sliceExps k d) _ =>
      ite_eq_right fun (h : (a : Fin k →₀ ℕ) = b) => hb (h ▸ a.2)]
    refine (notMem_support_iff.mp fun hs => ?_).symm
    rcases mem_insert.mp (hsupp hs) with h | h
    · exact hb0 h
    · exact hb h

/-- `sliceEnc` is a bijection from `A_{k,d} → R` onto `V_{k,d}`. -/
theorem range_sliceEnc : Set.range (sliceEnc (R := R) (k := k) (d := d)) =
    {P | P.totalDegree ≤ d ∧ eval (fun _ => 1) P = 0} := by
  ext P
  constructor
  · rintro ⟨q, rfl⟩
    exact ⟨totalDegree_sliceEnc_le q, eval_one_sliceEnc q⟩
  · rintro ⟨hdeg, h1⟩
    exact ⟨sliceDec d P, sliceEnc_sliceDec hdeg h1⟩

/-- With `d ≥ 2`, the image of `sliceEnc` is the set of slices `∑_{r ≤ s} K_rs(1, y) Z_rs(1, y)`
with `deg K_rs ≤ d − 2`: the polynomials a verifier with `y_0 = 1` sees from quotients. -/
theorem range_sliceEnc_eq (hd : 2 ≤ d) : Set.range (sliceEnc (R := R) (k := k) (d := d)) =
    {P | ∃ K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R,
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) ∧ sliceOne R k (quotPart K) = P} := by
  rw [range_sliceEnc]
  ext P
  constructor
  · rintro ⟨hdeg, h1⟩
    exact ⟨sliceQuot P, fun r s _ => (totalDegree_sliceQuot_le P r s).trans
      (Nat.sub_le_sub_right hdeg 2), sliceOne_quotPart_sliceQuot h1⟩
  · rintro ⟨K, hK, rfl⟩
    exact ⟨totalDegree_sliceOne_quotPart_le hd hK, eval_one_sliceOne_quotPart K⟩

/-- Exactness. Over a finite ring with at least two elements, a map from `n` ring elements onto a
set containing `V_{k,d}` needs `n ≥ binom(k + d, d) − 1`, since `V_{k,d}` has
`|R|^{binom(k + d, d) − 1}` elements. -/
theorem card_sliceExps_le [Fintype R] [Nontrivial R] {n : ℕ}
    (g : (Fin n → R) → MvPolynomial (Fin k) R)
    (hg : ∀ P : MvPolynomial (Fin k) R, P.totalDegree ≤ d → eval (fun _ => 1) P = 0 →
      ∃ x, g x = P) :
    (k + d).choose d - 1 ≤ n := by
  classical
  choose h hh using fun q : sliceExps k d → R =>
    hg (sliceEnc q) (totalDegree_sliceEnc_le q) (eval_one_sliceEnc q)
  have hinj : Function.Injective h := fun q q' hq =>
    sliceEnc_injective (by rw [← hh q, ← hh q', hq])
  have hcard := Fintype.card_le_of_injective h hinj
  simp only [Fintype.card_fun, Fintype.card_coe, card_sliceExps, Fintype.card_fin] at hcard
  exact (pow_le_pow_iff_right₀ Fintype.one_lt_card).mp hcard

end ProtogaLattice.Algebra
