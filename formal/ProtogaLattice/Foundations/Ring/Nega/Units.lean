import ProtogaLattice.Foundations.Ring.Nega.Norm
import Mathlib.RingTheory.Polynomial.Cyclotomic.Factorization
import Mathlib.NumberTheory.LegendreSymbol.QuadraticReciprocity

/-!
# Short elements of `ℤ_q[X]/(X^N + 1)` are units when `X^N + 1` has two factors

Decision record: `paper/decisions/DR-022-field-ring.md`, "Units in `X^64 + 1`". Paper: Lemma 2
(Lyubashevsky–Seiler, lines 207–213) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`, at `d' = 2`.

Let `N = 2^{e+1}`, `n = N/2 = 2^e`, and `q` a prime with `q ≡ 1 (mod 4)` whose order modulo `2N`
is `n`. Lemma 2's premise `q ≡ 1 + 2d' (mod 4d')` at `d' = 2` is `q ≡ 5 (mod 8)`, which gives that
order for every `e ≥ 1`: `q^{2^k} = 1 + 2^{k+2} m` with `m` odd (`pow_two_pow_of_mod_eight`), so `q`
has order `2^e` modulo `2^{e+2}` (`orderOf_two_pow_of_mod_eight`).

* `q ≡ 1 (mod 4)` gives `r ∈ ℤ_q` with `r² = −1`, and then
  `X^N + 1 = (X^n − r)(X^n + r)` (`X_pow_add_one_eq_mul`).
* `X^N + 1` is the cyclotomic polynomial `Φ_{2N}` (`cyclotomic_two_pow_eq`). Each factor
  `X^n ∓ r` divides it and has degree `n`, the order of `q` modulo `2N`, so it is irreducible
  (`irreducible_X_pow_sub_C`, from Mathlib's `ZMod.irreducible_of_dvd_cyclotomic_of_natDegree`).
* If `y` is not a unit, a factor `X^n − μ` (`μ = ±r`) divides its representative
  (`exists_dvd_of_not_isUnit`). Then `y_i + μ y_{i+n} = 0` for every `i < n`
  (`add_mul_eq_zero_of_dvd`). Squaring gives `y_i² + y_{i+n}² ≡ 0 (mod q)`.
* If every centred coefficient is at most `B` with `2B² < q`, the integer `y_i² + y_{i+n}²` lies
  in `[0, q)`, so it is `0`, and `y = 0` (`negaIsUnit_of_infNorm_le`). `2B² < q` is
  `B < √(q/2)`, Lyubashevsky and Seiler's bound `q^{1/d'}/√d'` at `d' = 2`.

DR-022 takes this route in place of the general Lemma 2: for `d' = 2` each slice is a pair, and
`y_i² + y_{i+n}²` stands in for the determinant bound of a `d' × d'` negacyclic matrix.
-/

namespace ProtogaLattice.Math

open Polynomial Finset

/-- `Φ_{2^{f+1}} = X^{2^f} + 1`. -/
theorem cyclotomic_two_pow_eq {R : Type*} [CommRing R] (f : ℕ) :
    cyclotomic (2 ^ (f + 1)) R = X ^ 2 ^ f + 1 := by
  rw [cyclotomic_prime_pow_eq_geom_sum Nat.prime_two]
  simp [Finset.sum_range_succ, add_comm]

/-- `X^{2n} + 1 = (X^n − r)(X^n − (−r))` when `r² = −1`. -/
theorem X_pow_add_one_eq_mul {K : Type*} [CommRing K] {r : K} (hr : r ^ 2 = -1) (n : ℕ) :
    (X ^ (2 * n) + 1 : K[X]) = (X ^ n - C r) * (X ^ n - C (-r)) := by
  have h : C r ^ 2 = (-1 : K[X]) := by rw [← C_pow, hr, C_neg, C_1]
  rw [C_neg]
  linear_combination h

/-- `X^n − μ`, for `μ ∈ ℤ_q`, has `y_i + μ y_{i+n} = 0` for `i < n` whenever it divides a
polynomial `p` of degree below `2n`: `p = (A + μ B) + (X^n − μ) B` with `A`, `B` the lower and upper
halves of `p`. -/
theorem add_mul_eq_zero_of_dvd {K : Type*} [Field K] {n : ℕ} (hn : 0 < n) {μ : K} {p : K[X]}
    (hp : p.natDegree < 2 * n) (hdvd : (X ^ n - C μ) ∣ p) {i : ℕ} (hi : i < n) :
    p.coeff i + p.coeff (n + i) * μ = 0 := by
  set A : K[X] := ∑ j ∈ range n, C (p.coeff j) * X ^ j
  set B : K[X] := ∑ j ∈ range n, C (p.coeff (n + j)) * X ^ j
  have hp' : p = A + X ^ n * B := by
    conv_lhs => rw [as_sum_range' p (n + n) (by omega), sum_range_add]
    simp only [A, B, mul_sum, ← C_mul_X_pow_eq_monomial]
    congr 1
    exact sum_congr rfl fun j _ => by rw [pow_add]; ring
  have hlow : (X ^ n - C μ) ∣ A + C μ * B := by
    have h : A + C μ * B = p - (X ^ n - C μ) * B := by rw [hp']; ring
    rw [h]
    exact dvd_sub hdvd (dvd_mul_right _ _)
  have hdeg : ∀ g : ℕ → K, (∑ j ∈ range n, C (g j) * X ^ j).degree < (n : WithBot ℕ) := fun g =>
    (degree_sum_le _ _).trans_lt ((Finset.sup_lt_iff (WithBot.bot_lt_coe _)).mpr fun j hj =>
      (degree_C_mul_X_pow_le j _).trans_lt (by exact_mod_cast mem_range.mp hj))
  have hzero : A + C μ * B = 0 := by
    refine eq_zero_of_dvd_of_degree_lt hlow ?_
    rw [degree_X_pow_sub_C hn]
    refine (degree_add_le _ _).trans_lt (max_lt (hdeg _) ?_)
    rw [show C μ * B = ∑ j ∈ range n, C (μ * p.coeff (n + j)) * X ^ j by
      simp only [B, mul_sum, C_mul, mul_assoc]]
    exact hdeg _
  have h := congrArg (fun g => g.coeff i) hzero
  simp only [A, B, coeff_add, coeff_C_mul, finsetSum_coeff, coeff_X_pow, mul_ite, mul_one,
    mul_zero, coeff_zero] at h
  rw [sum_ite_eq, sum_ite_eq] at h
  simp only [mem_range, hi, ite_true] at h
  linear_combination h

/-- For `q ≡ 5 (mod 8)`, `q^{2^k} = 1 + 2^{k+2} m` with `m` odd: squaring `1 + 2^{k+2} m` gives
`1 + 2^{k+3} (m + 2^{k+1} m²)`. -/
theorem pow_two_pow_of_mod_eight {q : ℕ} (hq : q % 8 = 5) (k : ℕ) :
    ∃ m, q ^ 2 ^ k = 1 + 2 ^ (k + 2) * (2 * m + 1) := by
  induction k with
  | zero => exact ⟨q / 8, by norm_num; omega⟩
  | succ k ih =>
    obtain ⟨m, hm⟩ := ih
    refine ⟨m + 2 ^ k * (2 * m + 1) ^ 2, ?_⟩
    rw [pow_succ, pow_mul, hm]
    ring

/-- For `q ≡ 5 (mod 8)` and `e ≥ 1`, `q` has order `2^e` modulo `2^{e+2}`: `q^{2^e} ≡ 1` and
`q^{2^{e−1}} ≡ 1 + 2^{e+1}`. -/
theorem orderOf_two_pow_of_mod_eight {q e : ℕ} (hq : q % 8 = 5) (he : 1 ≤ e) :
    orderOf (q : ZMod (2 ^ (e + 2))) = 2 ^ e := by
  obtain ⟨n, rfl⟩ : ∃ n, e = n + 1 := ⟨e - 1, by omega⟩
  apply orderOf_eq_prime_pow
  · obtain ⟨m, hm⟩ := pow_two_pow_of_mod_eight hq n
    rw [← Nat.cast_pow, hm, Nat.cast_add, Nat.cast_one, add_eq_left, ZMod.natCast_eq_zero_iff,
      show n + 1 + 2 = n + 2 + 1 by ring, pow_succ]
    intro h
    have := Nat.dvd_of_mul_dvd_mul_left (by positivity) h
    omega
  · obtain ⟨m, hm⟩ := pow_two_pow_of_mod_eight hq (n + 1)
    rw [← Nat.cast_pow, hm, Nat.cast_add, Nat.cast_mul, ZMod.natCast_self, zero_mul, add_zero,
      Nat.cast_one]

variable {q : ℕ} [Fact q.Prime]

/-- With `q ≡ 1 (mod 4)` of order `2^e` modulo `2^{e+2}`, each `X^{2^e} − μ` with `μ² = −1` is
irreducible over `ℤ_q`: it divides `Φ_{2^{e+2}} = X^{2^{e+1}} + 1` and has degree the order of `q`.
-/
theorem irreducible_X_pow_sub_C {e : ℕ} (hq4 : q % 4 = 1)
    (hord : orderOf (q : ZMod (2 ^ (e + 2))) = 2 ^ e) {μ : ZMod q} (hμ : μ ^ 2 = -1) :
    Irreducible (X ^ 2 ^ e - C μ : (ZMod q)[X]) := by
  have hpn : ¬q ∣ 2 ^ (e + 2) := fun h => by
    have h2 := Nat.le_of_dvd two_pos ((Fact.out : q.Prime).dvd_of_dvd_pow h)
    have := (Fact.out : q.Prime).two_le
    omega
  refine ZMod.irreducible_of_dvd_cyclotomic_of_natDegree hpn ?_ ?_
  · rw [cyclotomic_two_pow_eq, show 2 ^ (e + 1) = 2 * 2 ^ e by ring,
      X_pow_add_one_eq_mul hμ]
    exact dvd_mul_right _ _
  · rw [natDegree_X_pow_sub_C, ← orderOf_units, ZMod.coe_unitOfCoprime, hord]

/-- A square root of `−1` in `ℤ_q` for `q ≡ 1 (mod 4)`. -/
theorem exists_sq_eq_neg_one (hq4 : q % 4 = 1) : ∃ r : ZMod q, r ^ 2 = -1 := by
  obtain ⟨r, hr⟩ := (ZMod.exists_sq_eq_neg_one_iff (p := q)).mpr (by omega)
  exact ⟨r, by rw [sq, hr]⟩

variable {e : ℕ}

/-- A non-unit of `ℤ_q[X]/(X^{2^{e+1}} + 1)` has a representative divisible by `X^{2^e} − μ`
for some `μ` with `μ² = −1`. -/
theorem Nega.exists_dvd_of_not_isUnit (hq4 : q % 4 = 1)
    (hord : orderOf (q : ZMod (2 ^ (e + 2))) = 2 ^ e) {y : NegaQ q (2 ^ (e + 1))}
    (hy : ¬IsUnit y) : ∃ μ : ZMod q, μ ^ 2 = -1 ∧
      (X ^ 2 ^ e - C μ) ∣ AdjoinRoot.modByMonicHom (Nega.monic (ZMod q) (2 ^ (e + 1))) y := by
  obtain ⟨r, hr⟩ := exists_sq_eq_neg_one hq4
  have hr' : (-r) ^ 2 = -1 := by rw [neg_sq, hr]
  set yh := AdjoinRoot.modByMonicHom (Nega.monic (ZMod q) (2 ^ (e + 1))) y
  by_contra hcon
  push Not at hcon
  apply hy
  have hcop : IsCoprime yh (X ^ 2 ^ (e + 1) + 1) := by
    rw [show 2 ^ (e + 1) = 2 * 2 ^ e by ring, X_pow_add_one_eq_mul hr]
    exact IsCoprime.mul_right
      ((irreducible_X_pow_sub_C hq4 hord hr).coprime_iff_not_dvd.mpr (hcon r hr)).symm
      ((irreducible_X_pow_sub_C hq4 hord hr').coprime_iff_not_dvd.mpr (hcon (-r) hr')).symm
  obtain ⟨a, b, hab⟩ := hcop
  have hmk := congrArg (AdjoinRoot.mk (X ^ 2 ^ (e + 1) + 1 : (ZMod q)[X])) hab
  rw [map_add, map_mul, map_mul, AdjoinRoot.mk_self, mul_zero, add_zero, map_one,
    AdjoinRoot.mk_leftInverse (Nega.monic (ZMod q) (2 ^ (e + 1))) y] at hmk
  exact IsUnit.of_mul_eq_one _ (by rw [mul_comm]; exact hmk)

/-- Integers `a, b` with `|a|, |b| ≤ B`, `2B² < q` and `a + μ b ≡ 0 (mod q)` for some `μ² = −1`
are both `0`: `a² + b² ≡ 0`, and `0 ≤ a² + b² < q`. -/
theorem eq_zero_of_add_mul_eq_zero {μ : ZMod q} (hμ : μ ^ 2 = -1) {B : ℕ} (hB : 2 * B ^ 2 < q)
    {a b : ℤ} (ha : a.natAbs ≤ B) (hb : b.natAbs ≤ B) (h : (a : ZMod q) + b * μ = 0) :
    a = 0 ∧ b = 0 := by
  have hsq : ((a ^ 2 + b ^ 2 : ℤ) : ZMod q) = 0 := by
    have ha' : (a : ZMod q) = -(b * μ) := eq_neg_of_add_eq_zero_left h
    push_cast
    rw [ha']
    linear_combination (b : ZMod q) ^ 2 * hμ
  rw [ZMod.intCast_zmod_eq_zero_iff_dvd] at hsq
  have ha2 : a ^ 2 ≤ (B : ℤ) ^ 2 := by
    rw [← Int.natAbs_sq]
    exact_mod_cast Nat.pow_le_pow_left ha 2
  have hb2 : b ^ 2 ≤ (B : ℤ) ^ 2 := by
    rw [← Int.natAbs_sq]
    exact_mod_cast Nat.pow_le_pow_left hb 2
  have hlt : a ^ 2 + b ^ 2 < q := by
    have : (2 * B ^ 2 : ℤ) < q := by exact_mod_cast hB
    linarith
  have h0 : a ^ 2 + b ^ 2 = 0 :=
    Int.eq_zero_of_dvd_of_nonneg_of_lt (by positivity) hlt hsq
  constructor <;> nlinarith [sq_nonneg a, sq_nonneg b]

/-- Lemma 2 at `d' = 2`: for `q ≡ 1 (mod 4)` of order `2^e` modulo `2^{e+2}`, every nonzero
`y ∈ ℤ_q[X]/(X^{2^{e+1}} + 1)` with `‖y‖_∞ ≤ B` and `2B² < q` is a unit. -/
theorem negaIsUnit_of_infNorm_le (hq4 : q % 4 = 1)
    (hord : orderOf (q : ZMod (2 ^ (e + 2))) = 2 ^ e) {B : ℕ} (hB : 2 * B ^ 2 < q)
    {y : NegaQ q (2 ^ (e + 1))} (hy0 : y ≠ 0) (hy : negaInfNorm y ≤ B) : IsUnit y := by
  have : Fact (1 < q) := ⟨(Fact.out : q.Prime).one_lt⟩
  by_contra hunit
  obtain ⟨μ, hμ, hdvd⟩ := Nega.exists_dvd_of_not_isUnit hq4 hord hunit
  set n := 2 ^ e
  have hn : 0 < n := by positivity
  have hN : 2 ^ (e + 1) = 2 * n := by rw [pow_succ]; ring
  set yh := AdjoinRoot.modByMonicHom (Nega.monic (ZMod q) (2 ^ (e + 1))) y
  have hdeg : yh.natDegree < 2 * n := hN ▸ Nega.natDegree_modByMonicHom_lt y
  have hcoef : ∀ k : Fin (2 ^ (e + 1)), Nega.cf (ZMod q) _ y k = yh.coeff k := Nega.cf_apply y
  have hpair : ∀ i < n, yh.coeff i = 0 ∧ yh.coeff (n + i) = 0 := fun i hi => by
    have hb : ∀ k : Fin (2 ^ (e + 1)), (yh.coeff k).valMinAbs.natAbs ≤ B := fun k => by
      rw [← hcoef]
      exact negaInfNorm_le_iff.mp hy k
    have h := add_mul_eq_zero_of_dvd hn hdeg hdvd hi
    rw [← ZMod.coe_valMinAbs (yh.coeff i), ← ZMod.coe_valMinAbs (yh.coeff (n + i))] at h
    obtain ⟨h1, h2⟩ := eq_zero_of_add_mul_eq_zero hμ hB (hb ⟨i, by omega⟩) (hb ⟨n + i, by omega⟩) h
    exact ⟨ZMod.valMinAbs_eq_zero _ |>.mp h1, ZMod.valMinAbs_eq_zero _ |>.mp h2⟩
  apply hy0
  apply (Nega.cf (ZMod q) _).injective
  rw [map_zero]
  funext k
  rw [hcoef, Pi.zero_apply]
  rcases lt_or_ge (k : ℕ) n with hk | hk
  · exact (hpair k hk).1
  · have := (hpair ((k : ℕ) - n) (by have := k.isLt; omega)).2
    rwa [Nat.add_sub_cancel' hk] at this

end ProtogaLattice.Math
