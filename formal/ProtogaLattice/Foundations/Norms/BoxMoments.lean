import ProtogaLattice.Foundations.Norms.Spectral

/-!
# Directional averages and spectral moments of the quinary box
-/

namespace ProtogaLattice.Math

open Finset

noncomputable section

/-- Complex geometric sum over `Fin M` of `exp (-2π i k m / M)`: equals `M` if `M ∣ k` else `0`. -/
private theorem geom_sum_root_int (M : ℕ) (hM : 0 < M) (k : ℤ) :
    (∑ m : Fin M, Complex.exp (-(↑(2 * Real.pi * (k : ℝ) * (m.val : ℝ) / M) * Complex.I))) =
      if (M : ℤ) ∣ k then (M : ℂ) else 0 := by
  let ζ : ℂ := Complex.exp (-(↑(2 * Real.pi * (k : ℝ) / M) * Complex.I))
  have hterm : ∀ m : Fin M,
      Complex.exp (-(↑(2 * Real.pi * (k : ℝ) * (m.val : ℝ) / M) * Complex.I)) = ζ ^ m.val := by
    intro m
    unfold ζ
    rw [← Complex.exp_nat_mul]
    congr 1
    push_cast
    ring
  simp_rw [hterm]
  split_ifs with hdiv
  · obtain ⟨q, rfl⟩ := hdiv
    have hζ1 : ζ = 1 := by
      unfold ζ
      have hMne : (M : ℂ) ≠ 0 := by exact_mod_cast hM.ne'
      have hang : -(↑(2 * Real.pi * (((M : ℤ) * q : ℤ) : ℝ) / M) * Complex.I) =
          ((-q : ℤ) : ℂ) * (2 * ↑Real.pi * Complex.I) := by
        push_cast
        field_simp
      rw [hang, Complex.exp_int_mul_two_pi_mul_I]
    simp [hζ1]
  · have hζne : ζ ≠ 1 := by
      intro h1
      rw [Complex.exp_eq_one_iff] at h1
      obtain ⟨q, hq⟩ := h1
      have him := congrArg Complex.im hq
      have hmul : (-(↑(2 * Real.pi * (k : ℝ) / M) * Complex.I)).im =
          -(2 * Real.pi * (k : ℝ) / M) := by
        simp [Complex.mul_im]
      have hmul2 : ((q : ℂ) * (2 * ↑Real.pi * Complex.I)).im = (q : ℝ) * (2 * Real.pi) := by
        simp [Complex.mul_im]
      rw [hmul, hmul2] at him
      have hpi : (2 * Real.pi) ≠ 0 := by positivity
      have hMne : (M : ℝ) ≠ 0 := by positivity
      have hk_div : -(k : ℝ) / (M : ℝ) = (q : ℝ) := by
        apply mul_right_cancel₀ hpi
        have : -(2 * Real.pi * (k : ℝ) / (M : ℝ)) = (-(k : ℝ) / (M : ℝ)) * (2 * Real.pi) := by ring
        linarith
      have hk : (k : ℝ) = (M : ℝ) * (-(q : ℝ)) := by
        have h1 : -(k : ℝ) = (q : ℝ) * (M : ℝ) := (div_eq_iff hMne).mp hk_div
        linarith
      have hki : k = (M : ℤ) * (-q) := by exact_mod_cast hk
      exact hdiv ⟨-q, hki⟩
    have hζM : ζ ^ M = 1 := by
      unfold ζ
      rw [← Complex.exp_nat_mul]
      have hMne : (M : ℂ) ≠ 0 := by exact_mod_cast hM.ne'
      have hang : (M : ℂ) * -(↑(2 * Real.pi * (k : ℝ) / M) * Complex.I) =
          ((-k : ℤ) : ℂ) * (2 * ↑Real.pi * Complex.I) := by
        push_cast
        field_simp
      rw [hang, Complex.exp_int_mul_two_pi_mul_I]
    apply mul_right_cancel₀ (sub_ne_zero.mpr hζne)
    rw [Fin.sum_univ_eq_sum_range, geom_sum_mul, hζM, sub_self, zero_mul]

/-- Exact average of `(Re (e^{-i π m / M} z))^(2n)` over `m : Fin M`. -/
theorem avg_re_pow_even (M : ℕ) (hM : 0 < M) (z : ℂ) (n : ℕ) :
    (1 / (M : ℝ)) * ∑ m : Fin M,
        ((Complex.exp (-(↑(Real.pi * (m.val : ℝ) / M) * Complex.I)) * z).re) ^ (2 * n) =
      (Nat.choose (2 * n) n : ℝ) / (4 : ℝ) ^ n * ‖z‖ ^ (2 * n) +
      ((1 / (4 : ℂ) ^ n) * ∑ t ∈ (range (2 * n + 1)).filter (fun t => t ≠ n ∧ (M : ℤ) ∣ ((t : ℤ) - n)),
        (Nat.choose (2 * n) t : ℂ) * z ^ t * (starRingEnd ℂ z) ^ (2 * n - t)).re := by
  have hMne : (M : ℂ) ≠ 0 := by exact_mod_cast hM.ne'
  have hre : ∀ w : ℂ, Complex.ofReal (w.re ^ (2 * n)) = (1 / (4 : ℂ) ^ n) * (w + starRingEnd ℂ w) ^ (2 * n) := by
    intro w
    have h2 : (2 * w.re : ℂ) = w + starRingEnd ℂ w := by
      rw [Complex.add_conj]; norm_num
    calc
      Complex.ofReal (w.re ^ (2 * n)) = (w.re : ℂ) ^ (2 * n) := Complex.ofReal_pow w.re (2 * n)
      _ = (1 / (4 : ℂ) ^ n) * ((2 : ℂ) * w.re) ^ (2 * n) := by
        rw [mul_pow, show (2 : ℂ) ^ (2 * n) = (4 : ℂ) ^ n by rw [pow_mul]; norm_num]
        field_simp
      _ = (1 / (4 : ℂ) ^ n) * (w + starRingEnd ℂ w) ^ (2 * n) := by rw [h2]
  have hsum_c :
      (((1 / (M : ℝ)) * ∑ m : Fin M,
        ((Complex.exp (-(↑(Real.pi * (m.val : ℝ) / M) * Complex.I)) * z).re) ^ (2 * n) : ℝ) : ℂ) =
      (1 / (4 : ℂ) ^ n) * ∑ t ∈ range (2 * n + 1),
        (Nat.choose (2 * n) t : ℂ) * z ^ t * (starRingEnd ℂ z) ^ (2 * n - t) *
        (if (M : ℤ) ∣ ((t : ℤ) - n) then (1 : ℂ) else 0) := by
    rw [Complex.ofReal_mul, Complex.ofReal_div, Complex.ofReal_one, Complex.ofReal_natCast,
      Complex.ofReal_sum]
    simp_rw [hre]
    rw [← mul_sum, mul_left_comm]
    congr 1
    have hexp : ∀ m : Fin M,
        (Complex.exp (-(↑(Real.pi * (m.val : ℝ) / M) * Complex.I)) * z +
          starRingEnd ℂ (Complex.exp (-(↑(Real.pi * (m.val : ℝ) / M) * Complex.I)) * z)) ^ (2 * n) =
        ∑ t ∈ range (2 * n + 1), (Nat.choose (2 * n) t : ℂ) * z ^ t * (starRingEnd ℂ z) ^ (2 * n - t) *
          Complex.exp (-(↑(2 * Real.pi * (((t : ℤ) - n : ℤ) : ℝ) * (m.val : ℝ) / M) * Complex.I)) := by
      intro m
      rw [add_pow]
      refine sum_congr rfl fun t ht => ?_
      have htle : t ≤ 2 * n := Nat.lt_succ_iff.mp (mem_range.mp ht)
      have hconj : starRingEnd ℂ (Complex.exp (-(↑(Real.pi * (m.val : ℝ) / M) * Complex.I))) =
          Complex.exp (↑(Real.pi * (m.val : ℝ) / M) * Complex.I) := by
        rw [← Complex.exp_conj]
        congr 1
        simp
      rw [map_mul, hconj, mul_pow, mul_pow, ← Complex.exp_nat_mul, ← Complex.exp_nat_mul]
      have hmul_e :
          Complex.exp ((t : ℂ) * -(↑(Real.pi * (m.val : ℝ) / M) * Complex.I)) *
          Complex.exp (((2 * n - t : ℕ) : ℂ) * (↑(Real.pi * (m.val : ℝ) / M) * Complex.I)) =
          Complex.exp (-(↑(2 * Real.pi * (((t : ℤ) - n : ℤ) : ℝ) * (m.val : ℝ) / M) * Complex.I)) := by
        rw [← Complex.exp_add]
        congr 1
        have hcast : ((2 * n - t : ℕ) : ℂ) = 2 * (n : ℂ) - (t : ℂ) := by
          rw [Nat.cast_sub htle]; push_cast; rfl
        rw [hcast]
        push_cast
        ring
      calc
        Complex.exp ((t : ℂ) * -(↑(Real.pi * (m.val : ℝ) / M) * Complex.I)) * z ^ t *
          (Complex.exp (((2 * n - t : ℕ) : ℂ) * (↑(Real.pi * (m.val : ℝ) / M) * Complex.I)) *
            (starRingEnd ℂ z) ^ (2 * n - t)) * (Nat.choose (2 * n) t : ℂ)
            = (Nat.choose (2 * n) t : ℂ) * z ^ t * (starRingEnd ℂ z) ^ (2 * n - t) *
              (Complex.exp ((t : ℂ) * -(↑(Real.pi * (m.val : ℝ) / M) * Complex.I)) *
                Complex.exp (((2 * n - t : ℕ) : ℂ) * (↑(Real.pi * (m.val : ℝ) / M) * Complex.I))) := by ring
        _ = _ := by rw [hmul_e]
    simp_rw [hexp]
    rw [sum_comm, mul_sum]
    refine sum_congr rfl fun t _ => ?_
    rw [← mul_sum, mul_left_comm]
    have hg := geom_sum_root_int M hM ((t : ℤ) - n)
    rw [hg]
    by_cases hdiv : (M : ℤ) ∣ ((t : ℤ) - n)
    · simp only [hdiv, ↓reduceIte, mul_one]
      rw [mul_assoc, one_div_mul_cancel hMne, mul_one]
    · simp only [hdiv, ↓reduceIte, mul_zero]
  have hre_eq := congrArg Complex.re hsum_c
  rw [Complex.ofReal_re] at hre_eq
  rw [hre_eq]
  have hn_mem : n ∈ range (2 * n + 1) := mem_range.mpr (by omega)
  rw [← add_sum_erase _ _ hn_mem, mul_add, Complex.add_re]
  congr 1
  · have hdiv0 : (M : ℤ) ∣ ((n : ℤ) - n) := by simp
    simp only [hdiv0, ↓reduceIte, mul_one, show 2 * n - n = n by omega]
    have hzz : z ^ n * (starRingEnd ℂ z) ^ n = ((‖z‖ ^ (2 * n) : ℝ) : ℂ) := by
      rw [← mul_pow, mul_comm z, Complex.conj_mul', pow_mul, ← Complex.ofReal_pow,
        ← Complex.ofReal_pow, ← pow_mul]
    rw [mul_assoc, hzz]
    have hreal : (1 / (4 : ℂ) ^ n) * ((Nat.choose (2 * n) n : ℂ) * ((‖z‖ ^ (2 * n) : ℝ) : ℂ)) =
        (((Nat.choose (2 * n) n : ℝ) / (4 : ℝ) ^ n * ‖z‖ ^ (2 * n) : ℝ) : ℂ) := by
      push_cast; ring
    rw [hreal, Complex.ofReal_re]
  · congr 2
    have hfilt : (∑ x ∈ (range (2 * n + 1)).erase n,
        (Nat.choose (2 * n) x : ℂ) * z ^ x * (starRingEnd ℂ z) ^ (2 * n - x) *
          if (M : ℤ) ∣ ((x : ℤ) - n) then (1 : ℂ) else 0) =
        ∑ x ∈ (range (2 * n + 1)).erase n,
          if (M : ℤ) ∣ ((x : ℤ) - n) then
            (Nat.choose (2 * n) x : ℂ) * z ^ x * (starRingEnd ℂ z) ^ (2 * n - x)
          else 0 :=
      sum_congr rfl fun x _ => by split_ifs <;> simp
    rw [hfilt, ← sum_filter]
    refine sum_congr ?_ fun _ _ => rfl
    ext t
    simp only [mem_filter, mem_erase, mem_range]
    tauto

/-- Exact identity for `n < M`: no aliasing harmonics exist! -/
theorem avg_re_pow_even_lt {M : ℕ} (hM : 0 < M) (z : ℂ) {n : ℕ} (hn : n < M) :
    (1 / (M : ℝ)) * ∑ m : Fin M,
        ((Complex.exp (-(↑(Real.pi * (m.val : ℝ) / M) * Complex.I)) * z).re) ^ (2 * n) =
      (Nat.choose (2 * n) n : ℝ) / (4 : ℝ) ^ n * ‖z‖ ^ (2 * n) := by
  rw [avg_re_pow_even M hM z n]
  have hempty : ((range (2 * n + 1)).filter (fun t => t ≠ n ∧ (M : ℤ) ∣ ((t : ℤ) - n))) = ∅ := by
    rw [filter_eq_empty_iff]
    intro t ht ⟨hne, k, hk⟩
    have htle : t ≤ 2 * n := Nat.lt_succ_iff.mp (mem_range.mp ht)
    have hlt1 : -((M : ℤ)) < (t : ℤ) - n := by omega
    have hlt2 : (t : ℤ) - n < (M : ℤ) := by omega
    rw [hk] at hlt1 hlt2
    have hk0 : k = 0 := by nlinarith
    subst hk0
    omega
  simp [hempty]

open Nat

/-- The centered coefficients `d_h - 2 ∈ [-2, 2]` of a base-5 digit vector. -/
def boxCoeffs (d : Fin 64 → Fin 5) : Fin 64 → ℤ := fun h => ((d h : ℕ) : ℤ) - 2

theorem boxCoeffs_abs_le (d : Fin 64 → Fin 5) (h : Fin 64) : |boxCoeffs d h| ≤ 2 := by
  have := (d h).isLt
  rw [boxCoeffs, abs_le]
  omega

/-- `∑_{x ∈ {-2, …, 2}} x^i`. -/
def digitMoment (i : ℕ) : ℝ := ∑ x : Fin 5, ((x.val : ℝ) - 2) ^ i

theorem digitMoment_eq (i : ℕ) :
    digitMoment i = (-2) ^ i + (-1) ^ i + 0 ^ i + 1 + 2 ^ i := by
  simp only [digitMoment, Fin.sum_univ_five]
  norm_num

theorem digitMoment_odd (t : ℕ) : digitMoment (2 * t + 1) = 0 := by
  rw [digitMoment_eq, Odd.neg_pow ⟨t, rfl⟩, Odd.neg_pow ⟨t, rfl⟩]
  simp

theorem digitMoment_even_nonneg (t : ℕ) : 0 ≤ digitMoment (2 * t) :=
  sum_nonneg fun x _ => by rw [pow_mul]; positivity

private theorem factorial_mul_digit_nat (t : ℕ) (ht : 1 ≤ t) :
    t ! * (2 * 4 ^ t + 2) ≤ 5 * (2 * t)! := by
  induction t, ht using Nat.le_induction with
  | base => decide
  | succ t ht ih =>
    have h1 : (2 * (t + 1))! = (2 * t + 2) * ((2 * t + 1) * (2 * t)!) := by
      rw [show 2 * (t + 1) = 2 * t + 1 + 1 by ring, Nat.factorial_succ, Nat.factorial_succ]
    have h4 : 4 * (t + 1) ≤ (2 * t + 2) * (2 * t + 1) := by nlinarith
    have h5 : 2 * 4 ^ (t + 1) + 2 ≤ 4 * (2 * 4 ^ t + 2) := by rw [pow_succ]; omega
    rw [h1, Nat.factorial_succ]
    calc (t + 1) * t ! * (2 * 4 ^ (t + 1) + 2)
        ≤ (t + 1) * t ! * (4 * (2 * 4 ^ t + 2)) := Nat.mul_le_mul_left _ h5
      _ = 4 * (t + 1) * (t ! * (2 * 4 ^ t + 2)) := by ring
      _ ≤ 4 * (t + 1) * (5 * (2 * t)!) := Nat.mul_le_mul_left _ ih
      _ ≤ (2 * t + 2) * (2 * t + 1) * (5 * (2 * t)!) := Nat.mul_le_mul_right _ h4
      _ = 5 * ((2 * t + 2) * ((2 * t + 1) * (2 * t)!)) := by ring

/-- Digit moments are dominated by the Gaussian moments of variance `2`:
`∑_x x^(2t) / 5 ≤ (2t)! / t!`. -/
theorem factorial_mul_digitMoment_le (t : ℕ) :
    (t ! : ℝ) * digitMoment (2 * t) ≤ 5 * ((2 * t)! : ℝ) := by
  rcases Nat.eq_zero_or_pos t with rfl | ht
  · rw [digitMoment_eq]; norm_num
  · have hpow : ((-2 : ℝ)) ^ (2 * t) = 4 ^ t := by rw [pow_mul]; norm_num
    have hpow1 : ((-1 : ℝ)) ^ (2 * t) = 1 := by rw [pow_mul]; norm_num
    have hpow2 : ((2 : ℝ)) ^ (2 * t) = 4 ^ t := by rw [pow_mul]; norm_num
    have h0 : ((0 : ℝ)) ^ (2 * t) = 0 := zero_pow (by omega)
    rw [digitMoment_eq, hpow, hpow1, hpow2, h0]
    have h := factorial_mul_digit_nat t ht
    have h' : (t ! : ℝ) * (2 * 4 ^ t + 2) ≤ 5 * ((2 * t)! : ℝ) := by exact_mod_cast h
    linarith

/-- `∑_{d ∈ {0, …, 4}^n} (∑_j a_j (d_j - 2))^m`. -/
def boxMoment (n : ℕ) (a : Fin n → ℝ) (m : ℕ) : ℝ :=
  ∑ d : Fin n → Fin 5, (∑ j, a j * (((d j).val : ℝ) - 2)) ^ m

theorem boxMoment_even_nonneg (n : ℕ) (a : Fin n → ℝ) (r : ℕ) : 0 ≤ boxMoment n a (2 * r) :=
  sum_nonneg fun d _ => by rw [pow_mul]; positivity

private theorem sum_sum_add_pow {α β : Type*} [Fintype α] [Fintype β] (u : α → ℝ) (y : β → ℝ)
    (m : ℕ) :
    ∑ x, ∑ f, (u x + y f) ^ m =
      ∑ i ∈ range (m + 1), (m.choose i : ℝ) * (∑ x, u x ^ i) * ∑ f, y f ^ (m - i) := by
  simp_rw [add_pow]
  calc ∑ x, ∑ f, ∑ i ∈ range (m + 1), u x ^ i * y f ^ (m - i) * (m.choose i : ℝ)
      = ∑ x, ∑ i ∈ range (m + 1), ∑ f, u x ^ i * y f ^ (m - i) * (m.choose i : ℝ) :=
        sum_congr rfl fun x _ => sum_comm
    _ = ∑ i ∈ range (m + 1), ∑ x, ∑ f, u x ^ i * y f ^ (m - i) * (m.choose i : ℝ) := sum_comm
    _ = _ := sum_congr rfl fun i _ => by
        rw [mul_assoc, sum_mul_sum, mul_sum]
        refine sum_congr rfl fun x _ => ?_
        rw [mul_sum]
        exact sum_congr rfl fun f _ => by ring

/-- Peeling the first coordinate: a binomial convolution with the digit moments. -/
theorem boxMoment_succ (n : ℕ) (a : Fin (n + 1) → ℝ) (m : ℕ) :
    boxMoment (n + 1) a m = ∑ i ∈ range (m + 1),
      (m.choose i : ℝ) * (a 0 ^ i * digitMoment i) * boxMoment n (Fin.tail a) (m - i) := by
  unfold boxMoment
  have h : ∀ g : (Fin (n + 1) → Fin 5) → ℝ,
      ∑ d, g d = ∑ x : Fin 5, ∑ f : Fin n → Fin 5, g (Fin.cons x f) := fun g => by
    rw [← Fintype.sum_prod_type' (f := fun x f => g (Fin.cons x f))]
    exact (Fintype.sum_equiv (Fin.consEquiv fun _ : Fin (n + 1) => Fin 5)
      (fun p : Fin 5 × (Fin n → Fin 5) => g (Fin.cons p.1 p.2)) g fun _ => rfl).symm
  have hinner : ∀ (x : Fin 5) (f : Fin n → Fin 5),
      ∑ j, a j * ((((Fin.cons x f : Fin (n + 1) → Fin 5) j).val : ℝ) - 2) =
        a 0 * ((x.val : ℝ) - 2) + ∑ j : Fin n, Fin.tail a j * (((f j).val : ℝ) - 2) :=
    fun x f => by
      rw [Fin.sum_univ_succ]
      simp only [Fin.cons_zero, Fin.cons_succ, Fin.tail]
  rw [h]
  simp_rw [hinner]
  rw [sum_sum_add_pow (fun x : Fin 5 => a 0 * ((x.val : ℝ) - 2))
    (fun f : Fin n → Fin 5 => ∑ j, Fin.tail a j * (((f j).val : ℝ) - 2)) m]
  refine sum_congr rfl fun i _ => ?_
  simp only [mul_pow, ← mul_sum, digitMoment]

private theorem sum_range_even (f : ℕ → ℝ) (hodd : ∀ t, f (2 * t + 1) = 0) (r : ℕ) :
    ∑ i ∈ range (2 * r + 1), f i = ∑ t ∈ range (r + 1), f (2 * t) := by
  induction r with
  | zero => simp
  | succ r ih =>
    rw [show 2 * (r + 1) + 1 = 2 * r + 1 + 1 + 1 by ring, sum_range_succ, sum_range_succ, ih,
      hodd, add_zero, sum_range_succ _ (r + 1)]
    rfl

/-- Sharp sub-Gaussian even moments of a weighted sum of independent uniform `[-2, 2]` digits:
`E (∑_j a_j c_j)^(2r) ≤ (2r)! / r! · (∑_j a_j^2)^r`. -/
theorem factorial_mul_boxMoment_le : ∀ (n : ℕ) (a : Fin n → ℝ) (r : ℕ),
    (r ! : ℝ) * boxMoment n a (2 * r) ≤ 5 ^ n * ((2 * r)! : ℝ) * (∑ j, a j ^ 2) ^ r
  | 0, a, r => by
    rcases Nat.eq_zero_or_pos r with rfl | hr
    · simp [boxMoment]
    · have h0 : (0 : ℝ) ^ (2 * r) = 0 := zero_pow (by omega)
      have h1 : (0 : ℝ) ^ r = 0 := zero_pow (by omega)
      simp [boxMoment, h0, h1]
  | n + 1, a, r => by
    have hodd : ∀ t, (r ! : ℝ) * (((2 * r).choose (2 * t + 1) : ℝ) *
        (a 0 ^ (2 * t + 1) * digitMoment (2 * t + 1)) *
        boxMoment n (Fin.tail a) (2 * r - (2 * t + 1))) = 0 := fun t => by
      rw [digitMoment_odd]; ring
    rw [boxMoment_succ, mul_sum,
      sum_range_even (fun i => (r ! : ℝ) * (((2 * r).choose i : ℝ) *
        (a 0 ^ i * digitMoment i) * boxMoment n (Fin.tail a) (2 * r - i))) hodd r,
      Fin.sum_univ_succ, add_pow, mul_sum]
    refine sum_le_sum fun t ht => ?_
    have htr : t ≤ r := Nat.lt_succ_iff.mp (mem_range.mp ht)
    have hsub : 2 * r - 2 * t = 2 * (r - t) := by omega
    have hC1 : ((2 * r).choose (2 * t) : ℝ) * ((2 * t)! : ℝ) * ((2 * (r - t))! : ℝ) =
        ((2 * r)! : ℝ) := by
      have h := Nat.choose_mul_factorial_mul_factorial (show 2 * t ≤ 2 * r by omega)
      rw [hsub] at h
      exact_mod_cast h
    have hC2 : (r.choose t : ℝ) * (t ! : ℝ) * ((r - t)! : ℝ) = (r ! : ℝ) := by
      exact_mod_cast Nat.choose_mul_factorial_mul_factorial htr
    have hd := factorial_mul_digitMoment_le t
    have hb := factorial_mul_boxMoment_le n (Fin.tail a) (r - t)
    have hbn := boxMoment_even_nonneg n (Fin.tail a) (r - t)
    have hp : (0 : ℝ) < (t ! : ℝ) * ((r - t)! : ℝ) := by positivity
    have ha : (0 : ℝ) ≤ a 0 ^ (2 * t) := by rw [pow_mul]; positivity
    have hprod := mul_le_mul hd hb (by positivity) (by positivity)
    have hK : (0 : ℝ) ≤ (r ! : ℝ) * ((2 * r).choose (2 * t) : ℝ) * a 0 ^ (2 * t) := by positivity
    have hmul := mul_le_mul_of_nonneg_left hprod hK
    refine le_of_mul_le_mul_right ?_ hp
    rw [hsub]
    simp only [Fin.tail] at hmul hb ⊢
    calc (r ! : ℝ) * (((2 * r).choose (2 * t) : ℝ) * (a 0 ^ (2 * t) * digitMoment (2 * t)) *
          boxMoment n (fun i => a i.succ) (2 * (r - t))) * ((t ! : ℝ) * ((r - t)! : ℝ))
        = (r ! : ℝ) * ((2 * r).choose (2 * t) : ℝ) * a 0 ^ (2 * t) *
          ((t ! : ℝ) * digitMoment (2 * t) *
            (((r - t)! : ℝ) * boxMoment n (fun i => a i.succ) (2 * (r - t)))) := by ring
      _ ≤ _ := hmul
      _ = _ := by
        linear_combination
          (5 ^ (n + 1) * a 0 ^ (2 * t) * (∑ i : Fin n, a i.succ ^ 2) ^ (r - t) * (r ! : ℝ)) * hC1 -
          (5 ^ (n + 1) * a 0 ^ (2 * t) * (∑ i : Fin n, a i.succ ^ 2) ^ (r - t) *
            ((2 * r)! : ℝ)) * hC2

private theorem spectral_root_norm (k : Fin 32) : ‖spectral_root k‖ = 1 := by
  rw [spectral_root, Complex.norm_exp_ofReal_mul_I]

private theorem spectral_root_pow_64 (k : Fin 32) : spectral_root k ^ 64 = -1 := by
  have hang : ((64 : ℕ) : ℂ) * (↑(Real.pi * (2 * (k.val : ℝ) + 1) / 64) * Complex.I) =
      ↑Real.pi * Complex.I + ((k.val : ℕ) : ℂ) * (2 * ↑Real.pi * Complex.I) := by
    push_cast
    ring
  rw [spectral_root, ← Complex.exp_nat_mul, hang, Complex.exp_add, Complex.exp_pi_mul_I,
    Complex.exp_nat_mul_two_pi_mul_I, mul_one]

private theorem sum_spectral_root_sq_pow (k : Fin 32) :
    ∑ j : Fin 64, (spectral_root k ^ 2) ^ j.val = 0 := by
  have h64 : (spectral_root k ^ 2) ^ 64 = 1 := by
    rw [← pow_mul, mul_comm, pow_mul, spectral_root_pow_64]
    norm_num
  have hne : spectral_root k ^ 2 - 1 ≠ 0 := by
    intro h
    have h1 : spectral_root k ^ 2 = 1 := sub_eq_zero.mp h
    have h2 : (spectral_root k ^ 2) ^ 32 = -1 := by
      rw [← pow_mul]
      exact spectral_root_pow_64 k
    rw [h1, one_pow] at h2
    norm_num at h2
  apply mul_right_cancel₀ hne
  rw [Fin.sum_univ_eq_sum_range (fun j => (spectral_root k ^ 2) ^ j) 64, geom_sum_mul, h64,
    sub_self, zero_mul]

private theorem re_sq_eq (u : ℂ) : u.re ^ 2 = (Complex.normSq u + (u ^ 2).re) / 2 := by
  rw [Complex.normSq_apply, pow_two u, Complex.mul_re]
  ring

/-- The 64 real parts `Re (w ρ_k^j)` of a rotated odd 128th root have squares summing to
`32 ‖w‖^2`. -/
theorem sum_sq_re_rot_spectral_root (k : Fin 32) (w : ℂ) :
    ∑ j : Fin 64, ((w * spectral_root k ^ j.val).re) ^ 2 = 32 * Complex.normSq w := by
  have hnorm : ∀ j : Fin 64, Complex.normSq (w * spectral_root k ^ j.val) = Complex.normSq w :=
    fun j => by
      rw [map_mul, map_pow, Complex.normSq_eq_norm_sq (spectral_root k), spectral_root_norm]
      norm_num
  have hsq : ∀ j : Fin 64, (w * spectral_root k ^ j.val) ^ 2 =
      w ^ 2 * (spectral_root k ^ 2) ^ j.val := fun j => by
    rw [mul_pow, ← pow_mul, ← pow_mul, mul_comm j.val 2]
  simp_rw [re_sq_eq, hnorm, hsq]
  rw [← sum_div, sum_add_distrib, ← Complex.re_sum, ← mul_sum, sum_spectral_root_sq_pow,
    mul_zero, Complex.zero_re, add_zero, sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  push_cast
  ring

/-- The real part of a rotated spectral evaluation as a weighted digit sum. -/
theorem re_rot_spectral_exact_boxCoeffs (d : Fin 64 → Fin 5) (k : Fin 32) (w : ℂ) :
    (w * spectral_exact (boxCoeffs d) k).re =
      ∑ j : Fin 64, (w * spectral_root k ^ j.val).re * (((d j).val : ℝ) - 2) := by
  rw [spectral_exact, mul_sum, Complex.re_sum]
  refine sum_congr rfl fun j _ => ?_
  have hcast : ((boxCoeffs d j : ℤ) : ℂ) = (((((d j).val : ℝ) - 2 : ℝ)) : ℂ) := by
    simp [boxCoeffs]
  rw [hcast, show w * (((((d j).val : ℝ) - 2 : ℝ) : ℂ) * spectral_root k ^ j.val) =
    ((((d j).val : ℝ) - 2 : ℝ) : ℂ) * (w * spectral_root k ^ j.val) by ring,
    Complex.re_ofReal_mul, mul_comm]

/-- Complex sub-Gaussian moments of the spectral evaluation of a uniform `[-2, 2]^64` vector:
`E ‖c(ζ_k)‖^(2r) ≤ r! · 128^r`. -/
theorem sum_norm_spectral_exact_pow_le (k : Fin 32) (r : ℕ) :
    ∑ d : Fin 64 → Fin 5, ‖spectral_exact (boxCoeffs d) k‖ ^ (2 * r) ≤
      5 ^ 64 * (r ! : ℝ) * 128 ^ r := by
  set w : Fin (r + 1) → ℂ := fun m =>
    Complex.exp (-(↑(Real.pi * (m.val : ℝ) / ((r + 1 : ℕ) : ℝ)) * Complex.I)) with hw
  have hMne : (((r + 1 : ℕ) : ℝ)) ≠ 0 := by positivity
  have hwnorm : ∀ m, Complex.normSq (w m) = 1 := fun m => by
    rw [Complex.normSq_eq_norm_sq, hw]
    simp only
    rw [← neg_mul, ← Complex.ofReal_neg, Complex.norm_exp_ofReal_mul_I]
    norm_num
  have havg : ∀ d : Fin 64 → Fin 5,
      ∑ m : Fin (r + 1), ((w m * spectral_exact (boxCoeffs d) k).re) ^ (2 * r) =
        ((r + 1 : ℕ) : ℝ) * (((2 * r).choose r : ℝ) / 4 ^ r *
          ‖spectral_exact (boxCoeffs d) k‖ ^ (2 * r)) := fun d => by
    rw [← avg_re_pow_even_lt (Nat.succ_pos r) (spectral_exact (boxCoeffs d) k)
      (Nat.lt_succ_self r), ← mul_assoc, mul_one_div_cancel hMne, one_mul]
  have hmom : ∀ m : Fin (r + 1),
      (r ! : ℝ) * ∑ d : Fin 64 → Fin 5,
        ((w m * spectral_exact (boxCoeffs d) k).re) ^ (2 * r) ≤
        5 ^ 64 * ((2 * r)! : ℝ) * 32 ^ r := fun m => by
    have h := factorial_mul_boxMoment_le 64 (fun j => (w m * spectral_root k ^ j.val).re) r
    rw [sum_sq_re_rot_spectral_root k (w m), hwnorm m, mul_one] at h
    simp_rw [re_rot_spectral_exact_boxCoeffs]
    exact h
  have hsum : (r ! : ℝ) * ∑ m : Fin (r + 1), ∑ d : Fin 64 → Fin 5,
      ((w m * spectral_exact (boxCoeffs d) k).re) ^ (2 * r) ≤
      ((r + 1 : ℕ) : ℝ) * (5 ^ 64 * ((2 * r)! : ℝ) * 32 ^ r) := by
    rw [mul_sum]
    calc ∑ m : Fin (r + 1), (r ! : ℝ) * ∑ d : Fin 64 → Fin 5,
          ((w m * spectral_exact (boxCoeffs d) k).re) ^ (2 * r)
        ≤ ∑ _m : Fin (r + 1), (5 ^ 64 * ((2 * r)! : ℝ) * 32 ^ r) :=
          sum_le_sum fun m _ => hmom m
      _ = _ := by rw [sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [sum_comm] at hsum
  simp_rw [havg] at hsum
  rw [← mul_sum, ← mul_sum] at hsum
  have hC : ((2 * r).choose r : ℝ) * (r ! : ℝ) * (r ! : ℝ) = ((2 * r)! : ℝ) := by
    have h := Nat.choose_mul_factorial_mul_factorial (show r ≤ 2 * r by omega)
    rw [show 2 * r - r = r by omega] at h
    exact_mod_cast h
  have hCpos : (0 : ℝ) < ((2 * r).choose r : ℝ) := by
    exact_mod_cast Nat.choose_pos (show r ≤ 2 * r by omega)
  have hFpos : (0 : ℝ) < (r ! : ℝ) := by exact_mod_cast Nat.factorial_pos r
  have hMpos : (0 : ℝ) < ((r + 1 : ℕ) : ℝ) := by positivity
  have h128 : (128 : ℝ) ^ r = 4 ^ r * 32 ^ r := by rw [← mul_pow]; norm_num
  rw [← hC] at hsum
  rw [h128]
  have hpos : (0 : ℝ) < (r ! : ℝ) * ((r + 1 : ℕ) : ℝ) * ((2 * r).choose r : ℝ) / 4 ^ r := by
    positivity
  refine le_of_mul_le_mul_left ?_ hpos
  calc (r ! : ℝ) * ((r + 1 : ℕ) : ℝ) * ((2 * r).choose r : ℝ) / 4 ^ r *
        ∑ d : Fin 64 → Fin 5, ‖spectral_exact (boxCoeffs d) k‖ ^ (2 * r)
      = (r ! : ℝ) * (((r + 1 : ℕ) : ℝ) * (((2 * r).choose r : ℝ) / 4 ^ r *
          ∑ d : Fin 64 → Fin 5, ‖spectral_exact (boxCoeffs d) k‖ ^ (2 * r))) := by ring
    _ ≤ ((r + 1 : ℕ) : ℝ) *
          (5 ^ 64 * (((2 * r).choose r : ℝ) * (r ! : ℝ) * (r ! : ℝ)) * 32 ^ r) := hsum
    _ = (r ! : ℝ) * ((r + 1 : ℕ) : ℝ) * ((2 * r).choose r : ℝ) / 4 ^ r *
          (5 ^ 64 * (r ! : ℝ) * (4 ^ r * 32 ^ r)) := by
        field_simp

open Classical in
/-- The digit vectors whose centered coefficients have spectral norm at most `τ` at all 32 odd
128th roots. -/
def boxSpectralAccept (τ : ℝ) : Finset (Fin 64 → Fin 5) :=
  univ.filter fun d => ∀ k : Fin 32, ‖spectral_exact (boxCoeffs d) k‖ ≤ τ

theorem mem_boxSpectralAccept {τ : ℝ} {d : Fin 64 → Fin 5} :
    d ∈ boxSpectralAccept τ ↔ ∀ k : Fin 32, ‖spectral_exact (boxCoeffs d) k‖ ≤ τ := by
  simp [boxSpectralAccept]

theorem card_box_digits : Fintype.card (Fin 64 → Fin 5) = 5 ^ 64 := by
  rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_fin]

/-- Markov's inequality and a union bound over the 32 roots: the rejected digit vectors number at
most `32 · 5^64 · r! · 128^r / τ^(2r)`. -/
theorem box_spectral_reject_card_mul_le (τ : ℝ) (hτ : 0 ≤ τ) (r : ℕ) :
    ((5 : ℝ) ^ 64 - (boxSpectralAccept τ).card) * τ ^ (2 * r) ≤
      32 * (5 ^ 64 * (r ! : ℝ) * 128 ^ r) := by
  classical
  obtain ⟨rej, hrej⟩ : ∃ rej : Finset (Fin 64 → Fin 5), rej = univ.filter fun d =>
      ¬ ∀ k : Fin 32, ‖spectral_exact (boxCoeffs d) k‖ ≤ τ := ⟨_, rfl⟩
  have hmem : ∀ d ∈ rej, ∃ k : Fin 32, τ < ‖spectral_exact (boxCoeffs d) k‖ := fun d hd => by
    rw [hrej, mem_filter] at hd
    simpa only [not_forall, not_le] using hd.2
  have hadd : (boxSpectralAccept τ).card + rej.card = Fintype.card (Fin 64 → Fin 5) := by
    rw [hrej, ← Finset.card_univ, boxSpectralAccept]
    exact Finset.card_filter_add_card_filter_not _
  have hcompl : (5 : ℝ) ^ 64 - (boxSpectralAccept τ).card = (rej.card : ℝ) := by
    have h : (((boxSpectralAccept τ).card + rej.card : ℕ) : ℝ) = ((5 ^ 64 : ℕ) : ℝ) := by
      rw [hadd, card_box_digits]
    rw [Nat.cast_add, Nat.cast_pow] at h
    have h5 : ((5 : ℕ) : ℝ) = 5 := by norm_num
    rw [h5] at h
    linarith
  have hpoint : ∀ d ∈ rej, τ ^ (2 * r) ≤
      ∑ k : Fin 32, ‖spectral_exact (boxCoeffs d) k‖ ^ (2 * r) := fun d hd => by
    obtain ⟨k, hk⟩ := hmem d hd
    exact (pow_le_pow_left₀ hτ hk.le _).trans
      (single_le_sum (f := fun k => ‖spectral_exact (boxCoeffs d) k‖ ^ (2 * r))
        (fun _ _ => by positivity) (mem_univ k))
  rw [hcompl]
  calc (rej.card : ℝ) * τ ^ (2 * r) = ∑ _d ∈ rej, τ ^ (2 * r) := by
        rw [sum_const, nsmul_eq_mul]
    _ ≤ ∑ d ∈ rej, ∑ k : Fin 32, ‖spectral_exact (boxCoeffs d) k‖ ^ (2 * r) :=
        sum_le_sum hpoint
    _ ≤ ∑ d, ∑ k : Fin 32, ‖spectral_exact (boxCoeffs d) k‖ ^ (2 * r) :=
        sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ =>
          sum_nonneg fun _ _ => by positivity
    _ = ∑ k : Fin 32, ∑ d, ‖spectral_exact (boxCoeffs d) k‖ ^ (2 * r) := sum_comm
    _ ≤ ∑ _k : Fin 32, (5 ^ 64 * (r ! : ℝ) * 128 ^ r) :=
        sum_le_sum fun k _ => sum_norm_spectral_exact_pow_le k r
    _ = 32 * (5 ^ 64 * (r ! : ℝ) * 128 ^ r) := by
        rw [sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        norm_num

attribute [irreducible] boxSpectralAccept

end

end ProtogaLattice.Math
