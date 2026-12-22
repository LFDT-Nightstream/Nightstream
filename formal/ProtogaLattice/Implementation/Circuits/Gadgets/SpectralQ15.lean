import ProtogaLattice.Foundations.Norms.WholeWitnessL2
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactSampler

/-!
# Q15 spectral bounds and the ternary slack circuit
-/

namespace ProtogaLattice.Exec.Circuit

open Finset ProtogaLattice.Math

local notation "Q" => Params.v1Modulus

/-- `round(2^15 * cos(π * m / 64))` for `m ∈ Fin 128`. -/
def cosQ15 (m : Fin 128) : ℤ :=
  (#[
     32768,  32729,  32610,  32413,  32138,  31786,  31357,  30853,
     30274,  29622,  28899,  28106,  27246,  26320,  25330,  24279,
     23170,  22006,  20788,  19520,  18205,  16846,  15447,  14010,
     12540,  11039,   9512,   7962,   6393,   4808,   3212,   1608,
         0,  -1608,  -3212,  -4808,  -6393,  -7962,  -9512, -11039,
    -12540, -14010, -15447, -16846, -18205, -19520, -20788, -22006,
    -23170, -24279, -25330, -26320, -27246, -28106, -28899, -29622,
    -30274, -30853, -31357, -31786, -32138, -32413, -32610, -32729,
    -32768, -32729, -32610, -32413, -32138, -31786, -31357, -30853,
    -30274, -29622, -28899, -28106, -27246, -26320, -25330, -24279,
    -23170, -22006, -20788, -19520, -18205, -16846, -15447, -14010,
    -12540, -11039,  -9512,  -7962,  -6393,  -4808,  -3212,  -1608,
         0,   1608,   3212,   4808,   6393,   7962,   9512,  11039,
     12540,  14010,  15447,  16846,  18205,  19520,  20788,  22006,
     23170,  24279,  25330,  26320,  27246,  28106,  28899,  29622,
     30274,  30853,  31357,  31786,  32138,  32413,  32610,  32729
  ] : Array ℤ)[m.val]'m.isLt

/-- `round(2^15 * sin(π * m / 64))` as `cosQ15((m + 96) % 128)`. -/
def sinQ15 (m : Fin 128) : ℤ :=
  cosQ15 ⟨(m.val + 96) % 128, Nat.mod_lt _ (by decide)⟩

private theorem cosQ15_near_cosQ30 :
    ∀ m : Fin 128, 2 * |cosQ15 m * 2 ^ 15 - cosQ30 m| + 1 ≤ 2 ^ 15 := by
  decide +kernel

private theorem cosQ15_abs_le : ∀ m : Fin 128, |cosQ15 m| ≤ 2 ^ 15 := by
  decide +kernel

private theorem sinQ15_abs_le (m : Fin 128) : |sinQ15 m| ≤ 2 ^ 15 :=
  cosQ15_abs_le _

/-- Every entry of `cosQ15` and `sinQ15` lies within `1 / (2 * 2^15)` of the exact real cosine
    and sine at `π * m / 64`. -/
theorem cosQ15_table_accurate (m : Fin 128) :
    |(cosQ15 m : ℝ) / 2 ^ 15 - Real.cos (Real.pi * m.val / 64)| ≤ 1 / (2 * 2 ^ 15) ∧
    |(sinQ15 m : ℝ) / 2 ^ 15 - Real.sin (Real.pi * m.val / 64)| ≤ 1 / (2 * 2 ^ 15) := by
  have hbound : ∀ t : Fin 128,
      |(cosQ15 t : ℝ) / 2 ^ 15 - (cosQ30 t : ℝ) / 2 ^ 30| ≤
        (2 ^ 15 - 1 : ℝ) / (2 * 2 ^ 30) := fun t => by
    have h1 : 2 * |(cosQ15 t : ℝ) * 2 ^ 15 - (cosQ30 t : ℝ)| + 1 ≤ (2 ^ 15 : ℝ) := by
      exact_mod_cast cosQ15_near_cosQ30 t
    have h2 : (cosQ15 t : ℝ) / 2 ^ 15 - (cosQ30 t : ℝ) / 2 ^ 30 =
        ((cosQ15 t : ℝ) * 2 ^ 15 - (cosQ30 t : ℝ)) / 2 ^ 30 := by ring
    have h3 : |(cosQ15 t : ℝ) * 2 ^ 15 - (cosQ30 t : ℝ)| ≤ (32767 : ℝ) / 2 := by
      norm_num at h1; linarith
    have h4 : |(cosQ15 t : ℝ) * 2 ^ 15 - (cosQ30 t : ℝ)| / 2 ^ 30 ≤
        ((32767 : ℝ) / 2) / 2 ^ 30 :=
      div_le_div_of_nonneg_right h3 (by positivity)
    rw [h2, abs_div, abs_of_pos (by positivity : (0 : ℝ) < 2 ^ 30)]
    have h5 : ((32767 : ℝ) / 2) / 2 ^ 30 = (2 ^ 15 - 1 : ℝ) / (2 * 2 ^ 30) := by norm_num
    linarith
  have hcos : |(cosQ15 m : ℝ) / 2 ^ 15 - Real.cos (Real.pi * m.val / 64)| ≤ 1 / (2 * 2 ^ 15) := by
    have hq30 := (spectral_cos_q30_table_accurate m).1
    have htri := abs_sub_le ((cosQ15 m : ℝ) / 2 ^ 15) ((cosQ30 m : ℝ) / 2 ^ 30)
      (Real.cos (Real.pi * m.val / 64))
    have hbm := hbound m
    linarith
  refine ⟨hcos, ?_⟩
  have hq30s := (spectral_cos_q30_table_accurate m).2
  have htri := abs_sub_le ((sinQ15 m : ℝ) / 2 ^ 15) ((sinQ30 m : ℝ) / 2 ^ 30)
    (Real.sin (Real.pi * m.val / 64))
  have hbs := hbound ⟨(m.val + 96) % 128, Nat.mod_lt _ (by decide)⟩
  change |(sinQ15 m : ℝ) / 2 ^ 15 - (sinQ30 m : ℝ) / 2 ^ 30| ≤ (2 ^ 15 - 1 : ℝ) / (2 * 2 ^ 30) at hbs
  linarith

/-- Exact integer `Q1.15` real part at odd 128th root `k : Fin 32`. -/
def eval32ReQ15 (c : Fin 64 → ℤ) (k : Fin 32) : ℤ :=
  ∑ j : Fin 64, c j * cosQ15 (spectral_phase k j)

/-- Exact integer `Q1.15` imaginary part at odd 128th root `k : Fin 32`. -/
def eval32ImQ15 (c : Fin 64 → ℤ) (k : Fin 32) : ℤ :=
  ∑ j : Fin 64, c j * sinQ15 (spectral_phase k j)

/-- Exact integer `Q2.30` squared spectral norm `Re_k^2 + Im_k^2` at root `k : Fin 32`. -/
def eval32SqQ15 (c : Fin 64 → ℤ) (k : Fin 32) : ℤ :=
  eval32ReQ15 c k ^ 2 + eval32ImQ15 c k ^ 2

/-- Even/odd half sums in the 16-pair Q15 evaluator. -/
def pairedReAQ15 (c : Fin 64 → ℤ) (k : Fin 16) : ℤ :=
  ∑ t : Fin 32, c ⟨2 * t.val, by omega⟩ *
    cosQ15 (spectral_phase ⟨k.val, by omega⟩ ⟨2 * t.val, by omega⟩)

def pairedImAQ15 (c : Fin 64 → ℤ) (k : Fin 16) : ℤ :=
  ∑ t : Fin 32, c ⟨2 * t.val, by omega⟩ *
    sinQ15 (spectral_phase ⟨k.val, by omega⟩ ⟨2 * t.val, by omega⟩)

def pairedReBQ15 (c : Fin 64 → ℤ) (k : Fin 16) : ℤ :=
  ∑ t : Fin 32, c ⟨2 * t.val + 1, by omega⟩ *
    cosQ15 (spectral_phase ⟨k.val, by omega⟩ ⟨2 * t.val + 1, by omega⟩)

def pairedImBQ15 (c : Fin 64 → ℤ) (k : Fin 16) : ℤ :=
  ∑ t : Fin 32, c ⟨2 * t.val + 1, by omega⟩ *
    sinQ15 (spectral_phase ⟨k.val, by omega⟩ ⟨2 * t.val + 1, by omega⟩)

/-- 16-pair Q15 score `S_k + 2 |R_k| = max(|ĉ_k|^2, |ĉ_{31-k}|^2)`. -/
def pairedScoreOrigQ15 (c : Fin 64 → ℤ) (k : Fin 16) : ℤ :=
  (pairedReAQ15 c k ^ 2 + pairedImAQ15 c k ^ 2 + pairedReBQ15 c k ^ 2 + pairedImBQ15 c k ^ 2) +
    2 * |pairedReAQ15 c k * pairedReBQ15 c k + pairedImAQ15 c k * pairedImBQ15 c k|

private def evenOddEquiv64Q15 : Fin 32 ⊕ Fin 32 ≃ Fin 64 where
  toFun
    | Sum.inl t => ⟨2 * t.val, by omega⟩
    | Sum.inr t => ⟨2 * t.val + 1, by omega⟩
  invFun j :=
    if j.val % 2 = 0 then Sum.inl ⟨j.val / 2, by omega⟩
    else Sum.inr ⟨j.val / 2, by omega⟩
  left_inv x := by
    cases x with
    | inl t => simp
    | inr t =>
      have h2 : (2 * t.val + 1) / 2 = t.val := by omega
      simp [h2]
  right_inv j := by
    by_cases h : j.val % 2 = 0
    · ext; simp [h]; omega
    · ext; simp [h]; omega

private theorem sum_fin64_even_odd_q15 (f : Fin 64 → ℤ) :
    (∑ j : Fin 64, f j) =
      (∑ t : Fin 32, f ⟨2 * t.val, by omega⟩) +
      (∑ t : Fin 32, f ⟨2 * t.val + 1, by omega⟩) := by
  rw [← Fintype.sum_equiv evenOddEquiv64Q15 _ f (fun _ => rfl), Fintype.sum_sum_type]
  rfl

private theorem cosQ15_sinQ15_pair_symm :
    ∀ (k : Fin 16) (t : Fin 32),
      cosQ15 (spectral_phase ⟨31 - k.val, by omega⟩ ⟨2 * t.val, by omega⟩) =
        cosQ15 (spectral_phase ⟨k.val, by omega⟩ ⟨2 * t.val, by omega⟩) ∧
      sinQ15 (spectral_phase ⟨31 - k.val, by omega⟩ ⟨2 * t.val, by omega⟩) =
        -sinQ15 (spectral_phase ⟨k.val, by omega⟩ ⟨2 * t.val, by omega⟩) ∧
      cosQ15 (spectral_phase ⟨31 - k.val, by omega⟩ ⟨2 * t.val + 1, by omega⟩) =
        -cosQ15 (spectral_phase ⟨k.val, by omega⟩ ⟨2 * t.val + 1, by omega⟩) ∧
      sinQ15 (spectral_phase ⟨31 - k.val, by omega⟩ ⟨2 * t.val + 1, by omega⟩) =
        sinQ15 (spectral_phase ⟨k.val, by omega⟩ ⟨2 * t.val + 1, by omega⟩) := by
  have htab : ∀ m : Fin 128,
      cosQ15 ⟨(128 - m.val) % 128, by omega⟩ = cosQ15 m ∧
      sinQ15 ⟨(128 - m.val) % 128, by omega⟩ = -sinQ15 m ∧
      cosQ15 ⟨(192 - m.val) % 128, by omega⟩ = -cosQ15 m ∧
      sinQ15 ⟨(192 - m.val) % 128, by omega⟩ = sinQ15 m := by decide +kernel
  intro k t
  have hk64 : (2 * (31 - k.val) + 1) + (2 * k.val + 1) = 64 := by omega
  have he : spectral_phase ⟨31 - k.val, by omega⟩ ⟨2 * t.val, by omega⟩ =
      ⟨(128 - (spectral_phase ⟨k.val, by omega⟩ ⟨2 * t.val, by omega⟩).val) % 128, by omega⟩ := by
    ext; dsimp [spectral_phase]
    have hsum : (2 * (31 - k.val) + 1) * (2 * t.val) + (2 * k.val + 1) * (2 * t.val) =
        128 * t.val := by
      rw [← add_mul, hk64]; ring
    omega
  have ho : spectral_phase ⟨31 - k.val, by omega⟩ ⟨2 * t.val + 1, by omega⟩ =
      ⟨(192 - (spectral_phase ⟨k.val, by omega⟩ ⟨2 * t.val + 1, by omega⟩).val) % 128, by omega⟩ := by
    ext; dsimp [spectral_phase]
    have hsum : (2 * (31 - k.val) + 1) * (2 * t.val + 1) + (2 * k.val + 1) * (2 * t.val + 1) =
        128 * t.val + 64 := by
      rw [← add_mul, hk64]; ring
    omega
  rw [he, ho]
  exact ⟨(htab _).1, (htab _).2.1, (htab _).2.2.1, (htab _).2.2.2⟩

/-- Exact equivalence between the 16-pair Q15 score and the maximum of the paired 32-root Q15
    squared norms at `k` and `31 - k`. -/
theorem paired16_q15_eq_max_eval32 (c : Fin 64 → ℤ) (k : Fin 16) :
    pairedScoreOrigQ15 c k =
      max (eval32SqQ15 c ⟨k.val, by omega⟩) (eval32SqQ15 c ⟨31 - k.val, by omega⟩) := by
  have h1 : eval32ReQ15 c ⟨k.val, by omega⟩ = pairedReAQ15 c k + pairedReBQ15 c k :=
    sum_fin64_even_odd_q15 _
  have h2 : eval32ImQ15 c ⟨k.val, by omega⟩ = pairedImAQ15 c k + pairedImBQ15 c k :=
    sum_fin64_even_odd_q15 _
  have h3 : eval32ReQ15 c ⟨31 - k.val, by omega⟩ = pairedReAQ15 c k - pairedReBQ15 c k := by
    unfold eval32ReQ15 pairedReAQ15 pairedReBQ15
    rw [sum_fin64_even_odd_q15, sub_eq_add_neg, ← Finset.sum_neg_distrib]
    congr 1
    · refine Finset.sum_congr rfl fun t _ => ?_; rw [(cosQ15_sinQ15_pair_symm k t).1]
    · refine Finset.sum_congr rfl fun t _ => ?_; rw [(cosQ15_sinQ15_pair_symm k t).2.2.1, mul_neg]
  have h4 : eval32ImQ15 c ⟨31 - k.val, by omega⟩ = -pairedImAQ15 c k + pairedImBQ15 c k := by
    unfold eval32ImQ15 pairedImAQ15 pairedImBQ15
    rw [sum_fin64_even_odd_q15, ← Finset.sum_neg_distrib]
    congr 1
    · refine Finset.sum_congr rfl fun t _ => ?_; rw [(cosQ15_sinQ15_pair_symm k t).2.1, mul_neg]
    · refine Finset.sum_congr rfl fun t _ => ?_; rw [(cosQ15_sinQ15_pair_symm k t).2.2.2]
  unfold pairedScoreOrigQ15 eval32SqQ15
  rw [h1, h2, h3, h4]
  set s := pairedReAQ15 c k ^ 2 + pairedImAQ15 c k ^ 2 + pairedReBQ15 c k ^ 2 + pairedImBQ15 c k ^ 2
  set d := pairedReAQ15 c k * pairedReBQ15 c k + pairedImAQ15 c k * pairedImBQ15 c k
  have hs1 : (pairedReAQ15 c k + pairedReBQ15 c k) ^ 2 + (pairedImAQ15 c k + pairedImBQ15 c k) ^ 2 =
      s + 2 * d := by ring
  have hs2 : (pairedReAQ15 c k - pairedReBQ15 c k) ^ 2 + (-pairedImAQ15 c k + pairedImBQ15 c k) ^ 2 =
      s - 2 * d := by ring
  rw [hs1, hs2]
  rcases le_total 0 d with hd | hd
  · rw [abs_of_nonneg hd, max_eq_left (by omega)]
  · rw [abs_of_nonpos hd, max_eq_right (by omega)]; ring

noncomputable section

/-- Complex Q15 approximate evaluation at odd 128th root `k : Fin 32`. -/
def spectral_approx_q15 (c : Fin 64 → ℤ) (k : Fin 32) : ℂ :=
  ∑ j : Fin 64, (c j : ℂ) *
    (⟨(cosQ15 (spectral_phase k j) : ℝ) / 2 ^ 15,
      (sinQ15 (spectral_phase k j) : ℝ) / 2 ^ 15⟩ : ℂ)

private theorem root_pow_phase_q15 (k : Fin 32) (j : Fin 64) :
    spectral_root k ^ j.val =
      Complex.exp (↑(Real.pi * (spectral_phase k j).val / 64 : ℝ) * Complex.I) := by
  let t := (2 * k.val + 1) * j.val
  have ht : ((spectral_phase k j).val : ℝ) + 128 * ↑(t / 128) =
      (2 * (k.val : ℝ) + 1) * j.val := by
    exact_mod_cast Nat.mod_add_div t 128
  have hangle : (j.val : ℝ) * (Real.pi * (2 * (k.val : ℝ) + 1) / 64) =
      Real.pi * (spectral_phase k j).val / 64 + ↑(t / 128) * (2 * Real.pi) := by
    linear_combination -Real.pi / 64 * ht
  rw [spectral_root, ← Complex.exp_nat_mul, ← Complex.ofReal_natCast,
    ← mul_assoc, ← Complex.ofReal_mul, hangle]
  apply Complex.ext
  · rw [Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_re, Real.cos_add_nat_mul_two_pi]
  · rw [Complex.exp_ofReal_mul_I_im, Complex.exp_ofReal_mul_I_im, Real.sin_add_nat_mul_two_pi]

private theorem complex_rounding_error_q15 (z : ℂ) {ε : ℝ} (hε : 0 ≤ ε)
    (hr : |z.re| ≤ ε) (hi : |z.im| ≤ ε) : ‖z‖ ≤ Real.sqrt 2 * ε := by
  rw [Complex.norm_def, Real.sqrt_le_iff, mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  refine ⟨by positivity, ?_⟩
  rw [Complex.normSq_apply, ← pow_two, ← pow_two, two_mul]
  exact add_le_add (sq_le_sq' (abs_le.mp hr).1 (abs_le.mp hr).2)
    (sq_le_sq' (abs_le.mp hi).1 (abs_le.mp hi).2)

/-- Worst-case complex approximation error of the Q15 spectral evaluator across `[-2, 2]^64`:
    bounded by `128 * √2 / 2^16 = 64 * √2 / 2^15 < 91 / 2^15`. -/
theorem q15_spectral_approximation (c : Fin 64 → ℤ) (hc : ∀ i, |c i| ≤ 2) (k : Fin 32) :
    ‖spectral_approx_q15 c k - spectral_exact c k‖ ≤ 128 * Real.sqrt 2 / (2 * 2 ^ 15) ∧
    ‖spectral_approx_q15 c k - spectral_exact c k‖ ≤ (91 : ℝ) / 2 ^ 15 := by
  have hb : ‖spectral_approx_q15 c k - spectral_exact c k‖ ≤ 128 * Real.sqrt 2 / (2 * 2 ^ 15) := by
    rw [spectral_approx_q15, spectral_exact, ← sum_sub_distrib]
    refine (norm_sum_le _ _).trans ?_
    calc
      _ ≤ ∑ _j : Fin 64, 2 * (Real.sqrt 2 * (1 / (2 * 2 ^ 15))) := by
        apply sum_le_sum
        intro j _
        rw [← mul_sub, norm_mul, Complex.norm_intCast, root_pow_phase_q15]
        apply mul_le_mul _ _ (norm_nonneg _) (by norm_num)
        · exact_mod_cast hc j
        · apply complex_rounding_error_q15 _ (by positivity)
          · rw [Complex.sub_re, Complex.exp_ofReal_mul_I_re]
            exact (cosQ15_table_accurate (spectral_phase k j)).1
          · rw [Complex.sub_im, Complex.exp_ofReal_mul_I_im]
            exact (cosQ15_table_accurate (spectral_phase k j)).2
      _ = _ := by simp [nsmul_eq_mul]; ring
  refine ⟨hb, hb.trans ?_⟩
  have hsq : (64 * Real.sqrt 2) ^ 2 ≤ (91 : ℝ) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    norm_num
  have h64 : 64 * Real.sqrt 2 ≤ 91 := by
    nlinarith [Real.sqrt_nonneg 2]
  have hdiv : 128 * Real.sqrt 2 / (2 * 2 ^ 15) = (64 * Real.sqrt 2) / 2 ^ 15 := by ring
  rw [hdiv]
  exact div_le_div_of_nonneg_right h64 (by positivity)

private theorem approx_q15_norm_sq_eq (c : Fin 64 → ℤ) (k : Fin 32) :
    ‖spectral_approx_q15 c k‖ ^ 2 = (eval32SqQ15 c k : ℝ) / (2 ^ 15 : ℝ) ^ 2 := by
  have hre : (spectral_approx_q15 c k).re = (eval32ReQ15 c k : ℝ) / 2 ^ 15 := by
    simp only [spectral_approx_q15, eval32ReQ15, Complex.re_sum, Complex.mul_re,
      Complex.intCast_re, Complex.intCast_im, zero_mul, sub_zero, Int.cast_sum, Int.cast_mul,
      Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have him : (spectral_approx_q15 c k).im = (eval32ImQ15 c k : ℝ) / 2 ^ 15 := by
    simp only [spectral_approx_q15, eval32ImQ15, Complex.im_sum, Complex.mul_im,
      Complex.intCast_re, Complex.intCast_im, zero_mul, add_zero, Int.cast_sum, Int.cast_mul,
      Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [Complex.sq_norm, Complex.normSq_apply, ← pow_two, ← pow_two, hre, him, eval32SqQ15]
  push_cast
  ring

end

/-- Conservative integer `Q2.30` squared threshold `(T * 2^15 - 91)^2` certifying exact complex
    spectral norm `‖c‖_op ≤ T` for any `c ∈ [-2, 2]^64`. -/
def q15ThresholdSq (T : ℕ) : ℕ :=
  (T * 2 ^ 15 - 91) ^ 2

/-- Any `c ∈ [-2, 2]^64` passing `eval32SqQ15 c k ≤ (T * 2^15 - 91)^2` at all 32 odd 128th roots
    deterministically satisfies exact real operator norm `‖spectral_exact c k‖ ≤ T`. -/
theorem q15_threshold_certified (T : ℕ) (hT : 1 ≤ T) (c : Fin 64 → ℤ) (hc : ∀ i, |c i| ≤ 2)
    (hsq : ∀ k : Fin 32, eval32SqQ15 c k ≤ (q15ThresholdSq T : ℤ)) (k : Fin 32) :
    ‖spectral_exact c k‖ ≤ (T : ℝ) := by
  have hsub_nat : 91 ≤ T * 2 ^ 15 := by omega
  have h1 : (eval32SqQ15 c k : ℝ) ≤ (((T * 2 ^ 15 - 91 : ℕ) : ℝ)) ^ 2 := by
    exact_mod_cast hsq k
  have hcast_sub : ((T * 2 ^ 15 - 91 : ℕ) : ℝ) = (T : ℝ) * 2 ^ 15 - 91 := by
    rw [Nat.cast_sub hsub_nat]; push_cast; ring
  rw [hcast_sub] at h1
  have h2 : ‖spectral_approx_q15 c k‖ ^ 2 ≤ ((T : ℝ) - (91 : ℝ) / 2 ^ 15) ^ 2 := by
    rw [approx_q15_norm_sq_eq]
    have hpos : (0 : ℝ) < (2 ^ 15 : ℝ) ^ 2 := by positivity
    rw [div_le_iff₀ hpos]
    have hr : ((T : ℝ) - (91 : ℝ) / 2 ^ 15) ^ 2 * (2 ^ 15 : ℝ) ^ 2 =
        ((T : ℝ) * 2 ^ 15 - 91) ^ 2 := by ring
    linarith
  have hnonneg : 0 ≤ (T : ℝ) - (91 : ℝ) / 2 ^ 15 := by
    have hT' : (1 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
    linarith
  have happrox : ‖spectral_approx_q15 c k‖ ≤ (T : ℝ) - (91 : ℝ) / 2 ^ 15 := by
    nlinarith [norm_nonneg (spectral_approx_q15 c k)]
  have herr := (q15_spectral_approximation c hc k).2
  have htri : ‖spectral_exact c k‖ ≤
      ‖spectral_approx_q15 c k‖ + ‖spectral_approx_q15 c k - spectral_exact c k‖ := by
    have h := norm_sub_le (spectral_approx_q15 c k) (spectral_approx_q15 c k - spectral_exact c k)
    simpa [sub_sub_cancel] using h
  linarith

/-- Honest margin of the integer check: any `c ∈ [-2, 2]^64` with exact spectral norm at most
    `T - 182 / 2^15` at root `k` passes `eval32SqQ15 c k ≤ (T * 2^15 - 91)^2`. -/
theorem q15_threshold_complete (T : ℕ) (hT : 1 ≤ T) (c : Fin 64 → ℤ) (hc : ∀ i, |c i| ≤ 2)
    (k : Fin 32) (h : ‖spectral_exact c k‖ ≤ (T : ℝ) - 182 / 2 ^ 15) :
    eval32SqQ15 c k ≤ (q15ThresholdSq T : ℤ) := by
  have hsub_nat : 91 ≤ T * 2 ^ 15 := by omega
  have herr := (q15_spectral_approximation c hc k).2
  have htri : ‖spectral_approx_q15 c k‖ ≤
      ‖spectral_exact c k‖ + ‖spectral_approx_q15 c k - spectral_exact c k‖ := by
    have h' := norm_add_le (spectral_exact c k) (spectral_approx_q15 c k - spectral_exact c k)
    rwa [add_sub_cancel] at h'
  have happrox : ‖spectral_approx_q15 c k‖ ≤ (T : ℝ) - 91 / 2 ^ 15 := by linarith
  have hsq : ‖spectral_approx_q15 c k‖ ^ 2 ≤ ((T : ℝ) - 91 / 2 ^ 15) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) happrox 2
  rw [approx_q15_norm_sq_eq, div_le_iff₀ (by positivity)] at hsq
  have hcast : ((q15ThresholdSq T : ℕ) : ℝ) = ((T : ℝ) * 2 ^ 15 - 91) ^ 2 := by
    rw [q15ThresholdSq, Nat.cast_pow, Nat.cast_sub hsub_nat]
    push_cast
    ring
  have hR : (eval32SqQ15 c k : ℝ) ≤ ((q15ThresholdSq T : ℕ) : ℝ) := by
    rw [hcast]
    have hr : ((T : ℝ) - 91 / 2 ^ 15) ^ 2 * (2 ^ 15 : ℝ) ^ 2 = ((T : ℝ) * 2 ^ 15 - 91) ^ 2 := by
      ring
    linarith
  exact_mod_cast hR

theorem eval32ReQ15_abs_le (c : Fin 64 → ℤ) (hc : ∀ i, |c i| ≤ 2) (k : Fin 32) :
    |eval32ReQ15 c k| ≤ 2 ^ 22 := by
  unfold eval32ReQ15
  calc
    |∑ j : Fin 64, c j * cosQ15 (spectral_phase k j)|
        ≤ ∑ j : Fin 64, |c j * cosQ15 (spectral_phase k j)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j : Fin 64, (2 * 2 ^ 15 : ℤ) := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [abs_mul]
        exact mul_le_mul (hc j) (cosQ15_abs_le _) (abs_nonneg _) (by norm_num)
    _ = 2 ^ 22 := by simp

theorem eval32ImQ15_abs_le (c : Fin 64 → ℤ) (hc : ∀ i, |c i| ≤ 2) (k : Fin 32) :
    |eval32ImQ15 c k| ≤ 2 ^ 22 := by
  unfold eval32ImQ15
  calc
    |∑ j : Fin 64, c j * sinQ15 (spectral_phase k j)|
        ≤ ∑ j : Fin 64, |c j * sinQ15 (spectral_phase k j)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j : Fin 64, (2 * 2 ^ 15 : ℤ) := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [abs_mul]
        exact mul_le_mul (hc j) (sinQ15_abs_le _) (abs_nonneg _) (by norm_num)
    _ = 2 ^ 22 := by simp

/-- Every `c ∈ [-2, 2]^64` satisfies `0 ≤ eval32SqQ15 c k ≤ 2^45 ≪ q = 2^64 - 59`. -/
theorem eval32SqQ15_bounds (c : Fin 64 → ℤ) (hc : ∀ i, |c i| ≤ 2) (k : Fin 32) :
    0 ≤ eval32SqQ15 c k ∧ eval32SqQ15 c k ≤ 2 ^ 45 := by
  unfold eval32SqQ15
  have hr := eval32ReQ15_abs_le c hc k
  have hi := eval32ImQ15_abs_le c hc k
  have hr2 : eval32ReQ15 c k ^ 2 ≤ (2 ^ 22 : ℤ) ^ 2 := by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hr 2
  have hi2 : eval32ImQ15 c k ^ 2 ≤ (2 ^ 22 : ℤ) ^ 2 := by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hi 2
  refine ⟨by positivity, ?_⟩
  have hpow : (2 ^ 22 : ℤ) ^ 2 + (2 ^ 22 : ℤ) ^ 2 = 2 ^ 45 := by norm_num
  omega

/-- No-wraparound modulo `q = 2^64 - 59`: whenever `Re_k^2 + Im_k^2 + slack = B` in `ZMod Q`
    with `slack < R`, `B < Q`, and `2^45 + R < Q`, exact integer equality holds and therefore
    `eval32SqQ15 c k ≤ B`. -/
theorem q15_no_wraparound_of_zmod (c : Fin 64 → ℤ) (hc : ∀ i, |c i| ≤ 2) (k : Fin 32)
    (B slack R : ℕ) (hB : B < Q) (hslack : slack < R) (hfit : 2 ^ 45 + R < Q)
    (heq : (eval32ReQ15 c k : ZMod Q) ^ 2 + (eval32ImQ15 c k : ZMod Q) ^ 2 + (slack : ZMod Q) =
      (B : ZMod Q)) :
    eval32SqQ15 c k + (slack : ℤ) = (B : ℤ) ∧ eval32SqQ15 c k ≤ (B : ℤ) := by
  obtain ⟨hnn, hle⟩ := eval32SqQ15_bounds c hc k
  set lhs : ℕ := (eval32SqQ15 c k).toNat + slack
  have hlhs_int : (lhs : ℤ) = eval32SqQ15 c k + (slack : ℤ) := by
    dsimp [lhs]
    rw [Int.toNat_of_nonneg hnn]
  have hlhs_lt : lhs < Q := by
    have h1 : (eval32SqQ15 c k).toNat ≤ 2 ^ 45 := by omega
    omega
  have hlhs_zmod : (lhs : ZMod Q) = (B : ZMod Q) := by
    have hcast : ((lhs : ℤ) : ZMod Q) = (lhs : ZMod Q) := by norm_cast
    rw [← hcast, hlhs_int, eval32SqQ15]
    push_cast
    exact heq
  have hnat_eq : lhs = B := natEq_of_cast hlhs_lt hB hlhs_zmod
  have hint_eq : eval32SqQ15 c k + (slack : ℤ) = (B : ℤ) := by
    rw [← hlhs_int, hnat_eq]
  exact ⟨hint_eq, by omega⟩

/-- Exact Q15 real linear form `Re_k(c) = ∑_{j<64} cosQ15((2k+1)j mod 128) · c_j` in `Lin Q`. -/
def reLinQ15 (cCol : ℕ) (k : Fin 32) : Lin Q :=
  ⟨0, (List.finRange 64).map fun j => (cCol + j.val, ofInt (cosQ15 (spectral_phase k j)))⟩

/-- Exact Q15 imaginary linear form `Im_k(c) = ∑_{j<64} sinQ15((2k+1)j mod 128) · c_j` in `Lin Q`. -/
def imLinQ15 (cCol : ℕ) (k : Fin 32) : Lin Q :=
  ⟨0, (List.finRange 64).map fun j => (cCol + j.val, ofInt (sinQ15 (spectral_phase k j)))⟩

/-- Base-3 range-check sum `∑_{i < numDigits} 3^i · d_i`. -/
def ternaryLin (dStart numDigits : ℕ) : Lin Q :=
  weighted (3 ^ ·) dStart numDigits

/-- Quinary coefficient check rows from `CompactSampler`: `64 × 2 = 128` rows enforcing
    `c_j ∈ [-2, 2]` and `s_j = c_j^2`. -/
def quinaryBlockRows (cCol sCol : ℕ) : List (Row Q) :=
  (List.range 64).flatMap fun j => CompactSampler.quinaryRows (.var (cCol + j)) (.var (sCol + j))

/-- Per-root Q15 spectral-bound rows (`2 + numDigits` rows, `1 + numDigits` columns):
    - `u_k = Re_k(c)^2` (`Row.product`),
    - `Im_k(c)^2 = B - u_k - ∑_{i<numDigits} 3^i d_{k,i}` (`Row.product`),
    - `d_{k,i} ∈ {0, 1, 2}` (`CompactSampler.ternaryRow`). -/
def spectralRootRows (cCol uCol dStart numDigits B : ℕ) (k : Fin 32) : List (Row Q) :=
  [Row.product (reLinQ15 cCol k) (reLinQ15 cCol k) (.var uCol),
   Row.product (imLinQ15 cCol k) (imLinQ15 cCol k)
     (.ofConst (Fin.ofNat Q B) - .var uCol - ternaryLin dStart numDigits)] ++
    (List.range numDigits).map fun i => CompactSampler.ternaryRow (.var (dStart + i))

/-- Full 32-root Q15 spectral-bound gadget (`32 * (2 + numDigits)` rows, `32 * (1 + numDigits)`
    auxiliary columns). -/
def spectral32Rows (cCol auxStart numDigits B : ℕ) : List (Row Q) :=
  (List.finRange 32).flatMap fun k =>
    let base := auxStart + k.val * (1 + numDigits)
    spectralRootRows cCol base (base + 1) numDigits B k

theorem spectral32Rows_length (cCol auxStart numDigits B : ℕ) :
    (spectral32Rows cCol auxStart numDigits B).length = 32 * (2 + numDigits) := by
  rw [spectral32Rows, List.length_flatMap]
  simp only [spectralRootRows, List.length_append, List.length_cons, List.length_nil,
    List.length_map, List.length_range, List.map_const', List.sum_replicate,
    List.length_finRange, smul_eq_mul, Nat.zero_add]

/-- Decoded centered integer coefficient `c_j ∈ [-2, 2]` from a quinary-constrained column. -/
def decodeQuinary (env : Env Q) (cCol : ℕ) (j : Fin 64) : ℤ :=
  ((env (cCol + j.val) + Fin.ofNat Q 2).val : ℤ) - 2

private theorem toZ_list_sum (L : List (Fin Q)) : toZ L.sum = (L.map toZ).sum := by
  induction L with
  | nil => simp [toZ_zero]
  | cons a L ih => rw [List.sum_cons, toZ_add, ih, List.map_cons, List.sum_cons]

private theorem decodeQuinary_spec (env : Env Q) (cCol sCol : ℕ)
    (hq : RowsHold env (quinaryBlockRows cCol sCol)) (j : Fin 64) :
    |decodeQuinary env cCol j| ≤ 2 ∧
    toZ (env (cCol + j.val)) = (decodeQuinary env cCol j : ZMod Q) ∧
    toZ (env (sCol + j.val)) = (decodeQuinary env cCol j : ZMod Q) ^ 2 := by
  have hj : RowsHold env (CompactSampler.quinaryRows (.var (cCol + j.val)) (.var (sCol + j.val))) :=
    fun r hr => hq r (List.mem_flatMap.mpr ⟨j.val, List.mem_range.mpr j.isLt, hr⟩)
  have hle : (env (cCol + j.val) + Fin.ofNat Q 2).val ≤ 4 := by
    simpa only [Lin.eval_var] using CompactSampler.quinary_sound _ _ env hj
  have hsq : env (cCol + j.val) * env (cCol + j.val) = env (sCol + j.val) := by
    have h0 := hj _ (List.mem_cons_self ..)
    simpa only [Row.product_holds, Lin.eval_var] using h0
  have htoZ : toZ (env (cCol + j.val)) = (decodeQuinary env cCol j : ZMod Q) := by
    unfold decodeQuinary
    have hadd : toZ (env (cCol + j.val) + Fin.ofNat Q 2) =
        (((env (cCol + j.val) + Fin.ofNat Q 2).val : ℕ) : ZMod Q) := rfl
    rw [toZ_add, toZ_ofNat] at hadd
    push_cast
    linear_combination hadd
  refine ⟨?_, htoZ, ?_⟩
  · unfold decodeQuinary
    have hle' : ((env (cCol + j.val) + Fin.ofNat Q 2).val : ℤ) ≤ 4 := by exact_mod_cast hle
    have hnn' : (0 : ℤ) ≤ ((env (cCol + j.val) + Fin.ofNat Q 2).val : ℤ) := Int.natCast_nonneg _
    rw [abs_le]
    omega
  · rw [← hsq, toZ_mul, htoZ, pow_two]

private theorem toZ_reLinQ15 (env : Env Q) (cCol : ℕ) (c : Fin 64 → ℤ)
    (hc : ∀ j : Fin 64, toZ (env (cCol + j.val)) = (c j : ZMod Q)) (k : Fin 32) :
    toZ ((reLinQ15 cCol k).eval env) = (eval32ReQ15 c k : ZMod Q) := by
  unfold reLinQ15 Lin.eval eval32ReQ15
  rw [zero_add, toZ_list_sum, List.map_map, List.map_map]
  have hfin : (∑ j : Fin 64, c j * cosQ15 (spectral_phase k j) : ℤ) =
      ((List.finRange 64).map fun j => c j * cosQ15 (spectral_phase k j)).sum := by
    rw [← Fin.sum_univ_def]
  rw [hfin, Int.cast_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun j _ => ?_
  dsimp [Function.comp_def]
  rw [toZ_mul, toZ_ofInt, hc j, Int.cast_mul, mul_comm]

private theorem toZ_imLinQ15 (env : Env Q) (cCol : ℕ) (c : Fin 64 → ℤ)
    (hc : ∀ j : Fin 64, toZ (env (cCol + j.val)) = (c j : ZMod Q)) (k : Fin 32) :
    toZ ((imLinQ15 cCol k).eval env) = (eval32ImQ15 c k : ZMod Q) := by
  unfold imLinQ15 Lin.eval eval32ImQ15
  rw [zero_add, toZ_list_sum, List.map_map, List.map_map]
  have hfin : (∑ j : Fin 64, c j * sinQ15 (spectral_phase k j) : ℤ) =
      ((List.finRange 64).map fun j => c j * sinQ15 (spectral_phase k j)).sum := by
    rw [← Fin.sum_univ_def]
  rw [hfin, Int.cast_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun j _ => ?_
  dsimp [Function.comp_def]
  rw [toZ_mul, toZ_ofInt, hc j, Int.cast_mul, mul_comm]

private theorem wsum_ternary_lt (env : Env Q) (dStart : ℕ) :
    ∀ numDigits, (∀ i < numDigits, (env (dStart + i)).val ≤ 2) →
      wsum (3 ^ ·) env dStart numDigits < 3 ^ numDigits
  | 0, _ => by simp [wsum]
  | n + 1, h => by
    rw [wsum_succ, pow_succ]
    have h1 := wsum_ternary_lt env dStart n fun i hi => h i (by omega)
    have h2 := h n (by omega)
    nlinarith

private theorem spectralRootRows_sound (env : Env Q) (cCol uCol dStart numDigits B : ℕ)
    (k : Fin 32) (c : Fin 64 → ℤ) (hc_box : ∀ j, |c j| ≤ 2)
    (hc_z : ∀ j : Fin 64, toZ (env (cCol + j.val)) = (c j : ZMod Q))
    (hB : B < Q) (hfit : 2 ^ 45 + 3 ^ numDigits < Q)
    (hrows : RowsHold env (spectralRootRows cCol uCol dStart numDigits B k)) :
    eval32SqQ15 c k ≤ (B : ℤ) := by
  simp only [spectralRootRows, rowsHold_append, rowsHold_cons, rowsHold_nil, and_true] at hrows
  obtain ⟨⟨hre, him⟩, htern⟩ := hrows
  rw [Row.product_holds, Lin.eval_var] at hre
  rw [Row.product_holds, Lin.eval_sub, Lin.eval_sub, Lin.eval_ofConst, Lin.eval_var] at him
  have hdigits : ∀ i < numDigits, (env (dStart + i)).val ≤ 2 := fun i hi => by
    have ht := htern _ (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩)
    simpa only [Lin.eval_var] using CompactSampler.ternary_sound _ env ht
  have hslack_lt : wsum (3 ^ ·) env dStart numDigits < 3 ^ numDigits :=
    wsum_ternary_lt env dStart numDigits hdigits
  have hreZ := congrArg toZ hre
  rw [toZ_mul, toZ_reLinQ15 env cCol c hc_z k, ← pow_two] at hreZ
  have himZ := congrArg toZ him
  rw [toZ_mul, toZ_imLinQ15 env cCol c hc_z k, ← pow_two, toZ_sub, toZ_sub, toZ_ofNat,
    ternaryLin, toZ_eval_weighted] at himZ
  have hsumZ : (eval32ReQ15 c k : ZMod Q) ^ 2 + (eval32ImQ15 c k : ZMod Q) ^ 2 +
      (wsum (3 ^ ·) env dStart numDigits : ZMod Q) = (B : ZMod Q) := by
    linear_combination hreZ + himZ
  exact (q15_no_wraparound_of_zmod c hc_box k B _ (3 ^ numDigits) hB hslack_lt hfit hsumZ).2

/-- General soundness of `spectral32Rows`: any assignment satisfying `quinaryBlockRows` and
    `spectral32Rows` (with `B ≤ q15ThresholdSq T`, `2^45 + 3^numDigits < Q`) decodes to an
    integer challenge `c ∈ [-2, 2]^64` with exact spectral norm `≤ T` and induced Euclidean
    operator norm `exactL2OpNorm (negaOfIntCoeffs c) ≤ T`. -/
theorem spectral32Rows_sound (env : Env Q) (cCol sCol auxStart numDigits B T : ℕ)
    (hT : 1 ≤ T) (hBT : B ≤ q15ThresholdSq T) (hB : B < Q)
    (hfit : 2 ^ 45 + 3 ^ numDigits < Q)
    (hq : RowsHold env (quinaryBlockRows cCol sCol))
    (hs : RowsHold env (spectral32Rows cCol auxStart numDigits B)) :
    let c := decodeQuinary env cCol
    (∀ j : Fin 64, |c j| ≤ 2) ∧
    (∀ k : Fin 32, ‖spectral_exact c k‖ ≤ (T : ℝ)) ∧
    exactL2OpNorm (negaOfIntCoeffs (q := Q) c) ≤ T := by
  let c := decodeQuinary env cCol
  have hbox : ∀ j : Fin 64, |c j| ≤ 2 := fun j => (decodeQuinary_spec env cCol sCol hq j).1
  have hz : ∀ j : Fin 64, toZ (env (cCol + j.val)) = (c j : ZMod Q) := fun j =>
    (decodeQuinary_spec env cCol sCol hq j).2.1
  have hsq : ∀ k : Fin 32, eval32SqQ15 c k ≤ (q15ThresholdSq T : ℤ) := fun k => by
    have hk : RowsHold env (spectralRootRows cCol (auxStart + k.val * (1 + numDigits))
        (auxStart + k.val * (1 + numDigits) + 1) numDigits B k) := fun r hr =>
      hs r (List.mem_flatMap.mpr ⟨k, List.mem_finRange k, hr⟩)
    have hle := spectralRootRows_sound env cCol _ _ numDigits B k c hbox hz hB hfit hk
    exact hle.trans (by exact_mod_cast hBT)
  have hspec : ∀ k : Fin 32, ‖spectral_exact c k‖ ≤ (T : ℝ) :=
    fun k => q15_threshold_certified T hT c hbox hsq k
  exact ⟨hbox, hspec, exactL2OpNorm_le_of_spectral c T hspec⟩

/-- Soundness of `spectral32Rows` over coefficient columns that hold a boxed integer vector `c`:
every root passes the integer Q15 check `eval32SqQ15 c k ≤ B`. -/
theorem spectral32Rows_q15_of_coeffs (env : Env Q) (cCol auxStart numDigits B : ℕ)
    (hB : B < Q) (hfit : 2 ^ 45 + 3 ^ numDigits < Q) (c : Fin 64 → ℤ) (hbox : ∀ j, |c j| ≤ 2)
    (hz : ∀ j : Fin 64, toZ (env (cCol + j.val)) = (c j : ZMod Q))
    (hs : RowsHold env (spectral32Rows cCol auxStart numDigits B)) (k : Fin 32) :
    eval32SqQ15 c k ≤ (B : ℤ) := by
  have hk : RowsHold env (spectralRootRows cCol (auxStart + k.val * (1 + numDigits))
      (auxStart + k.val * (1 + numDigits) + 1) numDigits B k) := fun r hr =>
    hs r (List.mem_flatMap.mpr ⟨k, List.mem_finRange k, hr⟩)
  exact spectralRootRows_sound env cCol _ _ numDigits B k c hbox hz hB hfit hk

private theorem wsum_ternary_digits (env : Env Q) (dStart v : ℕ) :
    ∀ numDigits, (∀ i < numDigits, (env (dStart + i)).val = v / 3 ^ i % 3) →
      wsum (3 ^ ·) env dStart numDigits = v % 3 ^ numDigits
  | 0, _ => by simp [wsum, Nat.mod_one]
  | n + 1, hd => by
    rw [wsum_succ, wsum_ternary_digits env dStart v n fun i hi => hd i (by omega),
      hd n (by omega), Nat.mod_pow_succ]

/-- Honest-prover completeness of `spectral32Rows`: any integer challenge `c` passing
    `eval32SqQ15 c k ≤ B` (with `B < 3^numDigits`) satisfies every row of `spectral32Rows` when
    the auxiliary columns hold `u_k = Re_k^2` and the base-3 digits of `B - eval32SqQ15 c k`. -/
theorem spectral32Rows_complete (env : Env Q) (cCol auxStart numDigits B : ℕ)
    (c : Fin 64 → ℤ) (hB : B < 3 ^ numDigits)
    (hsq : ∀ k : Fin 32, eval32SqQ15 c k ≤ (B : ℤ))
    (hc : ∀ j : Fin 64, env (cCol + j.val) = ofInt (c j))
    (hu : ∀ k : Fin 32,
      env (auxStart + k.val * (1 + numDigits)) = ofInt (eval32ReQ15 c k ^ 2))
    (hd : ∀ (k : Fin 32) (i : ℕ), i < numDigits →
      env (auxStart + k.val * (1 + numDigits) + 1 + i) =
        Fin.ofNat Q (((B : ℤ) - eval32SqQ15 c k).toNat / 3 ^ i % 3)) :
    RowsHold env (spectral32Rows cCol auxStart numDigits B) := by
  have hcZ : ∀ j : Fin 64, toZ (env (cCol + j.val)) = (c j : ZMod Q) := fun j => by
    rw [hc j, toZ_ofInt]
  intro r hr
  obtain ⟨k, _, hr⟩ := List.mem_flatMap.mp hr
  set base := auxStart + k.val * (1 + numDigits)
  set slack : ℕ := ((B : ℤ) - eval32SqQ15 c k).toNat
  have hsq_nn : 0 ≤ eval32SqQ15 c k := by unfold eval32SqQ15; positivity
  have hslack_int : (slack : ℤ) = (B : ℤ) - eval32SqQ15 c k :=
    Int.toNat_of_nonneg (by linarith [hsq k])
  have hslack_lt : slack < 3 ^ numDigits := by omega
  simp only [spectralRootRows, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with (rfl | rfl) | htern
  · rw [Row.product_holds, Lin.eval_var, hu k]
    apply toZ_injective
    rw [toZ_mul, toZ_reLinQ15 env cCol c hcZ k, toZ_ofInt, pow_two, Int.cast_mul]
  · rw [Row.product_holds, Lin.eval_sub, Lin.eval_sub, Lin.eval_ofConst, Lin.eval_var, hu k]
    apply toZ_injective
    rw [toZ_mul, toZ_imLinQ15 env cCol c hcZ k, toZ_sub, toZ_sub, toZ_ofNat, toZ_ofInt,
      ternaryLin, toZ_eval_weighted]
    have h3ltQ : 3 < Q := by decide
    have hdig_val : ∀ i < numDigits, (env (base + 1 + i)).val = slack / 3 ^ i % 3 := fun i hi => by
      rw [hd k i hi]
      have hlt : slack / 3 ^ i % 3 < Q := lt_trans (Nat.mod_lt _ (by decide)) h3ltQ
      exact Nat.mod_eq_of_lt hlt
    rw [wsum_ternary_digits env (base + 1) slack numDigits hdig_val, Nat.mod_eq_of_lt hslack_lt]
    have hslackZ : (slack : ZMod Q) = (B : ZMod Q) -
        ((eval32ReQ15 c k : ZMod Q) ^ 2 + (eval32ImQ15 c k : ZMod Q) ^ 2) := by
      rw [← Int.cast_natCast, hslack_int, eval32SqQ15, Int.cast_sub, Int.cast_natCast,
        Int.cast_add, Int.cast_pow, Int.cast_pow]
    rw [hslackZ, Int.cast_pow]
    ring
  · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp htern
    have hi' := List.mem_range.mp hi
    exact CompactSampler.ternary_complete (Nat.mod_lt _ (by decide)) _ env
      (by rw [Lin.eval_var, hd k i hi'])

/-- The prover's assignment of the `32 (1 + numDigits)` spectral columns from `aux`: for each root
the square of the real part, then the base-3 digits of the slack `B - eval32SqQ15 c k`. -/
def spectralAuxFill (aux numDigits B : ℕ) (c : Fin 64 → ℤ) (env : Env Q) : Env Q := fun i =>
  if aux ≤ i ∧ i < aux + 32 * (1 + numDigits) then
    if (i - aux) % (1 + numDigits) = 0 then
      ofInt (eval32ReQ15 c (Fin.ofNat 32 ((i - aux) / (1 + numDigits))) ^ 2)
    else
      Fin.ofNat Q (((B : ℤ) -
        eval32SqQ15 c (Fin.ofNat 32 ((i - aux) / (1 + numDigits)))).toNat /
          3 ^ ((i - aux) % (1 + numDigits) - 1) % 3)
  else env i

theorem spectralAuxFill_below {aux numDigits B : ℕ} {c : Fin 64 → ℤ} {env : Env Q} {i : ℕ}
    (h : i < aux) : spectralAuxFill aux numDigits B c env i = env i := by
  rw [spectralAuxFill, ite_eq_right (by omega)]

private theorem aux_index (numDigits : ℕ) (k : Fin 32) {r : ℕ} (hr : r < 1 + numDigits) :
    k.val * (1 + numDigits) + r < 32 * (1 + numDigits) ∧
      Fin.ofNat 32 ((k.val * (1 + numDigits) + r) / (1 + numDigits)) = k ∧
      (k.val * (1 + numDigits) + r) % (1 + numDigits) = r := by
  have hmul := Nat.mul_le_mul_right (1 + numDigits) (show k.val + 1 ≤ 32 from k.isLt)
  rw [Nat.add_mul, Nat.one_mul] at hmul
  refine ⟨by omega, ?_, ?_⟩
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hr, Nat.zero_add]
    exact Fin.ext (Nat.mod_eq_of_lt k.isLt)
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]

theorem spectralAuxFill_square (aux numDigits B : ℕ) (c : Fin 64 → ℤ) (env : Env Q)
    (k : Fin 32) :
    spectralAuxFill aux numDigits B c env (aux + k.val * (1 + numDigits)) =
      ofInt (eval32ReQ15 c k ^ 2) := by
  obtain ⟨hlt, hdiv, hmod⟩ := aux_index numDigits k (r := 0) (by omega)
  rw [Nat.add_zero] at hlt hdiv hmod
  rw [spectralAuxFill, ite_eq_left (by omega), Nat.add_sub_cancel_left, ite_eq_left hmod, hdiv]

theorem spectralAuxFill_digit (aux numDigits B : ℕ) (c : Fin 64 → ℤ) (env : Env Q)
    (k : Fin 32) {i : ℕ} (hi : i < numDigits) :
    spectralAuxFill aux numDigits B c env (aux + k.val * (1 + numDigits) + 1 + i) =
      Fin.ofNat Q (((B : ℤ) - eval32SqQ15 c k).toNat / 3 ^ i % 3) := by
  obtain ⟨hlt, hdiv, hmod⟩ := aux_index numDigits k (r := 1 + i) (by omega)
  have hsub : aux + k.val * (1 + numDigits) + 1 + i - aux = k.val * (1 + numDigits) + (1 + i) := by
    omega
  rw [spectralAuxFill, ite_eq_left (by omega), hsub, ite_eq_right (by omega), hmod, hdiv,
    Nat.add_sub_cancel_left]

/-- The prover's spectral columns satisfy `spectral32Rows` for an accepted integer vector held by
coefficient columns below `aux`. -/
theorem spectral32Rows_fill_complete (env : Env Q) (cCol aux numDigits B : ℕ) (c : Fin 64 → ℤ)
    (hcol : cCol + 64 ≤ aux) (hB : B < 3 ^ numDigits)
    (hsq : ∀ k : Fin 32, eval32SqQ15 c k ≤ (B : ℤ))
    (hc : ∀ j : Fin 64, env (cCol + j.val) = ofInt (c j)) :
    RowsHold (spectralAuxFill aux numDigits B c env) (spectral32Rows cCol aux numDigits B) :=
  spectral32Rows_complete _ cCol aux numDigits B c hB hsq
    (fun j => by rw [spectralAuxFill_below (by omega), hc j])
    (fun k => spectralAuxFill_square aux numDigits B c env k)
    (fun k _ hi => spectralAuxFill_digit aux numDigits B c env k hi)

def spectralRecipe (cCol B : ℕ) : Recipe Q :=
  .exprs fun i =>
    let k := Fin.ofNat 32 (i / 26)
    let reSq := Expr.pow (.lin (reLinQ15 cCol k)) 2
    if i % 26 = 0 then reSq else
      .ofNat (.sub (.const (Fin.ofNat Q B))
        (.add reSq (.pow (.lin (imLinQ15 cCol k)) 2))) [.div (3 ^ (i % 26 - 1)), .mod 3]

def spectralBatch (cCol B : ℕ) : Program Q Unit :=
  Program.batch (fun _ => 832) (spectralRecipe cCol B)
    (fun aux => spectral32Rows cCol aux 25 B) (fun _ => ())

theorem spectralBatch_fill (env : Env Q) (cCol aux B : ℕ) (c : Fin 64 → ℤ)
    (hB : B < Q) (hsq : ∀ k, eval32SqQ15 c k ≤ (B : ℤ))
    (hc : ∀ j : Fin 64, toZ (env (cCol + j.val)) = (c j : ZMod Q)) :
    fill ((spectralBatch cCol B).ops aux) env = spectralAuxFill aux 25 B c env := by
  funext i
  rw [spectralBatch, fill_batch, spectralAuxFill]
  change (if aux ≤ i ∧ i < aux + 832 then _ else _) =
    (if aux ≤ i ∧ i < aux + 832 then _ else _)
  split
  · let k := Fin.ofNat 32 ((i - aux) / 26)
    have hr := toZ_reLinQ15 env cCol c hc k
    have hi := toZ_imLinQ15 env cCol c hc k
    simp only [spectralRecipe, Recipe.values_exprs, show 1 + 25 = 26 by rfl]
    split
    · apply toZ_injective
      simp only [Expr.eval, toZ_pow, toZ_ofInt, Int.cast_pow]
      rw [hr]
    · have hnn : 0 ≤ eval32SqQ15 c k := by unfold eval32SqQ15; positivity
      have hle := hsq k
      have hval : (Fin.ofNat Q B - ((reLinQ15 cCol k).eval env ^ 2 +
          (imLinQ15 cCol k).eval env ^ 2)).val = ((B : ℤ) - eval32SqQ15 c k).toNat := by
        apply val_eq_of_toZ (by omega)
        rw [toZ_sub, toZ_ofNat, toZ_add, toZ_pow, toZ_pow, hr, hi,
          ← Int.cast_natCast ((↑B - eval32SqQ15 c k : ℤ).toNat), Int.toNat_of_nonneg (by omega), eval32SqQ15]
        push_cast
        rfl
      simp only [Expr.eval, List.foldl_cons, List.foldl_nil, NatOp.apply]
      rw [hval]
  · rfl

theorem spectral32Rows_depends (cCol aux B : ℕ) (hc : cCol + 64 ≤ aux) :
    ∀ r ∈ spectral32Rows cCol aux 25 B, r.DependsBelow (aux + 832) := by
  intro r hr
  obtain ⟨k, _, hr⟩ := List.mem_flatMap.mp hr
  have hre : (reLinQ15 cCol k).DependsBelow (aux + 832) := by
    apply Lin.dependsBelow_of_terms
    intro t ht
    obtain ⟨j, _, rfl⟩ := List.mem_map.mp ht
    dsimp; omega
  have him : (imLinQ15 cCol k).DependsBelow (aux + 832) := by
    apply Lin.dependsBelow_of_terms
    intro t ht
    obtain ⟨j, _, rfl⟩ := List.mem_map.mp ht
    dsimp; omega
  simp only [spectralRootRows, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with (rfl | rfl) | hr
  · exact Row.product_dependsBelow hre hre (Lin.dependsBelow_var (by omega))
  · exact Row.product_dependsBelow him him
      (((Lin.dependsBelow_ofConst _ _).sub (Lin.dependsBelow_var (by omega))).sub
        ((dependsBelow_weighted _ _ _).mono (by omega)))
  · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hr
    have hi := List.mem_range.mp hi
    apply Row.pow7_dependsBelow <;>
      exact (Lin.dependsBelow_var (by omega)).sub (Lin.dependsBelow_ofConst _ _)

end ProtogaLattice.Exec.Circuit
