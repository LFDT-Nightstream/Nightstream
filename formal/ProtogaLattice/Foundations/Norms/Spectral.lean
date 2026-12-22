import ProtogaLattice.Spec.Parameters.Ring
import ProtogaLattice.Foundations.Norms.BasisNorm
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import ProtogaLattice.Foundations.Norms.Norm

/-!
# Spectral evaluation, certified Q30 rounding and Euclidean operator bounds

The 32 upper half-plane evaluations suffice by conjugacy.
`modular_spectral_l2_bound` transfers their common bound through centred modular reduction.
`inducedOpNorm` acts on the ceiling of the coordinate norm.
-/

namespace ProtogaLattice.Math

open Finset Matrix

theorem spectral_diff_linf_exact_invertible_bound (c1 c2 : Fin 64 → ℤ)
    (h : ∀ i, |c1 i| ≤ 2 ∧ |c2 i| ≤ 2) :
    (∀ i, |c1 i - c2 i| ≤ 4) ∧ (4 : ℕ) ^ 2 * 2 < Params.v1Modulus := by
  refine ⟨fun i => ?_, by decide⟩
  calc
    |c1 i - c2 i| ≤ |c1 i| + |c2 i| := abs_sub _ _
    _ ≤ 2 + 2 := add_le_add (h i).1 (h i).2
    _ = 4 := by decide

noncomputable section

def spectral_root (k : Fin 32) : ℂ :=
  Complex.exp (↑(Real.pi * (2 * (k.val : ℝ) + 1) / 64) * Complex.I)

def spectral_phase (k : Fin 32) (j : Fin 64) : Fin 128 :=
  ⟨((2 * k.val + 1) * j.val) % 128, Nat.mod_lt _ (by decide)⟩

def spectral_exact (c : Fin 64 → ℤ) (k : Fin 32) : ℂ :=
  ∑ j, (c j : ℂ) * spectral_root k ^ j.val

def spectral_approx (c : Fin 64 → ℤ) (cos_q30 sin_q30 : Fin 128 → ℤ) (k : Fin 32) : ℂ :=
  ∑ j, (c j : ℂ) * (⟨(cos_q30 (spectral_phase k j) : ℝ) / 2 ^ 30,
    (sin_q30 (spectral_phase k j) : ℝ) / 2 ^ 30⟩ : ℂ)

private theorem root_pow_phase (k : Fin 32) (j : Fin 64) :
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

private theorem complex_rounding_error (z : ℂ) {ε : ℝ} (hε : 0 ≤ ε)
    (hr : |z.re| ≤ ε) (hi : |z.im| ≤ ε) : ‖z‖ ≤ Real.sqrt 2 * ε := by
  rw [Complex.norm_def, Real.sqrt_le_iff, mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  refine ⟨by positivity, ?_⟩
  rw [Complex.normSq_apply, ← pow_two, ← pow_two, two_mul]
  exact add_le_add (sq_le_sq' (abs_le.mp hr).1 (abs_le.mp hr).2)
    (sq_le_sq' (abs_le.mp hi).1 (abs_le.mp hi).2)

theorem spectral_approximation (c : Fin 64 → ℤ) (hc : ∀ i, |c i| ≤ 2)
    (cos_q30 sin_q30 : Fin 128 → ℤ)
    (hcos : ∀ m, |(cos_q30 m : ℝ) / 2 ^ 30 - Real.cos (Real.pi * m.val / 64)| ≤ 1 / (2 * 2 ^ 30))
    (hsin : ∀ m, |(sin_q30 m : ℝ) / 2 ^ 30 - Real.sin (Real.pi * m.val / 64)| ≤ 1 / (2 * 2 ^ 30))
    (k : Fin 32) :
    let err := ‖spectral_approx c cos_q30 sin_q30 k - spectral_exact c k‖
    err ≤ 128 * Real.sqrt 2 / (2 * 2 ^ 30) ∧ err < 1 / 1000 := by
  have hb : ‖spectral_approx c cos_q30 sin_q30 k - spectral_exact c k‖ ≤
      128 * Real.sqrt 2 / (2 * 2 ^ 30) := by
    rw [spectral_approx, spectral_exact, ← sum_sub_distrib]
    refine (norm_sum_le _ _).trans ?_
    calc
      _ ≤ ∑ _j : Fin 64, 2 * (Real.sqrt 2 * (1 / (2 * 2 ^ 30))) := by
        apply sum_le_sum
        intro j _
        rw [← mul_sub, norm_mul, Complex.norm_intCast, root_pow_phase]
        apply mul_le_mul _ _ (norm_nonneg _) (by norm_num)
        · exact_mod_cast hc j
        · apply complex_rounding_error _ (by positivity)
          · rw [Complex.sub_re, Complex.exp_ofReal_mul_I_re]
            exact hcos (spectral_phase k j)
          · rw [Complex.sub_im, Complex.exp_ofReal_mul_I_im]
            exact hsin (spectral_phase k j)
      _ = _ := by simp [nsmul_eq_mul]; ring
  refine ⟨hb, hb.trans_lt ?_⟩
  have hs : Real.sqrt 2 ≤ 2 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  linarith

end

def cosQ30 (m : Fin 128) : ℤ :=
  (#[
     1073741824,  1072448455,  1068571464,  1062120190,  1053110176,  1041563127,  1027506862,  1010975242,
      992008094,   970651112,   946955747,   920979082,   892783698,   862437520,   830013654,   795590213,
      759250125,   721080937,   681174602,   639627258,   596538995,   552013618,   506158392,   459083786,
      410903207,   361732726,   311690799,   260897982,   209476638,   157550647,   105245103,    52686014,
              0,   -52686014,  -105245103,  -157550647,  -209476638,  -260897982,  -311690799,  -361732726,
     -410903207,  -459083786,  -506158392,  -552013618,  -596538995,  -639627258,  -681174602,  -721080937,
     -759250125,  -795590213,  -830013654,  -862437520,  -892783698,  -920979082,  -946955747,  -970651112,
     -992008094, -1010975242, -1027506862, -1041563127, -1053110176, -1062120190, -1068571464, -1072448455,
    -1073741824, -1072448455, -1068571464, -1062120190, -1053110176, -1041563127, -1027506862, -1010975242,
     -992008094,  -970651112,  -946955747,  -920979082,  -892783698,  -862437520,  -830013654,  -795590213,
     -759250125,  -721080937,  -681174602,  -639627258,  -596538995,  -552013618,  -506158392,  -459083786,
     -410903207,  -361732726,  -311690799,  -260897982,  -209476638,  -157550647,  -105245103,   -52686014,
              0,    52686014,   105245103,   157550647,   209476638,   260897982,   311690799,   361732726,
      410903207,   459083786,   506158392,   552013618,   596538995,   639627258,   681174602,   721080937,
      759250125,   795590213,   830013654,   862437520,   892783698,   920979082,   946955747,   970651112,
      992008094,  1010975242,  1027506862,  1041563127,  1053110176,  1062120190,  1068571464,  1072448455
  ] : Array ℤ)[m.val]'m.isLt

def sinQ30 (m : Fin 128) : ℤ :=
  cosQ30 ⟨(m.val + 96) % 128, Nat.mod_lt _ (by decide)⟩

private def cosMagnitudeQ50 (m : Fin 128) : ℤ :=
  let t := m.val % 64
  (#[
    1125899906842624, 1124543711096240, 1120478391051429, 1113713740420259,
    1104266055838614, 1092158097606171, 1077419034854843, 1060084375277789,
    1040195879588265, 1017801460914414,  992955069372342,  965716562095560,
     936151559033908,  904331284869352,  870332397429480,  834236803012086,
     796131459065722,  756108164701588,  714263339541435,  670697791434247,
     625516473601305,  578828231794686,  530745542078308,  481384239863244,
     430863240850070,  379304254550526,  326831491078640,  273571361917689,
     219652175383856,  165203827520266,  110357489166033,   55245289954224,
                   0
  ] : Array ℤ)[min t (64 - t)]'(by change min t (64 - t) < 33; omega)

private def cosQ50 (m : Fin 128) : ℤ :=
  if 32 ≤ m.val ∧ m.val ≤ 96 then -cosMagnitudeQ50 m else cosMagnitudeQ50 m

private def radiusQ50 (m : Fin 128) : ℤ :=
  if m.val % 32 = 0 then 0
  else if m.val % 8 = 0 then 2
  else if m.val % 4 = 0 then 4
  else if m.val % 2 = 0 then 16
  else 128

private def doublePhase (m : Fin 128) : Fin 128 :=
  ⟨2 * m.val % 128, Nat.mod_lt _ (by decide)⟩

private theorem cosQ50_certificate : ∀ m : Fin 128,
    0 ≤ cosMagnitudeQ50 m + radiusQ50 m ∧
    2 * (cosMagnitudeQ50 m - radiusQ50 m) ^ 2 ≤
      (2 ^ 50 + cosQ50 (doublePhase m) - radiusQ50 (doublePhase m)) * 2 ^ 50 ∧
    (2 ^ 50 + cosQ50 (doublePhase m) + radiusQ50 (doublePhase m)) * 2 ^ 50 ≤
      2 * (cosMagnitudeQ50 m + radiusQ50 m) ^ 2 ∧
    cosQ30 m * 2 ^ 20 - 2 ^ 19 ≤ cosQ50 m - radiusQ50 m ∧
    cosQ50 m + radiusQ50 m ≤ cosQ30 m * 2 ^ 20 + 2 ^ 19 := by
  decide +kernel

private theorem cos_phase_mod (n : ℕ) :
    Real.cos (Real.pi * ((n % 128 : ℕ) : ℝ) / 64) = Real.cos (Real.pi * n / 64) := by
  have h : ((n % 128 : ℕ) : ℝ) + 128 * ↑(n / 128) = n := by
    exact_mod_cast Nat.mod_add_div n 128
  have hangle : Real.pi * n / 64 =
      Real.pi * ((n % 128 : ℕ) : ℝ) / 64 + ↑(n / 128) * (2 * Real.pi) := by
    linear_combination -Real.pi / 64 * h
  rw [hangle, Real.cos_add_nat_mul_two_pi]

private theorem cos_half_angle_interval (x a r b s : ℝ)
    (hu : 0 ≤ a + r)
    (hlower : 2 * (a - r) ^ 2 ≤ (2 ^ 50 + b - s) * 2 ^ 50)
    (hupper : (2 ^ 50 + b + s) * 2 ^ 50 ≤ 2 * (a + r) ^ 2)
    (h : |2 ^ 50 * Real.cos (2 * x) - b| ≤ s) :
    |2 ^ 50 * |Real.cos x| - a| ≤ r := by
  rw [Real.cos_two_mul, abs_le] at h
  have hl : a - r ≤ 2 ^ 50 * |Real.cos x| := by
    apply le_of_sq_le_sq _ (by positivity)
    rw [mul_pow, sq_abs]
    linarith
  have hh : 2 ^ 50 * |Real.cos x| ≤ a + r := by
    apply le_of_sq_le_sq _ hu
    rw [mul_pow, sq_abs]
    linarith
  rw [abs_le]
  constructor <;> linarith

private theorem cosQ50_step (m : Fin 128)
    (h : |2 ^ 50 * Real.cos (Real.pi * (doublePhase m).val / 64) -
      cosQ50 (doublePhase m)| ≤ (radiusQ50 (doublePhase m) : ℝ)) :
    |2 ^ 50 * Real.cos (Real.pi * m.val / 64) - cosQ50 m| ≤ (radiusQ50 m : ℝ) := by
  have hd : Real.cos (Real.pi * (doublePhase m).val / 64) =
      Real.cos (2 * (Real.pi * m.val / 64)) := by
    rw [doublePhase, cos_phase_mod]
    push_cast
    ring_nf
  rw [hd] at h
  obtain ⟨hu, hlower, hupper, _⟩ := cosQ50_certificate m
  have hm := cos_half_angle_interval _ (cosMagnitudeQ50 m) (radiusQ50 m)
    (cosQ50 (doublePhase m)) (radiusQ50 (doublePhase m))
    (by exact_mod_cast hu) (by exact_mod_cast hlower) (by exact_mod_cast hupper) h
  have hpi := Real.pi_pos
  unfold cosQ50
  split
  · rename_i hn
    have hl : (32 : ℝ) ≤ m.val := by exact_mod_cast hn.1
    have hh : (m.val : ℝ) ≤ 96 := by exact_mod_cast hn.2
    have hneg : Real.cos (Real.pi * m.val / 64) ≤ 0 :=
      Real.cos_nonpos_of_pi_div_two_le_of_le
        (by linarith [mul_le_mul_of_nonneg_left hl hpi.le])
        (by linarith [mul_le_mul_of_nonneg_left hh hpi.le])
    rw [abs_of_nonpos hneg, mul_neg, neg_sub_left, abs_neg] at hm
    simpa [add_comm] using hm
  · rename_i hn
    have hpos : 0 ≤ Real.cos (Real.pi * m.val / 64) := by
      by_cases hsmall : m.val ≤ 32
      · have hh : (m.val : ℝ) ≤ 32 := by exact_mod_cast hsmall
        exact Real.cos_nonneg_of_neg_pi_div_two_le_of_le
          (by linarith [show 0 ≤ Real.pi * m.val by positivity])
          (by linarith [mul_le_mul_of_nonneg_left hh hpi.le])
      · have hl : (96 : ℝ) ≤ m.val := by exact_mod_cast (show 96 ≤ m.val by omega)
        have hh : (m.val : ℝ) ≤ 128 := by exact_mod_cast m.isLt.le
        rw [← Real.cos_sub_two_pi]
        exact Real.cos_nonneg_of_neg_pi_div_two_le_of_le
          (by linarith [mul_le_mul_of_nonneg_left hl hpi.le])
          (by linarith [mul_le_mul_of_nonneg_left hh hpi.le])
    rwa [abs_of_nonneg hpos] at hm

private theorem cosQ50_accurate (n : ℕ) (m : Fin 128) (h : 2 ^ n * m.val % 128 = 0) :
    |2 ^ 50 * Real.cos (Real.pi * m.val / 64) - cosQ50 m| ≤ (radiusQ50 m : ℝ) := by
  induction n generalizing m with
  | zero =>
    rw [pow_zero, one_mul, Nat.mod_eq_of_lt m.isLt] at h
    have hm : m = 0 := Fin.ext h
    rw [hm, show cosQ50 0 = 2 ^ 50 by decide +kernel, show radiusQ50 0 = 0 by decide +kernel]
    norm_num
  | succ n ih =>
    apply cosQ50_step
    apply ih
    rw [doublePhase, Nat.mul_mod_mod, ← mul_assoc, ← pow_succ]
    exact h

private theorem cosQ30_accurate (m : Fin 128) :
    |(cosQ30 m : ℝ) / 2 ^ 30 - Real.cos (Real.pi * m.val / 64)| ≤ 1 / (2 * 2 ^ 30) := by
  have h := abs_le.mp (cosQ50_accurate 7 m (Nat.mul_mod_right 128 m.val))
  obtain ⟨_, _, _, hlo, hhi⟩ := cosQ50_certificate m
  have hl : (cosQ30 m : ℝ) * 2 ^ 20 - 2 ^ 19 ≤ (cosQ50 m : ℝ) - radiusQ50 m := by
    exact_mod_cast hlo
  have hu : (cosQ50 m : ℝ) + radiusQ50 m ≤ (cosQ30 m : ℝ) * 2 ^ 20 + 2 ^ 19 := by
    exact_mod_cast hhi
  rw [abs_le]
  constructor <;> linarith

theorem spectral_cos_q30_table_accurate (m : Fin 128) :
    |(cosQ30 m : ℝ) / 2 ^ 30 - Real.cos (Real.pi * m.val / 64)| ≤ 1 / (2 * 2 ^ 30) ∧
    |(sinQ30 m : ℝ) / 2 ^ 30 - Real.sin (Real.pi * m.val / 64)| ≤ 1 / (2 * 2 ^ 30) := by
  refine ⟨cosQ30_accurate m, ?_⟩
  have h := cosQ30_accurate ⟨(m.val + 96) % 128, Nat.mod_lt _ (by decide)⟩
  rw [cos_phase_mod, show Real.pi * ((m.val + 96 : ℕ) : ℝ) / 64 =
      Real.pi * m.val / 64 - Real.pi / 2 + 2 * Real.pi by push_cast; ring,
    Real.cos_add_two_pi, Real.cos_sub_pi_div_two] at h
  exact h

theorem spectral_concrete_table_spectral_error (c : Fin 64 → ℤ) (hc : ∀ i, |c i| ≤ 2)
    (k : Fin 32) :
    let err := ‖spectral_approx c cosQ30 sinQ30 k - spectral_exact c k‖
    err ≤ 128 * Real.sqrt 2 / (2 * 2 ^ 30) ∧ err < 1 / 1000 :=
  spectral_approximation c hc cosQ30 sinQ30
    (fun m => (spectral_cos_q30_table_accurate m).1)
    (fun m => (spectral_cos_q30_table_accurate m).2) k

theorem spectral_threshold_15_certified (c : Fin 64 → ℤ) (hc : ∀ i, |c i| ≤ 2)
    (k : Fin 32)
    (happrox : ‖spectral_approx c cosQ30 sinQ30 k‖ ≤ 15 - (1024 : ℝ) / 2 ^ 30) :
    ‖spectral_exact c k‖ ≤ 15 := by
  have herr := (spectral_concrete_table_spectral_error c hc k).1
  have hs : Real.sqrt 2 ≤ 2 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  have herr_small : ‖spectral_approx c cosQ30 sinQ30 k - spectral_exact c k‖ ≤
      (1024 : ℝ) / 2 ^ 30 := by
    calc
      ‖spectral_approx c cosQ30 sinQ30 k - spectral_exact c k‖
          ≤ 128 * Real.sqrt 2 / (2 * 2 ^ 30) := herr
      _ ≤ 128 * 2 / (2 * 2 ^ 30) := by gcongr
      _ ≤ (1024 : ℝ) / 2 ^ 30 := by norm_num
  have htri := norm_sub_le (spectral_approx c cosQ30 sinQ30 k)
    (spectral_approx c cosQ30 sinQ30 k - spectral_exact c k)
  rw [sub_sub_cancel] at htri
  linarith

theorem box2_difference_isUnit (c₁ c₂ : Fin 64 → ℤ)
    (h₁ : ∀ i, |c₁ i| ≤ 2) (h₂ : ∀ i, |c₂ i| ≤ 2) (hne : c₁ ≠ c₂) :
    IsUnit (negaOfIntCoeffs (q := Params.v1Modulus) c₁ - negaOfIntCoeffs (q := Params.v1Modulus) c₂) := by
  apply Params.nega64_isUnit
  · apply sub_ne_zero.mpr
    intro he
    apply hne
    funext i
    have hi := congrArg (fun x => (Nega.cf (ZMod Params.v1Modulus) 64 x i).valMinAbs) he
    simp only [cf_negaOfIntCoeffs] at hi
    rw [valMinAbs_intCast_of_mem_Icc (a := 2) (by decide) (abs_le.mp (h₁ i)),
        valMinAbs_intCast_of_mem_Icc (a := 2) (by decide) (abs_le.mp (h₂ i))] at hi
    exact hi
  · rw [negaOfIntCoeffs_sub]
    apply negaInfNorm_ofIntCoeffs_le
    intro i
    have h := (spectral_diff_linf_exact_invertible_bound c₁ c₂ fun j => ⟨h₁ j, h₂ j⟩).1 i
    rw [Pi.sub_apply]
    rw [Int.abs_eq_natAbs] at h
    exact_mod_cast h

noncomputable section

def oddRoot64 (k : Fin 64) : ℂ :=
  Complex.exp (↑(Real.pi * (2 * (k.val : ℝ) + 1) / 64) * Complex.I)

private theorem oddRoot64_pow_64 (k : Fin 64) : oddRoot64 k ^ 64 = -1 := by
  rw [oddRoot64, ← Complex.exp_nat_mul]
  have h : ((64 : ℕ) : ℂ) * (↑(Real.pi * (2 * (k.val : ℝ) + 1) / 64) * Complex.I) =
      ↑((2 * (k.val : ℝ) + 1) * Real.pi) * Complex.I := by
    push_cast; ring
  rw [h]
  apply Complex.ext
  · rw [Complex.exp_ofReal_mul_I_re, Complex.neg_re, Complex.one_re]
    have h1 : (2 * (k.val : ℝ) + 1) * Real.pi = Real.pi + (k.val : ℕ) * (2 * Real.pi) := by ring
    rw [h1, Real.cos_add_nat_mul_two_pi, Real.cos_pi]
  · rw [Complex.exp_ofReal_mul_I_im, Complex.neg_im, Complex.one_im]
    have h1 : (2 * (k.val : ℝ) + 1) * Real.pi = Real.pi + (k.val : ℕ) * (2 * Real.pi) := by ring
    rw [h1, Real.sin_add_nat_mul_two_pi, Real.sin_pi, neg_zero]

private theorem oddRoot64_mul_conj (k : Fin 64) (a b : Fin 64) :
    oddRoot64 k ^ a.val * starRingEnd ℂ (oddRoot64 k ^ b.val) =
      Complex.exp (↑(Real.pi * ((a.val : ℝ) - b.val) / 64) * Complex.I) *
        (Complex.exp (↑(2 * Real.pi * ((a.val : ℝ) - b.val) / 64) * Complex.I)) ^ k.val := by
  rw [oddRoot64, ← Complex.exp_nat_mul, ← Complex.exp_nat_mul, ← Complex.exp_conj,
    ← Complex.exp_nat_mul, ← Complex.exp_add, ← Complex.exp_add]
  congr 1
  simp only [map_mul, Complex.conj_ofReal, Complex.conj_I, map_natCast]
  push_cast
  ring

private theorem oddRoot64_orthogonality (a b : Fin 64) :
    (∑ k : Fin 64, oddRoot64 k ^ a.val * starRingEnd ℂ (oddRoot64 k ^ b.val)) =
      if a = b then (64 : ℂ) else 0 := by
  simp_rw [oddRoot64_mul_conj, ← Finset.mul_sum]
  by_cases hab : a = b
  · subst hab
    simp
  · simp only [hab, ite_false]
    set ω : ℂ := Complex.exp (↑(2 * Real.pi * ((a.val : ℝ) - b.val) / 64) * Complex.I)
    have hω64 : ω ^ 64 = 1 := by
      rw [← Complex.exp_nat_mul]
      have h : ((64 : ℕ) : ℂ) * (↑(2 * Real.pi * ((a.val : ℝ) - b.val) / 64) * Complex.I) =
          ↑(((a.val : ℤ) - b.val : ℤ) * (2 * Real.pi)) * Complex.I := by
        push_cast; ring
      rw [h]
      apply Complex.ext
      · rw [Complex.exp_ofReal_mul_I_re, Complex.one_re,
          show (((a.val : ℤ) - b.val : ℤ) : ℝ) * (2 * Real.pi) =
            0 + (((a.val : ℤ) - b.val : ℤ) : ℝ) * (2 * Real.pi) by ring,
          Real.cos_add_int_mul_two_pi, Real.cos_zero]
      · rw [Complex.exp_ofReal_mul_I_im, Complex.one_im,
          show (((a.val : ℤ) - b.val : ℤ) : ℝ) * (2 * Real.pi) =
            0 + (((a.val : ℤ) - b.val : ℤ) : ℝ) * (2 * Real.pi) by ring,
          Real.sin_add_int_mul_two_pi, Real.sin_zero]
    have hωne : ω ≠ 1 := by
      intro h1
      obtain ⟨m, hm⟩ := Complex.exp_eq_one_iff.mp h1
      have him := congrArg Complex.im hm
      simp only [Complex.mul_im, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
        Complex.I_re, Complex.I_im, Complex.intCast_re, Complex.intCast_im,
        Complex.re_ofNat, Complex.im_ofNat, mul_zero, mul_one, zero_mul,
        add_zero, sub_zero] at him
      have h2pi : (2 : ℝ) * Real.pi ≠ 0 := by positivity
      have hdiv : ((a.val : ℝ) - b.val) = 64 * (m : ℝ) := by
        have h2 : (2 * Real.pi) * (64 * (m : ℝ) - ((a.val : ℝ) - b.val)) = 0 := by linarith
        rcases mul_eq_zero.mp h2 with hzero | hz
        · exact absurd hzero h2pi
        · linarith
      have hint : (a.val : ℤ) - b.val = 64 * m := by exact_mod_cast hdiv
      have hlt : -64 < (a.val : ℤ) - b.val ∧ (a.val : ℤ) - b.val < 64 := by omega
      have hm0 : m = 0 := by omega
      have heq : a.val = b.val := by omega
      exact hab (Fin.ext heq)
    have hsum : (∑ k : Fin 64, ω ^ k.val) = 0 := by
      have hfin : (∑ k : Fin 64, ω ^ k.val) = ∑ k ∈ Finset.range 64, ω ^ k :=
        Fin.sum_univ_eq_sum_range (fun k => ω ^ k) 64
      rw [hfin, geom_sum_eq hωne, hω64, sub_self, zero_div]
    rw [hsum, mul_zero]

theorem oddRoot64_parseval (a : Fin 64 → ℂ) :
    (∑ k : Fin 64, ‖∑ j : Fin 64, a j * oddRoot64 k ^ j.val‖ ^ 2) =
      64 * ∑ j : Fin 64, ‖a j‖ ^ 2 := by
  have hcast :
      (((∑ k : Fin 64, ‖∑ j : Fin 64, a j * oddRoot64 k ^ j.val‖ ^ 2 : ℝ) : ℂ)) =
        (((64 * ∑ j : Fin 64, ‖a j‖ ^ 2 : ℝ) : ℂ)) := by
    push_cast
    have hlhs : ∀ k : Fin 64,
        ((‖∑ j : Fin 64, a j * oddRoot64 k ^ j.val‖ : ℂ) ^ 2) =
          (∑ i : Fin 64, a i * oddRoot64 k ^ i.val) *
            starRingEnd ℂ (∑ j : Fin 64, a j * oddRoot64 k ^ j.val) := fun k => by
      rw [Complex.mul_conj, Complex.normSq_eq_norm_sq]
      push_cast; rfl
    simp_rw [hlhs, map_sum, map_mul, Finset.sum_mul, Finset.mul_sum]
    have hswap :
        (∑ k : Fin 64, ∑ i : Fin 64, ∑ j : Fin 64,
            a i * oddRoot64 k ^ i.val * (starRingEnd ℂ (a j) * starRingEnd ℂ (oddRoot64 k ^ j.val))) =
        ∑ i : Fin 64, ∑ j : Fin 64, ∑ k : Fin 64,
            a i * oddRoot64 k ^ i.val * (starRingEnd ℂ (a j) * starRingEnd ℂ (oddRoot64 k ^ j.val)) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
    rw [hswap]
    calc
      (∑ i : Fin 64, ∑ j : Fin 64, ∑ k : Fin 64,
          a i * oddRoot64 k ^ i.val * (starRingEnd ℂ (a j) * starRingEnd ℂ (oddRoot64 k ^ j.val)))
          = ∑ i : Fin 64, ∑ j : Fin 64,
              (a i * starRingEnd ℂ (a j)) *
                (∑ k : Fin 64, oddRoot64 k ^ i.val * starRingEnd ℂ (oddRoot64 k ^ j.val)) := by
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => ?_
        ring
      _ = ∑ i : Fin 64, ∑ j : Fin 64,
            (a i * starRingEnd ℂ (a j)) * (if i = j then (64 : ℂ) else 0) := by
        simp_rw [oddRoot64_orthogonality]
      _ = ∑ i : Fin 64, (a i * starRingEnd ℂ (a i)) * 64 := by
        refine Finset.sum_congr rfl fun i _ => ?_
        simp
      _ = ∑ i : Fin 64, 64 * ((‖a i‖ : ℂ) ^ 2) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Complex.mul_conj, Complex.normSq_eq_norm_sq]
        push_cast; ring
  exact Complex.ofReal_injective hcast

def negaIntConv (c w : Fin 64 → ℤ) (m : Fin 64) : ℤ :=
  ∑ i : Fin 64, ∑ j : Fin 64, c i * w j * negaSign 64 i j m

private theorem sum_negaSign_oddRoot64 (k i j : Fin 64) :
    (∑ m : Fin 64, (negaSign 64 i j m : ℂ) * oddRoot64 k ^ m.val) =
      oddRoot64 k ^ (i.val + j.val) := by
  unfold negaSign
  rcases lt_or_ge (i.val + j.val) 64 with hlt | hge
  · have hmem : (⟨i.val + j.val, hlt⟩ : Fin 64) ∈ (Finset.univ : Finset (Fin 64)) := Finset.mem_univ _
    rw [Finset.sum_eq_single ⟨i.val + j.val, hlt⟩]
    · simp
    · intro m _ hm
      have hne1 : i.val + j.val ≠ m.val := fun he => hm (Fin.ext he.symm)
      have hne2 : i.val + j.val ≠ m.val + 64 := by omega
      simp [hne1, hne2]
    · intro h; exact absurd hmem h
  · have hlt' : i.val + j.val - 64 < 64 := by omega
    have hmem : (⟨i.val + j.val - 64, hlt'⟩ : Fin 64) ∈ (Finset.univ : Finset (Fin 64)) := Finset.mem_univ _
    rw [Finset.sum_eq_single ⟨i.val + j.val - 64, hlt'⟩]
    · have hite :
          (if i.val + j.val = i.val + j.val - 64 then (1 : ℤ)
           else if i.val + j.val = i.val + j.val - 64 + 64 then -1 else 0) = -1 := by
        split_ifs <;> omega
      rw [hite]
      simp only [Int.cast_neg, Int.cast_one, neg_mul, one_mul]
      rw [show i.val + j.val = 64 + (i.val + j.val - 64) by omega, pow_add,
        oddRoot64_pow_64, neg_one_mul, Nat.add_sub_cancel_left]
    · intro m _ hm
      have h1 : i.val + j.val ≠ m.val := by omega
      have h2 : i.val + j.val ≠ m.val + 64 := fun he => hm (Fin.ext (by dsimp; omega))
      simp [h1, h2]
    · intro h; exact absurd hmem h

theorem negaIntConv_eval_oddRoot64 (c w : Fin 64 → ℤ) (k : Fin 64) :
    (∑ m : Fin 64, (negaIntConv c w m : ℂ) * oddRoot64 k ^ m.val) =
      (∑ i : Fin 64, (c i : ℂ) * oddRoot64 k ^ i.val) *
        (∑ j : Fin 64, (w j : ℂ) * oddRoot64 k ^ j.val) := by
  simp only [negaIntConv, Int.cast_sum, Int.cast_mul, Finset.sum_mul]
  have hswap :
      (∑ m : Fin 64, ∑ i : Fin 64, ∑ j : Fin 64,
          (c i : ℂ) * (w j : ℂ) * (negaSign 64 i j m : ℂ) * oddRoot64 k ^ m.val) =
      ∑ i : Fin 64, ∑ j : Fin 64, ∑ m : Fin 64,
          (c i : ℂ) * (w j : ℂ) * (negaSign 64 i j m : ℂ) * oddRoot64 k ^ m.val := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_comm]
  rw [hswap]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  calc
    (∑ m : Fin 64, (c i : ℂ) * (w j : ℂ) * (negaSign 64 i j m : ℂ) * oddRoot64 k ^ m.val)
        = (c i : ℂ) * (w j : ℂ) *
            (∑ m : Fin 64, (negaSign 64 i j m : ℂ) * oddRoot64 k ^ m.val) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun m _ => by ring
    _ = (c i : ℂ) * (w j : ℂ) * oddRoot64 k ^ (i.val + j.val) := by
      rw [sum_negaSign_oddRoot64]
    _ = (c i : ℂ) * oddRoot64 k ^ i.val * ((w j : ℂ) * oddRoot64 k ^ j.val) := by
      rw [pow_add]; ring

private theorem oddRoot64_eval_upper_half (c : Fin 64 → ℤ) (k : Fin 64) :
    ∃ k' : Fin 32, ‖∑ j : Fin 64, (c j : ℂ) * oddRoot64 k ^ j.val‖ = ‖spectral_exact c k'‖ := by
  by_cases hk : k.val < 32
  · refine ⟨⟨k.val, hk⟩, ?_⟩
    rfl
  · refine ⟨⟨63 - k.val, by omega⟩, ?_⟩
    have hconj : oddRoot64 k = starRingEnd ℂ (spectral_root ⟨63 - k.val, by omega⟩) := by
      rw [oddRoot64, spectral_root, ← Complex.exp_conj]
      simp only [map_mul, Complex.conj_ofReal, Complex.conj_I]
      apply Complex.ext
      · rw [Complex.exp_ofReal_mul_I_re, show ↑(Real.pi * (2 * ((63 - k.val : ℕ) : ℝ) + 1) / 64) * -Complex.I =
            ↑(-(Real.pi * (2 * ((63 - k.val : ℕ) : ℝ) + 1) / 64)) * Complex.I by push_cast; ring,
          Complex.exp_ofReal_mul_I_re]
        have hang : Real.pi * (2 * (k.val : ℝ) + 1) / 64 =
            -(Real.pi * (2 * ((63 - k.val : ℕ) : ℝ) + 1) / 64) + 2 * Real.pi := by
          have hk' : ((63 - k.val : ℕ) : ℝ) = 63 - (k.val : ℝ) := by
            exact_mod_cast Nat.cast_sub (by omega : k.val ≤ 63)
          rw [hk']; ring
        rw [hang, Real.cos_add_two_pi]
      · rw [Complex.exp_ofReal_mul_I_im, show ↑(Real.pi * (2 * ((63 - k.val : ℕ) : ℝ) + 1) / 64) * -Complex.I =
            ↑(-(Real.pi * (2 * ((63 - k.val : ℕ) : ℝ) + 1) / 64)) * Complex.I by push_cast; ring,
          Complex.exp_ofReal_mul_I_im]
        have hang : Real.pi * (2 * (k.val : ℝ) + 1) / 64 =
            -(Real.pi * (2 * ((63 - k.val : ℕ) : ℝ) + 1) / 64) + 2 * Real.pi := by
          have hk' : ((63 - k.val : ℕ) : ℝ) = 63 - (k.val : ℝ) := by
            exact_mod_cast Nat.cast_sub (by omega : k.val ≤ 63)
          rw [hk']; ring
        rw [hang, Real.sin_add_two_pi]
    have hsum : (∑ j : Fin 64, (c j : ℂ) * oddRoot64 k ^ j.val) =
        starRingEnd ℂ (spectral_exact c ⟨63 - k.val, by omega⟩) := by
      rw [spectral_exact, map_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [map_mul, map_pow, map_intCast, hconj]
    rw [hsum, Complex.norm_conj]

theorem integer_spectral_l2_sq_bound (c w : Fin 64 → ℤ) {Γ : ℝ} (_hΓ : 0 ≤ Γ)
    (hspec : ∀ k : Fin 32, ‖spectral_exact c k‖ ≤ Γ) :
    (∑ m : Fin 64, (negaIntConv c w m : ℝ) ^ 2) ≤ Γ ^ 2 * ∑ j : Fin 64, (w j : ℝ) ^ 2 := by
  have h1 := oddRoot64_parseval (fun m => (negaIntConv c w m : ℂ))
  have h2 := oddRoot64_parseval (fun j => (w j : ℂ))
  have hnorm : ∀ (f : Fin 64 → ℤ),
      (∑ j : Fin 64, ‖(f j : ℂ)‖ ^ 2) = ∑ j : Fin 64, (f j : ℝ) ^ 2 := fun f => by
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Complex.norm_intCast, sq_abs]
  rw [hnorm (negaIntConv c w)] at h1
  rw [hnorm w] at h2
  have hle : (∑ k : Fin 64, ‖∑ m : Fin 64, (negaIntConv c w m : ℂ) * oddRoot64 k ^ m.val‖ ^ 2) ≤
      Γ ^ 2 * ∑ k : Fin 64, ‖∑ j : Fin 64, (w j : ℂ) * oddRoot64 k ^ j.val‖ ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    rw [negaIntConv_eval_oddRoot64, norm_mul, mul_pow]
    obtain ⟨k', hk'⟩ := oddRoot64_eval_upper_half c k
    have hc : ‖∑ i : Fin 64, (c i : ℂ) * oddRoot64 k ^ i.val‖ ≤ Γ := by
      rw [hk']; exact hspec k'
    have hcsq : ‖∑ i : Fin 64, (c i : ℂ) * oddRoot64 k ^ i.val‖ ^ 2 ≤ Γ ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hc 2
    exact mul_le_mul_of_nonneg_right hcsq (sq_nonneg _)
  rw [h1, h2] at hle
  linarith

def negaL2Sq (x : NegaQ Params.v1Modulus 64) : ℝ :=
  ∑ j : Fin 64, ((Nega.cf (ZMod Params.v1Modulus) 64 x j).valMinAbs : ℝ) ^ 2

def negaL2Norm (x : NegaQ Params.v1Modulus 64) : ℝ :=
  Real.sqrt (negaL2Sq x)

theorem negaL2Sq_nonneg (x : NegaQ Params.v1Modulus 64) : 0 ≤ negaL2Sq x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem negaL2Norm_nonneg (x : NegaQ Params.v1Modulus 64) : 0 ≤ negaL2Norm x :=
  Real.sqrt_nonneg _

private theorem abs_valMinAbs_intCast_le (z : ℤ) :
    |((z : ZMod Params.v1Modulus).valMinAbs : ℝ)| ≤ |(z : ℝ)| := by
  have hna : ((z : ZMod Params.v1Modulus).valMinAbs).natAbs ≤ z.natAbs := by
    by_cases hsmall : z.natAbs ≤ Params.v1Modulus / 2
    · have hle : 2 * (Params.v1Modulus / 2) + 1 ≤ Params.v1Modulus := by decide
      have hmem : -((Params.v1Modulus / 2 : ℕ) : ℤ) ≤ z ∧ z ≤ ((Params.v1Modulus / 2 : ℕ) : ℤ) := by
        omega
      rw [valMinAbs_intCast_of_mem_Icc hle hmem]
    · have hbound := ZMod.natAbs_valMinAbs_le (z : ZMod Params.v1Modulus)
      omega
  have hint : |(z : ZMod Params.v1Modulus).valMinAbs| ≤ |z| := by
    rw [Int.abs_eq_natAbs, Int.abs_eq_natAbs]
    exact_mod_cast hna
  exact_mod_cast hint

theorem modular_spectral_l2_bound (c : Fin 64 → ℤ) (w : NegaQ Params.v1Modulus 64)
    {Γ : ℝ} (hΓ : 0 ≤ Γ)
    (hspec : ∀ k : Fin 32, ‖spectral_exact c k‖ ≤ Γ) :
    negaL2Norm (negaOfIntCoeffs (q := Params.v1Modulus) c * w) ≤ Γ * negaL2Norm w := by
  let wInt : Fin 64 → ℤ := fun j => (Nega.cf (ZMod Params.v1Modulus) 64 w j).valMinAbs
  have hsq : negaL2Sq (negaOfIntCoeffs (q := Params.v1Modulus) c * w) ≤ Γ ^ 2 * negaL2Sq w := by
    calc
      negaL2Sq (negaOfIntCoeffs (q := Params.v1Modulus) c * w)
          ≤ ∑ m : Fin 64, (negaIntConv c wInt m : ℝ) ^ 2 := by
        refine Finset.sum_le_sum fun m _ => ?_
        have hcf : Nega.cf (ZMod Params.v1Modulus) 64
            (negaOfIntCoeffs (q := Params.v1Modulus) c * w) m =
            ((negaIntConv c wInt m : ℤ) : ZMod Params.v1Modulus) := by
          rw [Nega.cf_mul_eq_sum_negaSign]
          simp only [negaIntConv, Int.cast_sum, Int.cast_mul, cf_negaOfIntCoeffs]
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
          have hlift : ((wInt j : ℤ) : ZMod Params.v1Modulus) =
              Nega.cf (ZMod Params.v1Modulus) 64 w j := ZMod.coe_valMinAbs _
          rw [hlift]
        rw [hcf]
        have habs := abs_valMinAbs_intCast_le (negaIntConv c wInt m)
        have hsq' := pow_le_pow_left₀ (abs_nonneg _) habs 2
        simpa only [sq_abs] using hsq'
      _ ≤ Γ ^ 2 * ∑ j : Fin 64, (wInt j : ℝ) ^ 2 :=
        integer_spectral_l2_sq_bound c wInt hΓ hspec
      _ = Γ ^ 2 * negaL2Sq w := by simp [negaL2Sq, wInt]
  rw [negaL2Norm, negaL2Norm]
  rw [← Real.sqrt_sq hΓ, ← Real.sqrt_mul (sq_nonneg Γ)]
  exact Real.sqrt_le_sqrt hsq

theorem negaL2Norm_add_le (x y : NegaQ Params.v1Modulus 64) :
    negaL2Norm (x + y) ≤ negaL2Norm x + negaL2Norm y := by
  have hx : 0 ≤ negaL2Norm x := negaL2Norm_nonneg x
  have hy : 0 ≤ negaL2Norm y := negaL2Norm_nonneg y
  let ax : Fin 64 → ℝ := fun j => |((Nega.cf (ZMod Params.v1Modulus) 64 x j).valMinAbs : ℝ)|
  let ay : Fin 64 → ℝ := fun j => |((Nega.cf (ZMod Params.v1Modulus) 64 y j).valMinAbs : ℝ)|
  have haxsq : (∑ j : Fin 64, ax j ^ 2) = negaL2Sq x := by
    refine Finset.sum_congr rfl fun j _ => sq_abs _
  have haysq : (∑ j : Fin 64, ay j ^ 2) = negaL2Sq y := by
    refine Finset.sum_congr rfl fun j _ => sq_abs _
  have hpt : ∀ j : Fin 64,
      ((Nega.cf (ZMod Params.v1Modulus) 64 (x + y) j).valMinAbs : ℝ) ^ 2 ≤
        (ax j + ay j) ^ 2 := fun j => by
    have hsum : Nega.cf (ZMod Params.v1Modulus) 64 (x + y) j =
        (((Nega.cf (ZMod Params.v1Modulus) 64 x j).valMinAbs +
          (Nega.cf (ZMod Params.v1Modulus) 64 y j).valMinAbs : ℤ) : ZMod Params.v1Modulus) := by
      rw [map_add, Pi.add_apply, Int.cast_add, ZMod.coe_valMinAbs, ZMod.coe_valMinAbs]
    rw [hsum]
    have h1 := abs_valMinAbs_intCast_le
      ((Nega.cf (ZMod Params.v1Modulus) 64 x j).valMinAbs +
       (Nega.cf (ZMod Params.v1Modulus) 64 y j).valMinAbs)
    have h2 : |(((Nega.cf (ZMod Params.v1Modulus) 64 x j).valMinAbs +
        (Nega.cf (ZMod Params.v1Modulus) 64 y j).valMinAbs : ℤ) : ℝ)| ≤ ax j + ay j := by
      push_cast; exact abs_add_le _ _
    have hsq := pow_le_pow_left₀ (abs_nonneg _) (h1.trans h2) 2
    rwa [sq_abs] at hsq
  have hcs : (∑ j : Fin 64, ax j * ay j) ^ 2 ≤ negaL2Sq x * negaL2Sq y := by
    rw [← haxsq, ← haysq]
    exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ ax ay
  have hdot : (∑ j : Fin 64, ax j * ay j) ≤ negaL2Norm x * negaL2Norm y := by
    rw [negaL2Norm, negaL2Norm, ← Real.sqrt_mul (negaL2Sq_nonneg x)]
    exact Real.le_sqrt_of_sq_le hcs
  have hsq_le : negaL2Sq (x + y) ≤ (negaL2Norm x + negaL2Norm y) ^ 2 := by
    calc
      negaL2Sq (x + y)
          ≤ ∑ j : Fin 64, (ax j + ay j) ^ 2 := Finset.sum_le_sum fun j _ => hpt j
      _ = (∑ j : Fin 64, ax j ^ 2) + 2 * (∑ j : Fin 64, ax j * ay j) + (∑ j : Fin 64, ay j ^ 2) := by
        have hexp : ∀ j : Fin 64, (ax j + ay j) ^ 2 = ax j ^ 2 + 2 * (ax j * ay j) + ay j ^ 2 :=
          fun j => by ring
        simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum]
      _ = negaL2Sq x + 2 * (∑ j : Fin 64, ax j * ay j) + negaL2Sq y := by rw [haxsq, haysq]
      _ ≤ negaL2Sq x + 2 * (negaL2Norm x * negaL2Norm y) + negaL2Sq y := by linarith
      _ = (negaL2Norm x + negaL2Norm y) ^ 2 := by
        rw [add_sq, negaL2Norm, negaL2Norm, Real.sq_sqrt (negaL2Sq_nonneg x),
          Real.sq_sqrt (negaL2Sq_nonneg y)]
        ring
  rw [negaL2Norm]
  exact Real.sqrt_le_iff.mpr ⟨by linarith, hsq_le⟩

private theorem spectral_exact_sub_le (a b : Fin 64 → ℤ) {Γ : ℝ}
    (ha : ∀ k : Fin 32, ‖spectral_exact a k‖ ≤ Γ)
    (hb : ∀ k : Fin 32, ‖spectral_exact b k‖ ≤ Γ) (k : Fin 32) :
    ‖spectral_exact (a - b) k‖ ≤ 2 * Γ := by
  have heq : spectral_exact (a - b) k =
      spectral_exact a k - spectral_exact b k := by
    simp only [spectral_exact, Pi.sub_apply, Int.cast_sub, sub_mul, Finset.sum_sub_distrib]
  rw [heq]
  calc
    ‖spectral_exact a k - spectral_exact b k‖
        ≤ ‖spectral_exact a k‖ + ‖spectral_exact b k‖ := norm_sub_le _ _
    _ ≤ Γ + Γ := add_le_add (ha k) (hb k)
    _ = 2 * Γ := by ring

theorem euclidean_rewind_collision
    (c₁ c₂ c₃ : Fin 64 → ℤ)
    (w₁ w₂ w₃ : NegaQ Params.v1Modulus 64)
    {Γ G : ℝ} (hΓ : 0 ≤ Γ)
    (hc₁ : ∀ k : Fin 32, ‖spectral_exact c₁ k‖ ≤ Γ)
    (hc₂ : ∀ k : Fin 32, ‖spectral_exact c₂ k‖ ≤ Γ)
    (hc₃ : ∀ k : Fin 32, ‖spectral_exact c₃ k‖ ≤ Γ)
    (hw₁ : negaL2Norm w₁ ≤ G) (hw₂ : negaL2Norm w₂ ≤ G) (hw₃ : negaL2Norm w₃ ≤ G) :
    negaL2Norm ((negaOfIntCoeffs (q := Params.v1Modulus) c₃ -
                 negaOfIntCoeffs (q := Params.v1Modulus) c₂) * w₁ +
                (negaOfIntCoeffs (q := Params.v1Modulus) c₁ -
                 negaOfIntCoeffs (q := Params.v1Modulus) c₃) * w₂ +
                (negaOfIntCoeffs (q := Params.v1Modulus) c₂ -
                 negaOfIntCoeffs (q := Params.v1Modulus) c₁) * w₃) ≤
      6 * Γ * G := by
  have h1 : negaL2Norm ((negaOfIntCoeffs (q := Params.v1Modulus) c₃ -
      negaOfIntCoeffs (q := Params.v1Modulus) c₂) * w₁) ≤ 2 * Γ * G := by
    rw [negaOfIntCoeffs_sub]
    exact (modular_spectral_l2_bound (c₃ - c₂) w₁ (by linarith)
      (spectral_exact_sub_le c₃ c₂ hc₃ hc₂)).trans
      (mul_le_mul_of_nonneg_left hw₁ (by linarith))
  have h2 : negaL2Norm ((negaOfIntCoeffs (q := Params.v1Modulus) c₁ -
      negaOfIntCoeffs (q := Params.v1Modulus) c₃) * w₂) ≤ 2 * Γ * G := by
    rw [negaOfIntCoeffs_sub]
    exact (modular_spectral_l2_bound (c₁ - c₃) w₂ (by linarith)
      (spectral_exact_sub_le c₁ c₃ hc₁ hc₃)).trans
      (mul_le_mul_of_nonneg_left hw₂ (by linarith))
  have h3 : negaL2Norm ((negaOfIntCoeffs (q := Params.v1Modulus) c₂ -
      negaOfIntCoeffs (q := Params.v1Modulus) c₁) * w₃) ≤ 2 * Γ * G := by
    rw [negaOfIntCoeffs_sub]
    exact (modular_spectral_l2_bound (c₂ - c₁) w₃ (by linarith)
      (spectral_exact_sub_le c₂ c₁ hc₂ hc₁)).trans
      (mul_le_mul_of_nonneg_left hw₃ (by linarith))
  have ht1 := negaL2Norm_add_le
    ((negaOfIntCoeffs (q := Params.v1Modulus) c₃ - negaOfIntCoeffs (q := Params.v1Modulus) c₂) * w₁ +
     (negaOfIntCoeffs (q := Params.v1Modulus) c₁ - negaOfIntCoeffs (q := Params.v1Modulus) c₃) * w₂)
    ((negaOfIntCoeffs (q := Params.v1Modulus) c₂ - negaOfIntCoeffs (q := Params.v1Modulus) c₁) * w₃)
  have ht2 := negaL2Norm_add_le
    ((negaOfIntCoeffs (q := Params.v1Modulus) c₃ - negaOfIntCoeffs (q := Params.v1Modulus) c₂) * w₁)
    ((negaOfIntCoeffs (q := Params.v1Modulus) c₁ - negaOfIntCoeffs (q := Params.v1Modulus) c₃) * w₂)
  linarith

end

noncomputable def euclideanNorm (x : NegaQ Params.v1Modulus 64) : ℕ :=
  Nat.ceil (negaL2Norm x)

noncomputable def inducedOpNorm (c : NegaQ Params.v1Modulus 64) : ℕ :=
  sInf {k : ℕ | ∀ x : NegaQ Params.v1Modulus 64, euclideanNorm (c * x) ≤ k * euclideanNorm x}

theorem valMinAbs_neg_v1 (a : ZMod Params.v1Modulus) :
    (-a).valMinAbs = -a.valMinAbs := by
  have hle : 2 * (Params.v1Modulus / 2) + 1 ≤ Params.v1Modulus := by decide
  have hna : a.valMinAbs.natAbs ≤ Params.v1Modulus / 2 := ZMod.natAbs_valMinAbs_le a
  have hmem : -((Params.v1Modulus / 2 : ℕ) : ℤ) ≤ -a.valMinAbs ∧
      -a.valMinAbs ≤ ((Params.v1Modulus / 2 : ℕ) : ℤ) := by omega
  have hcast : ((-a.valMinAbs : ℤ) : ZMod Params.v1Modulus) = -a := by
    rw [Int.cast_neg, ZMod.coe_valMinAbs]
  rw [← hcast]
  exact valMinAbs_intCast_of_mem_Icc hle hmem

private theorem negaL2Norm_zero : negaL2Norm 0 = 0 := by
  simp [negaL2Norm, negaL2Sq]

private theorem negaL2Norm_neg (x : NegaQ Params.v1Modulus 64) : negaL2Norm (-x) = negaL2Norm x := by
  simp only [negaL2Norm, negaL2Sq]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [map_neg, Pi.neg_apply, valMinAbs_neg_v1, Int.cast_neg, neg_sq]

private theorem euclideanNorm_zero : euclideanNorm 0 = 0 := by
  simp [euclideanNorm, negaL2Norm_zero]

private theorem euclideanNorm_neg (x : NegaQ Params.v1Modulus 64) :
    euclideanNorm (-x) = euclideanNorm x := by
  simp [euclideanNorm, negaL2Norm_neg]

private theorem euclideanNorm_add_le (x y : NegaQ Params.v1Modulus 64) :
    euclideanNorm (x + y) ≤ euclideanNorm x + euclideanNorm y := by
  unfold euclideanNorm
  refine Nat.ceil_le.mpr ?_
  calc
    negaL2Norm (x + y) ≤ negaL2Norm x + negaL2Norm y := negaL2Norm_add_le x y
    _ ≤ (Nat.ceil (negaL2Norm x) : ℝ) + (Nat.ceil (negaL2Norm y) : ℝ) :=
      add_le_add (Nat.le_ceil _) (Nat.le_ceil _)
    _ = ((Nat.ceil (negaL2Norm x) + Nat.ceil (negaL2Norm y) : ℕ) : ℝ) := by push_cast; rfl

theorem negaOfIntCoeffs_valMinAbs (c : NegaQ Params.v1Modulus 64) :
    negaOfIntCoeffs (q := Params.v1Modulus)
      (fun j => (Nega.cf (ZMod Params.v1Modulus) 64 c j).valMinAbs) = c := by
  apply (Nega.cf (ZMod Params.v1Modulus) 64).injective
  rw [cf_negaOfIntCoeffs]
  funext j
  exact ZMod.coe_valMinAbs _

private theorem euclideanNorm_mul_le_of_spectral (c : Fin 64 → ℤ) (Γ : ℕ)
    (hspec : ∀ m : Fin 32, ‖spectral_exact c m‖ ≤ (Γ : ℝ))
    (x : NegaQ Params.v1Modulus 64) :
    euclideanNorm (negaOfIntCoeffs (q := Params.v1Modulus) c * x) ≤ Γ * euclideanNorm x := by
  unfold euclideanNorm
  refine Nat.ceil_le.mpr ?_
  calc
    negaL2Norm (negaOfIntCoeffs (q := Params.v1Modulus) c * x)
        ≤ (Γ : ℝ) * negaL2Norm x := modular_spectral_l2_bound c x (Nat.cast_nonneg Γ) hspec
    _ ≤ (Γ : ℝ) * (Nat.ceil (negaL2Norm x) : ℝ) :=
        mul_le_mul_of_nonneg_left (Nat.le_ceil _) (Nat.cast_nonneg Γ)
    _ = ((Γ * Nat.ceil (negaL2Norm x) : ℕ) : ℝ) := by push_cast; rfl

private theorem spectral_root_norm_eq_one (m : Fin 32) : ‖spectral_root m‖ = 1 := by
  unfold spectral_root
  exact Complex.norm_exp_ofReal_mul_I _

theorem spectral_exact_norm_le_bound (c : Fin 64 → ℤ) (B : ℕ)
    (hB : ∀ j : Fin 64, (c j).natAbs ≤ B) (m : Fin 32) :
    ‖spectral_exact c m‖ ≤ ((64 * B : ℕ) : ℝ) := by
  rw [spectral_exact]
  refine (norm_sum_le _ _).trans ?_
  have hterm : ∀ j : Fin 64, ‖(c j : ℂ) * spectral_root m ^ j.val‖ ≤ (B : ℝ) := fun j => by
    rw [norm_mul, norm_pow, spectral_root_norm_eq_one, one_pow, mul_one, Complex.norm_intCast,
      ← Int.cast_abs, Int.abs_eq_natAbs]
    exact Nat.cast_le.mpr (hB j)
  calc
    (∑ j : Fin 64, ‖(c j : ℂ) * spectral_root m ^ j.val‖)
        ≤ ∑ _j : Fin 64, (B : ℝ) := Finset.sum_le_sum fun j _ => hterm j
    _ = ((64 * B : ℕ) : ℝ) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_mul,
          Nat.cast_ofNat]

private theorem inducedOpNorm_set_nonempty (c : NegaQ Params.v1Modulus 64) :
    ({k : ℕ | ∀ x : NegaQ Params.v1Modulus 64, euclideanNorm (c * x) ≤ k * euclideanNorm x}).Nonempty := by
  let cInt : Fin 64 → ℤ := fun j => (Nega.cf (ZMod Params.v1Modulus) 64 c j).valMinAbs
  refine ⟨64 * (Params.v1Modulus / 2), fun x => ?_⟩
  rw [← negaOfIntCoeffs_valMinAbs c]
  exact euclideanNorm_mul_le_of_spectral cInt (64 * (Params.v1Modulus / 2))
    (spectral_exact_norm_le_bound cInt (Params.v1Modulus / 2) fun j => ZMod.natAbs_valMinAbs_le _) x

private theorem inducedOpNorm_mul_spec (c x : NegaQ Params.v1Modulus 64) :
    euclideanNorm (c * x) ≤ inducedOpNorm c * euclideanNorm x :=
  Nat.sInf_mem (inducedOpNorm_set_nonempty c) x

noncomputable def euclideanNormModel : NormModel (NegaQ Params.v1Modulus 64) where
  norm := euclideanNorm
  opNorm := inducedOpNorm
  norm_zero := euclideanNorm_zero
  norm_neg := euclideanNorm_neg
  norm_add_le := euclideanNorm_add_le
  norm_mul_le := inducedOpNorm_mul_spec
  opNorm_one_le := Nat.sInf_le fun x => by simp
  opNorm_add_le a b := Nat.sInf_le fun x => by
    calc
      euclideanNorm ((a + b) * x) = euclideanNorm (a * x + b * x) := by rw [add_mul]
      _ ≤ euclideanNorm (a * x) + euclideanNorm (b * x) := euclideanNorm_add_le _ _
      _ ≤ inducedOpNorm a * euclideanNorm x + inducedOpNorm b * euclideanNorm x :=
          add_le_add (inducedOpNorm_mul_spec a x) (inducedOpNorm_mul_spec b x)
      _ = (inducedOpNorm a + inducedOpNorm b) * euclideanNorm x := by ring
  opNorm_neg a := by
    unfold inducedOpNorm
    congr 1
    ext k
    simp only [Set.mem_ofPred_eq, neg_mul, euclideanNorm_neg]
  opNorm_mul_le a b := Nat.sInf_le fun x => by
    calc
      euclideanNorm ((a * b) * x) = euclideanNorm (a * (b * x)) := by rw [mul_assoc]
      _ ≤ inducedOpNorm a * euclideanNorm (b * x) := inducedOpNorm_mul_spec a (b * x)
      _ ≤ inducedOpNorm a * (inducedOpNorm b * euclideanNorm x) :=
          Nat.mul_le_mul_left _ (inducedOpNorm_mul_spec b x)
      _ = (inducedOpNorm a * inducedOpNorm b) * euclideanNorm x := by ring

theorem euclideanNorm_le_of_coeff_bound (x : NegaQ Params.v1Modulus 64) (B : ℕ)
    (h : ∀ i : Fin 64, (Nega.cf (ZMod Params.v1Modulus) 64 x i).valMinAbs.natAbs ≤ B) :
    euclideanNormModel.norm x ≤ 8 * B := by
  apply Nat.ceil_le.mpr
  apply (Real.sqrt_le_iff).mpr
  refine ⟨by positivity, ?_⟩
  calc
    negaL2Sq x ≤ ∑ _i : Fin 64, (B : ℝ) ^ 2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [← sq_abs, ← Int.cast_abs, Int.abs_eq_natAbs, Int.cast_natCast]
      exact pow_le_pow_left₀ (by positivity) (Nat.cast_le.mpr (h i)) 2
    _ = ((8 * B : ℕ) : ℝ) ^ 2 := by simp; ring

theorem inducedOpNorm_le_of_spectral (c : Fin 64 → ℤ) (Γ : ℕ)
    (hspec : ∀ m : Fin 32, ‖spectral_exact c m‖ ≤ (Γ : ℝ)) :
    euclideanNormModel.opNorm (negaOfIntCoeffs (q := Params.v1Modulus) c) ≤ Γ :=
  Nat.sInf_le (euclideanNorm_mul_le_of_spectral c Γ hspec)

end ProtogaLattice.Math
