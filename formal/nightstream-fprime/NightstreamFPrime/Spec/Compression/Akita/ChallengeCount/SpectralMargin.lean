import NightstreamFPrime.Spec.Compression.Akita.KeptTail
import Mathlib.Analysis.SpecialFunctions.Complex.Arg
import Mathlib.Algebra.Order.Round

/-! A challenge that the widened filter rejects at the frequency 0 has a spectral value outside
the radius `T − 1/1024` (Akita (288)), and a complex number outside a radius has a projection
above `radius·cos(π/10)` on one of 10 rays. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.FourierMargin

open TrigTable
open Finset

variable {d : ℕ} [NeZero d]

noncomputable def angle (d k j : ℕ) : ℝ :=
  Real.pi * (((2 * k + 1) * j % (2 * d) : ℕ) : ℝ) / d

noncomputable def component (wave : ℝ → ℝ) (c : Rq d) (k : ℕ) : ℝ :=
  ∑ j ∈ range d, ((coeff c j).valMinAbs : ℝ) * wave (angle d k j)

theorem component_close (c : Rq d) (k : ℕ) (wave : ℝ → ℝ) (value : ℕ → ℤ)
    (scale error : ℕ)
    (close : ∀ t < 2 * d, |(value t : ℝ) - scale * wave (Real.pi * t / d)| ≤ error) :
    |((∑ j ∈ range d, (coeff c j).valMinAbs * value ((2 * k + 1) * j % (2 * d)) : ℤ) : ℝ) -
      scale * component wave c k| ≤ (normOne c : ℝ) * error := by
  rw [component, normOne, Nat.cast_sum, Int.cast_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  simp only [Int.cast_mul, magnitude, Nat.cast_natAbs, Int.cast_abs, angle]
  rw [show ((coeff c j).valMinAbs : ℝ) * (value ((2 * k + 1) * j % (2 * d)) : ℝ) -
      (scale : ℝ) * (((coeff c j).valMinAbs : ℝ) *
        wave (Real.pi * ↑((2 * k + 1) * j % (2 * d)) / d)) =
      ((coeff c j).valMinAbs : ℝ) *
        (value ((2 * k + 1) * j % (2 * d)) - scale *
          wave (Real.pi * ↑((2 * k + 1) * j % (2 * d)) / d)) by ring, abs_mul]
  exact mul_le_mul_of_nonneg_left (close _ (Nat.mod_lt _ (by have := NeZero.pos d; omega)))
    (abs_nonneg _)

theorem square_bound {x y a b r s t : ℝ}
    (s_nonneg : 0 ≤ s) (r_nonneg : 0 ≤ r)
    (inner : x ^ 2 + y ^ 2 ≤ s ^ 2) (left : |a - x| ≤ r) (right : |b - y| ≤ r)
    (gap : s + 4 * r ≤ t) :
    (|a| + r) ^ 2 + (|b| + r) ^ 2 ≤ t ^ 2 := by
  have ax : |x| ≤ s := by
    apply (sq_le_sq₀ (abs_nonneg _) s_nonneg).mp
    rw [sq_abs]
    nlinarith [sq_nonneg y]
  have ay : |y| ≤ s := by
    apply (sq_le_sq₀ (abs_nonneg _) s_nonneg).mp
    rw [sq_abs]
    nlinarith [sq_nonneg x]
  have closeA : |a| + r ≤ |x| + 2 * r := by
    have tri := abs_sub_le a x 0
    simp only [sub_zero] at tri
    linarith
  have closeB : |b| + r ≤ |y| + 2 * r := by
    have tri := abs_sub_le b y 0
    simp only [sub_zero] at tri
    linarith
  have first := (sq_le_sq₀ (add_nonneg (abs_nonneg _) r_nonneg) (by positivity)).mpr closeA
  have second := (sq_le_sq₀ (add_nonneg (abs_nonneg _) r_nonneg) (by positivity)).mpr closeB
  have middle : (|x| + 2 * r)^2 + (|y| + 2 * r)^2 ≤ (s + 4 * r)^2 := by
    have lx := mul_le_mul_of_nonneg_right ax r_nonneg
    have ly := mul_le_mul_of_nonneg_right ay r_nonneg
    rw [add_sq, add_sq, sq_abs, sq_abs]
    nlinarith [sq_nonneg r]
  exact (add_le_add first second).trans (middle.trans
    ((sq_le_sq₀ (by positivity) ((by positivity : 0 ≤ s + 4 * r).trans gap)).mpr gap))

theorem passes_of_square (table : TrigTable) (accurate : table.Accurate d)
    (threshold : ℕ) {bound : ℝ} (nonneg : 0 ≤ bound) (c : Rq d) (k : ℕ)
    (within : component Real.cos c k ^ 2 + component Real.sin c k ^ 2 ≤ bound ^ 2)
    (gap : 4 * ((normOne c : ℝ) * table.error) + bound * table.scale ≤ threshold * table.scale) :
    table.Passes threshold c k := by
  have re : |(table.real c k : ℝ) - table.scale * component Real.cos c k| ≤
      (normOne c : ℝ) * table.error :=
    component_close c k Real.cos table.cos table.scale table.error (fun t ht => (accurate t ht).1)
  have im : |(table.imaginary c k : ℝ) - table.scale * component Real.sin c k| ≤
      (normOne c : ℝ) * table.error :=
    component_close c k Real.sin table.sin table.scale table.error (fun t ht => (accurate t ht).2)
  have sum : ((table.scale : ℝ) * component Real.cos c k)^2 +
      ((table.scale : ℝ) * component Real.sin c k)^2 ≤ ((table.scale : ℝ) * bound)^2 := by
    simp only [mul_pow, ← mul_add]
    exact mul_le_mul_of_nonneg_left within (sq_nonneg _)
  have square := square_bound (mul_nonneg (by positivity) nonneg) (by positivity) sum re im
    (by
      calc
        (table.scale : ℝ) * bound + 4 * ((normOne c : ℝ) * table.error) =
            4 * ((normOne c : ℝ) * table.error) + bound * table.scale := by ring
        _ ≤ _ := gap)
  have cast : (table.upper c k : ℝ) ≤ (threshold : ℝ)^2 * (table.scale : ℝ)^2 := by
    unfold TrigTable.upper
    push_cast
    rw [add_sq, add_sq, sq_abs, sq_abs, mul_pow] at square
    linarith only [square]
  unfold Passes
  exact_mod_cast cast

omit [NeZero d] in
theorem accurate_widen {table : TrigTable} (accurate : table.Accurate d) :
    (table.widen 1).Accurate d := by
  intro t ht
  have grow : (table.error : ℝ) ≤ ((table.widen 1).error : ℝ) := by
    exact_mod_cast Nat.le_succ table.error
  exact ⟨(accurate t ht).1.trans grow, (accurate t ht).2.trans grow⟩

theorem widened_passes_128 {c : Rq 128} (inside : c ∈ SparseFamily 128 31 0)
    (within : component Real.cos c 0 ^ 2 + component Real.sin c 0 ^ 2 ≤ (13 - 1/1024) ^ 2) :
    ((code 128 48).widen 1).Passes 13 c 0 := by
  apply passes_of_square _ (accurate_widen (code_accurate (by decide) (by decide))) 13
    (by norm_num) c 0 within
  simp only [normOne_of_mem inside, widen, TrigTable.code, TrigBuild.epsRoot_eq.2]
  norm_num

def Exceeds (T : ℝ) (c : Rq d) (k : ℕ) : Prop :=
  T ^ 2 < component Real.cos c k ^ 2 + component Real.sin c k ^ 2

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.FourierMargin

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.FourierRays

noncomputable def projection (z : ℂ) (theta : ℝ) : ℝ :=
  z.re * Real.cos theta + z.im * Real.sin theta

theorem ten_rays (z : ℂ) :
    ∃ j : Fin 10, ‖z‖ * Real.cos (Real.pi / 10) ≤ projection z (j.val * (Real.pi / 5)) := by
  by_cases zero : z = 0
  · exact ⟨0, by simp [zero, projection]⟩
  let step : ℝ := Real.pi / 5
  have step_pos : 0 < step := by dsimp [step]; positivity
  let n := round (z.arg / step)
  have rounded : |z.arg - (n : ℝ) * step| ≤ Real.pi / 10 := by
    calc
      |z.arg - (n : ℝ) * step| = |(z.arg / step - (n : ℝ)) * step| := by
        rw [sub_mul, div_mul_cancel₀ _ step_pos.ne']
      _ = |z.arg / step - (n : ℝ)| * step := by rw [abs_mul, abs_of_nonneg step_pos.le]
      _ ≤ (1 / 2) * step := mul_le_mul_of_nonneg_right (abs_sub_round (z.arg / step)) step_pos.le
      _ = Real.pi / 10 := by dsimp [step]; ring
  have direction := Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg (z.arg - (n : ℝ) * step))
    (by linarith only [Real.pi_pos] : Real.pi / 10 ≤ Real.pi) rounded
  rw [Real.cos_abs] at direction
  have pol : ‖z‖ * Real.cos (z.arg - (n : ℝ) * step) = projection z ((n : ℝ) * step) := by
    have nz := norm_ne_zero_iff.mpr zero
    rw [Real.cos_sub, projection, Complex.cos_arg zero, Complex.sin_arg]
    field_simp [nz]
  have inequality := mul_le_mul_of_nonneg_left direction (norm_nonneg z)
  rw [pol] at inequality
  have lo := Int.emod_nonneg n (show (10 : ℤ) ≠ 0 by decide)
  have hi := Int.emod_lt_of_pos n (show (0 : ℤ) < 10 by decide)
  let j : Fin 10 := ⟨(n % 10).toNat, by omega⟩
  refine ⟨j, ?_⟩
  have eq : (n : ℝ) * step = (j.val : ℝ) * step + ((n / 10 : ℤ) : ℝ) * (2 * Real.pi) := by
    have split := Int.emod_add_mul_ediv n 10
    have cast : ((j.val : ℕ) : ℤ) = n % 10 := Int.toNat_of_nonneg lo
    have jcast : (j.val : ℝ) = ((n % 10 : ℤ) : ℝ) := by exact_mod_cast cast
    rw [jcast]
    have splitR : ((n % 10 : ℤ) : ℝ) + 10 * ((n / 10 : ℤ) : ℝ) = (n : ℝ) := by
      exact_mod_cast split
    calc
      (n : ℝ) * step = (((n % 10 : ℤ) : ℝ) + 10 * ((n / 10 : ℤ) : ℝ)) * step := by rw [splitR]
      _ = _ := by dsimp [step]; ring
  rw [eq, projection, Real.cos_add_int_mul_two_pi, Real.sin_add_int_mul_two_pi] at inequality
  exact inequality

theorem exceeds_projection {z : ℂ} {bound : ℝ}
    (exceeds : bound ^ 2 < z.re ^ 2 + z.im ^ 2) :
    ∃ j : Fin 10, bound * Real.cos (Real.pi / 10) < projection z (j.val * (Real.pi / 5)) := by
  have square : bound ^ 2 < ‖z‖ ^ 2 := by
    rw [Complex.sq_norm, Complex.normSq_apply]
    nlinarith only [exceeds]
  have radius : bound < ‖z‖ := by
    by_contra! large
    exact (not_lt_of_ge ((sq_le_sq₀ (norm_nonneg z) ((norm_nonneg z).trans large)).mpr large)) square
  have positive : 0 < Real.cos (Real.pi / 10) :=
    Real.cos_pos_of_mem_Ioo ⟨by linarith only [Real.pi_pos], by linarith only [Real.pi_pos]⟩
  obtain ⟨j, projected⟩ := ten_rays z
  exact ⟨j, (mul_lt_mul_of_pos_right radius positive).trans_le projected⟩

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.FourierRays

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.FourierMargin

open Finset
open FourierRays

variable {d : ℕ} [NeZero d]

noncomputable def Fourier (c : Rq d) (k : ℕ) : ℂ :=
  ⟨component Real.cos c k, component Real.sin c k⟩

theorem projection_fourier (c : Rq d) (k : ℕ) (theta : ℝ) :
    projection (Fourier c k) theta =
      ∑ j ∈ range d, ((coeff c j).valMinAbs : ℝ) * Real.cos (angle d k j - theta) := by
  simp only [projection, Fourier, component, sum_mul, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rw [Real.cos_sub]
  ring

theorem exceeds_in_ten_rays {T : ℝ} {c : Rq d} {k : ℕ} (exceeds : Exceeds T c k) :
    ∃ r : Fin 10, T * Real.cos (Real.pi / 10) <
      ∑ j ∈ range d, ((coeff c j).valMinAbs : ℝ) *
        Real.cos (angle d k j - r.val * (Real.pi / 5)) := by
  obtain ⟨r, h⟩ := exceeds_projection (z := Fourier c k) exceeds
  rw [projection_fourier c k] at h
  exact ⟨r, h⟩

theorem exceeds_rounded_projection {T : ℝ} {c : Rq d} {k scale : ℕ}
    (exceeds : Exceeds T c k) (scalePositive : 0 < scale) (cutoff : ℤ)
    (cutoffBound : (cutoff : ℝ) ≤ scale * (T * Real.cos (Real.pi / 10)))
    (weights : Fin 10 → ℕ → ℤ → ℤ)
    (upper : ∀ (r : Fin 10) (j : ℕ), j < d →
      (scale : ℝ) * (((coeff c j).valMinAbs : ℝ) *
        Real.cos (angle d k j - r.val * (Real.pi / 5))) ≤
        (weights r j (coeff c j).valMinAbs : ℝ)) :
    ∃ r : Fin 10, cutoff < ∑ j ∈ range d, weights r j (coeff c j).valMinAbs := by
  obtain ⟨r, better⟩ := exceeds_in_ten_rays exceeds
  have larger := mul_lt_mul_of_pos_left better (Nat.cast_pos.mpr scalePositive : (0 : ℝ) < scale)
  have upperSum : (scale : ℝ) * ∑ j ∈ range d, ((coeff c j).valMinAbs : ℝ) *
      Real.cos (angle d k j - r.val * (Real.pi / 5)) ≤
      ((∑ j ∈ range d, weights r j (coeff c j).valMinAbs : ℤ) : ℝ) := by
    rw [Finset.mul_sum, Int.cast_sum]
    exact Finset.sum_le_sum fun j hj => upper r j (Finset.mem_range.mp hj)
  exact ⟨r, by exact_mod_cast (cutoffBound.trans_lt (larger.trans_le upperSum))⟩

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.FourierMargin
