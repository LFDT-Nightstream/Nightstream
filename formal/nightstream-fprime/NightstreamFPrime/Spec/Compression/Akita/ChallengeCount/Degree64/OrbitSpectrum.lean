import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.OrbitArc
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.OrbitShift
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.SpectralMargin

/-! The spectral value `c(ζ_0)` of an assignment of the degree 64 (Akita (287)) and its
projection on each rotation. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitMass

open Histogram OrbitShift FourierMargin FourierRays
open Finset
open scoped Classical

attribute [local irreducible] assignments

noncomputable def spectrum (f : Fin 64 → Digit) : ℂ :=
  ∑ j : Fin 64, (digitValue (f j):ℂ) *
    Complex.exp (((Real.pi*j.val/64 : ℝ) : ℂ) * Complex.I)

theorem spectrum_re (f : Fin 64 → Digit) :
    (spectrum f).re = ∑ j : Fin 64, (digitValue (f j):ℝ)*Real.cos (Real.pi*j.val/64) := by
  rw [spectrum, Complex.re_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [← Complex.ofReal_intCast, Complex.re_ofReal_mul, Complex.exp_ofReal_mul_I_re]

theorem spectrum_im (f : Fin 64 → Digit) :
    (spectrum f).im = ∑ j : Fin 64, (digitValue (f j):ℝ)*Real.sin (Real.pi*j.val/64) := by
  rw [spectrum, Complex.im_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [← Complex.ofReal_intCast, Complex.im_ofReal_mul, Complex.exp_ofReal_mul_I_im]

theorem spectrum_projection (f : Fin 64 → Digit) (k : Fin 128) :
    projection (spectrum f) (k.val*OrbitArc.step) = realScore k f := by
  rw [projection, spectrum_re, spectrum_im, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
  unfold realScore
  refine sum_congr rfl fun j _ => ?_
  have angle : Real.pi*((j.val:ℝ)-k.val)/64 = Real.pi*j.val/64 - k.val*OrbitArc.step := by
    unfold OrbitArc.step
    ring
  rw [angle, Real.cos_sub]
  ring

theorem spectrum_radius {f : Fin 64 → Digit} (inside : f ∈ assignments 64 31 11) :
    ‖spectrum f‖ ≤ 53 := by
  have mag (a : Digit) : |(digitValue a : ℝ)| = (one a : ℝ)+2*(two a : ℝ) := by
    fin_cases a <;> norm_num [digitValue,one,two]
  have counts : countOne f = 31 ∧ countTwo f = 11 := by
    rw [assignments, mem_filter] at inside
    exact inside.2
  obtain ⟨h1,h2⟩ := counts
  calc
    _ ≤ ∑ j : Fin 64, ‖(digitValue (f j):ℂ) *
      Complex.exp (((Real.pi*j.val/64 : ℝ) : ℂ) * Complex.I)‖ :=
      norm_sum_le univ (fun j : Fin 64 => (digitValue (f j):ℂ) *
        Complex.exp (((Real.pi*j.val/64 : ℝ) : ℂ) * Complex.I))
    _ = ∑ j : Fin 64, ((one (f j) : ℝ) + 2 * (two (f j) : ℝ)) := by
      simp only [norm_mul, Complex.norm_intCast, Complex.norm_exp_ofReal_mul_I,mul_one,mag]
    _ = _ := by
      simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← Nat.cast_sum]
      rw [← countOne,← countTwo,h1,h2]
      norm_num

theorem projection_cos (z : ℂ) (θ : ℝ) :
    projection z θ = ‖z‖*Real.cos (z.arg-θ) := by
  by_cases zero : z=0
  · simp [zero, projection]
  have nz := norm_ne_zero_iff.mpr zero
  rw [projection,Real.cos_sub,Complex.cos_arg zero,Complex.sin_arg]
  field_simp [nz]

theorem hits_card (f : Fin 64 → Digit) (threshold : ℝ) :
    (orbitHits threshold f).card =
      (OrbitArc.hits ((spectrum f).arg/OrbitArc.step) ‖spectrum f‖ threshold).card := by
  congr 1
  ext k
  simp only [orbitHits, mem_filter, mem_univ, true_and, OrbitArc.mem_hits,
    ← spectrum_projection,projection_cos]
  rw [sub_mul,div_mul_cancel₀ _ OrbitArc.step_pos.ne']

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitMass
