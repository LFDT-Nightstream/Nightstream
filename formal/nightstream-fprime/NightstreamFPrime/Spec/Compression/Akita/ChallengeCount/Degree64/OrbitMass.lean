import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.OrbitThreshold
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.OrbitSpectrum

/-! A challenge of the family `(31, 11)` that the widened filter rejects at the frequency 0 has
a spectral value outside the radius `18 − 1/1024`. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitMass

open Histogram OrbitShift FourierMargin FourierRays
open Finset
open scoped Classical

attribute [local irreducible] assignments orbitHits tail OrbitArc.hits

open OrbitThreshold

theorem spectrumCharge (f : Fin 64 → Digit) (inside : f ∈ assignments 64 31 11) :
    (if margin < ‖spectrum f‖ then 55 else 0) + 3 * (orbitHits s f).card ≤
      5 * (orbitHits t f).card := by
  simpa only [← hits_card f s, ← hits_card f t] using
    orbit_charge ((spectrum f).arg / OrbitArc.step) ‖spectrum f‖
      (norm_nonneg _) (spectrum_radius inside)

theorem ring_components {c : Rq 64} (inside : c ∈ SparseFamily 64 31 11) :
    (spectrum (digits c)).re = component Real.cos c 0 ∧
      (spectrum (digits c)).im = component Real.sin c 0 := by
  constructor
  · rw [spectrum_re, component, ← Fin.sum_univ_eq_sum_range]
    refine sum_congr rfl fun j _ => ?_
    rw [value_digits inside]
    simp [angle, Nat.mod_eq_of_lt (show j.val < 2*64 by omega)]
  · rw [spectrum_im, component, ← Fin.sum_univ_eq_sum_range]
    refine sum_congr rfl fun j _ => ?_
    rw [value_digits inside]
    simp [angle, Nat.mod_eq_of_lt (show j.val < 2*64 by omega)]

theorem widened_passes_64 {c : Rq 64} (inside : c ∈ SparseFamily 64 31 11)
    (within : component Real.cos c 0 ^ 2 + component Real.sin c 0 ^ 2 ≤ (18 - 1/1024) ^ 2) :
    ((TrigTable.code 64 48).widen 1).Passes 18 c 0 := by
  apply passes_of_square _ (accurate_widen (TrigTable.code_accurate (by decide) (by decide))) 18
    (by norm_num) c 0 within
  simp only [normOne_of_mem inside, TrigTable.widen, TrigTable.code, TrigBuild.epsRoot_eq.1]
  norm_num

theorem ring_failure_radius {c : Rq 64} (inside : c ∈ SparseFamily 64 31 11)
    (fail : ¬ ((TrigTable.code 64 48).widen 1).Passes 18 c 0) : margin < ‖spectrum (digits c)‖ := by
  by_contra! short
  have squares := (sq_le_sq₀ (norm_nonneg _) (by norm_num [margin])).mpr short
  rw [Complex.sq_norm, Complex.normSq_apply] at squares
  obtain ⟨real,imaginary⟩ := ring_components inside
  rw [real, imaginary] at squares
  apply fail (widened_passes_64 inside ?_)
  unfold margin at squares
  nlinarith only [squares]

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitMass
