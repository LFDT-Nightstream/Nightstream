import NightstreamFPrime.Lifecycle.RandomOracle.FreshQueries

set_option autoImplicit false

namespace NightstreamFPrime.Lifecycle.RandomOracle.WeightedRetry

open NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle
open scoped BigOperators
open Classical

variable {P A : Type} [Fintype P] [DecidableEq P] [Fintype A] [Nonempty A]
  (hit : P → (P → A) → Prop) (work : (P → A) → ℝ) (tries : ℕ)

noncomputable def trialWeight (p : P) (o : P → A) : ℝ := ∑ j ∈ Finset.range tries, (1-mass (lineSet hit p o))^j

noncomputable def exposure (o : P → A) : ℝ := ∑ p, (1-(1-mass (lineSet hit p o))^tries)

private theorem weighted_line (p : P) :
    (𝔼 o, if hit p o then (𝔼 v, work (Function.update o p v))*trialWeight hit tries p o else 0) =
      𝔼 o, work o*(1-(1-mass (lineSet hit p o))^tries) := by
  rw [expect_update p (fun o => if hit p o then _ else _), expect_update p (fun o => work o*_)]
  refine Finset.expect_congr rfl fun o _ => ?_
  simp only [trialWeight, lineSet_update, Function.update_idem, ← Finset.expect_mul]
  let mean := 𝔼 v, work (Function.update o p v)
  let prob := mass (lineSet hit p o)
  let geom := ∑ j ∈ Finset.range tries, (1-prob)^j
  have indicator (v : A) : (if hit p (Function.update o p v) then mean*geom else 0) =
      (if v ∈ lineSet hit p o then (1:ℝ) else 0)*(mean*geom) := by
    by_cases h : hit p (Function.update o p v) <;> simp [lineSet,h]
  change (𝔼 v, if hit p (Function.update o p v) then mean*geom else 0) = mean*(1-(1-prob)^tries)
  simp_rw [indicator]
  rw [← Finset.expect_mul]
  change prob*(mean*geom) = mean*(1-(1-prob)^tries)
  have telescope := geom_sum_mul_neg (1-prob) tries
  change geom*(1-(1-prob)) = _ at telescope
  rw [show 1-(1-prob) = prob by ring] at telescope
  rw [← telescope]
  ring

theorem weighted_lines :
    (𝔼 o, ∑ p, if hit p o then (𝔼 v, work (Function.update o p v))*trialWeight hit tries p o else 0) =
      𝔼 o, work o*exposure hit tries o := by
  simp only [exposure, Finset.mul_sum, Finset.expect_sum_comm, weighted_line]

theorem exposure_le_reachable (o : P → A) : exposure hit tries o ≤
    ∑ p, if mass (lineSet hit p o) = 0 then 0 else 1 := by
  apply Finset.sum_le_sum
  intro p _
  by_cases zero : mass (lineSet hit p o) = 0
  · simp [zero]
  · simp only [ite_eq_right zero]
    have lim : mass (lineSet hit p o) ≤ 1 := by
      unfold mass
      refine (Finset.expect_le_expect fun a _ => ?_).trans (Finset.expect_const Finset.univ_nonempty (1:ℝ)).le
      split <;> norm_num
    exact sub_le_self _ (pow_nonneg (sub_nonneg.mpr lim) _)

end NightstreamFPrime.Lifecycle.RandomOracle.WeightedRetry
