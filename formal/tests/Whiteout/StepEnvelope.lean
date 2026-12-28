import tests.Whiteout.Transport
import Mathlib.Analysis.SpecialFunctions.Gaussian.PoissonSummation
import Mathlib.Analysis.Real.Pi.Bounds

/-! # Uniform Gaussian mass bounds for moves and dummy corrections -/

namespace Whiteout.StepEnvelope
open Whiteout.Sampler Real
noncomputable section

private def cutoff : ℝ := 51724 / 10^9

private theorem exp_bound : exp (-(π ^ 2)) ≤ cutoff := by
  have series := Real.exp_bound (x := -0.61685) (by norm_num) (n := 10) (by decide)
  rw [abs_le] at series
  have step : exp (-0.61685) ≤ 0.539642 := by
    norm_num [Finset.sum_range_succ, Nat.factorial] at series
    linarith
  have h := pow_le_pow_left₀ (exp_pos _).le step 16
  rw [← exp_nat_mul] at h
  refine le_trans (exp_le_exp.mpr ?_) (h.trans ?_)
  · have hp := pow_le_pow_left₀ (by norm_num) pi_gt_d6.le 2
    norm_num at hp ⊢
    linarith
  · norm_num [cutoff]

private def dual (a b : ℝ) (n : ℤ) : ℂ :=
  Complex.exp (-↑π / (a : ℂ) * ((n + Complex.I * b) ^ 2 + (b : ℂ) ^ 2))

private theorem dual_zero (a b : ℝ) : dual a b 0 = 1 := by
  simp [dual, mul_pow, Complex.I_sq]

private theorem dual_norm (a b : ℝ) (n : ℤ) :
    ‖dual a b n‖ = exp (-(π / a) * (n : ℝ)^2) := by
  rw [dual, Complex.norm_exp, neg_div, ← Complex.ofReal_div]
  apply congrArg Real.exp
  simp [pow_two, Complex.mul_re]

private def spread (q : ℝ) := 2 * (q * (1 - q^2)⁻¹)

private theorem tail {q : ℝ} (l : 0 ≤ q) (u : q < 1)
    {f : ℕ → ℂ} (b : ∀ n, ‖f n‖ ≤ q * (q^2) ^ n) :
    Summable f ∧ ‖∑' n, f n‖ ≤ q * (1 - q^2)⁻¹ := by
  have small : q^2 < 1 := by nlinarith
  have s := (summable_geometric_of_lt_one (sq_nonneg q) small).mul_left q
  have t := Summable.of_nonneg_of_le (fun n => norm_nonneg (f n)) b s
  refine ⟨Summable.of_norm_bounded s b, (norm_tsum_le_tsum_norm t).trans ?_⟩
  refine (t.tsum_le_tsum b s).trans_eq ?_
  rw [tsum_mul_left, tsum_geometric_of_lt_one (sq_nonneg q) small]

private theorem dual_bound {a q : ℝ} (ha : 0 < a) (h : exp (-(π / a)) ≤ q)
    (u : q < 1) (b : ℝ) :
    |‖∑' n, dual a b n‖ - 1| ≤ spread q := by
  have l := (exp_pos _).le.trans h
  have bound (n : ℕ) : exp (-(π / a) * ((n : ℝ) + 1)^2) ≤ q * (q^2)^n := by
    rw [← pow_mul, ← pow_succ']
    refine le_trans ?_ (pow_le_pow_left₀ (exp_pos _).le h _)
    rw [← exp_nat_mul, exp_le_exp, mul_comm _ (-(π / a))]
    apply mul_le_mul_of_nonpos_left _ (neg_nonpos.mpr (div_nonneg pi_pos.le ha.le))
    push_cast
    nlinarith [sq_nonneg (n : ℝ)]
  have pos := tail (f := fun n => dual a b ↑(n + 1 : ℕ)) l u fun n => by
    rw [dual_norm, Int.cast_natCast, Nat.cast_add, Nat.cast_one]
    exact bound n
  have neg := tail (f := fun n => dual a b (-(↑n + 1))) l u fun n => by
    rw [dual_norm, Int.cast_neg, neg_sq, Int.cast_add, Int.cast_natCast, Int.cast_one]
    exact bound n
  have s : Summable (fun n : ℕ => dual a b n) := (summable_nat_add_iff 1).mp pos.1
  rw [tsum_of_nat_of_neg_add_one s neg.1, s.tsum_eq_zero_add, Nat.cast_zero,
    dual_zero, add_assoc, spread, two_mul]
  refine le_trans (b := ‖_ + _‖) ?_ ((norm_add_le _ _).trans (add_le_add pos.2 neg.2))
  simpa only [norm_one, add_sub_cancel_left] using abs_norm_sub_norm_le
    (1 + ((∑' n : ℕ, dual a b ↑(n + 1 : ℕ)) + ∑' n : ℕ, dual a b (-(↑n + 1)))) (1 : ℂ)

private def gaussian (a b : ℝ) (n : ℤ) : ℝ :=
  exp (-π * a * n^2 + 2 * π * b * n + (-π / a) * b^2)

private def normalizer (a : ℝ) := ‖1 / (a : ℂ) ^ (1 / 2 : ℂ)‖

private theorem normalizer_pos {a : ℝ} (ha : 0 < a) : 0 < normalizer a := by
  refine norm_pos_iff.mpr (one_div_ne_zero ?_)
  exact Complex.cpow_ne_zero_iff.mpr (Or.inl (Complex.ofReal_ne_zero.mpr ha.ne'))

private theorem poisson {a : ℝ} (ha : 0 < a) (b : ℝ) :
    total (gaussian a b) = normalizer a * ‖∑' n, dual a b n‖ := by
  have h := Complex.tsum_exp_neg_quadratic (a := a) ha b
  have eq : (total (gaussian a b) : ℂ) =
      1 / (a : ℂ) ^ (1 / 2 : ℂ) * ∑' n, dual a b n := by
    delta total
    rw [Complex.ofReal_tsum]
    simp only [gaussian, Complex.ofReal_exp, Complex.ofReal_add, Complex.ofReal_mul,
      Complex.ofReal_neg, Complex.ofReal_div, Complex.ofReal_pow, Complex.ofReal_intCast,
      Complex.ofReal_ofNat]
    conv_lhs =>
      enter [1, n]
      rw [Complex.exp_add]
    rw [tsum_mul_right, h, mul_assoc]
    congr 1
    rw [← tsum_mul_right]
    apply tsum_congr
    intro n
    rw [dual, mul_add, Complex.exp_add]
  have p : 0 ≤ total (gaussian a b) := tsum_nonneg fun _ => (exp_pos _).le
  simpa only [Complex.norm_of_nonneg p, norm_mul, normalizer] using congrArg norm eq

private theorem complete_square {κ : ℝ} (hk : 0 < κ) (τ r : ℝ) :
    total (weight κ τ r) =
      exp (τ^2 / (2 * κ)) * total (gaussian (8 * κ / π) (-2 * (τ + κ * r) / π)) := by
  delta total
  rw [← tsum_mul_left]
  apply tsum_congr
  intro n
  delta weight gaussian
  rw [← exp_add]
  apply congrArg Real.exp
  have hp := pi_pos
  field_simp
  ring

private theorem pair_bound {κ q M : ℝ} (hk : 0 < κ)
    (cut : exp (-(π / (8 * κ / π))) ≤ q) (u : q < 1) (v : spread q < 1)
    (budget : (1 + spread q) / (1 - spread q) ≤ M) (τ r s : ℝ) :
    0 < total (weight κ τ s) ∧ ratio (weight κ τ r) (weight κ τ s) ≤ M := by
  have ha : 0 < 8 * κ / π := by positivity
  let c := exp (τ^2 / (2 * κ)) * normalizer (8 * κ / π)
  have cp : 0 < c := mul_pos (exp_pos _) (normalizer_pos ha)
  have bounds (x : ℝ) :
      c * (1 - spread q) ≤ total (weight κ τ x) ∧
      total (weight κ τ x) ≤ c * (1 + spread q) := by
    rw [complete_square hk, poisson ha, ← mul_assoc]
    obtain ⟨l, h⟩ := abs_le.mp (dual_bound ha cut u (-2 * (τ + κ * x) / π))
    exact ⟨mul_le_mul_of_nonneg_left (by linarith) cp.le,
      mul_le_mul_of_nonneg_left (by linarith) cp.le⟩
  have low := mul_pos cp (sub_pos.mpr v)
  have pos (x : ℝ) := low.trans_le (bounds x).1
  refine ⟨pos s, le_trans ?_ budget⟩
  delta ratio
  rw [← mul_div_mul_left (1 + spread q) _ cp.ne']
  exact div_le_div₀ ((pos s).le.trans (bounds s).2) (bounds s).2 low (bounds r).1

private theorem envelope {κ : ℝ} (lo : 1/16 ≤ κ) (hi : κ ≤ 1/8) (τ r : ℝ) :
    0 < total (weight κ τ r) ∧ ratio (weight κ τ 0) (weight κ τ r) ≤ moveEnvelope := by
  have hk : 0 < κ := by linarith
  have cut : exp (-(π / (8 * κ / π))) ≤ cutoff := by
    refine le_trans (exp_le_exp.mpr (neg_le_neg ?_)) exp_bound
    rw [div_div_eq_mul_div, ← sq, le_div_iff₀ (by positivity : 0 < 8 * κ)]
    exact mul_le_of_le_one_right (sq_nonneg _) (by linarith)
  apply pair_bound hk cut
  · norm_num [cutoff]
  · norm_num [spread, cutoff]
  · delta moveEnvelope
    norm_num [spread, cutoff]

private theorem dummy (r : Fin 4) : theta 0 / theta r.val ≤ dummyEnvelope := by
  have cut : exp (-(π / (8 * (1/16) / π))) ≤ cutoff^2 := by
    refine le_trans (le_of_eq ?_) (pow_le_pow_left₀ (exp_pos _).le exp_bound 2)
    rw [← exp_nat_mul, div_div_eq_mul_div]
    congr 1
    push_cast
    ring
  have budget : (1 + spread (cutoff^2)) / (1 - spread (cutoff^2)) ≤ dummyEnvelope := by
    delta dummyEnvelope
    norm_num [spread, cutoff]
  exact (pair_bound (by norm_num) cut (by norm_num [cutoff]) (by norm_num [spread, cutoff])
    budget 0 r.val 0).2

end
end Whiteout.StepEnvelope
