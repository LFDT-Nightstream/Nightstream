import tests.Whiteout.CoinExact

/-! # Directed exponential certificate for the range reduction logarithm -/

namespace Whiteout.CoinLog
noncomputable section

set_option exponentiation.threshold 352

private def scale : ℕ := 2 ^ 352
private def gridBase : ℕ :=
  10273402903806887534365939738407689028350805454283513165583727040693754492950003
private def lower : ℕ :=
  9173994465440839438223927253512700239163740499828372915537900867010770426241352250517763631998991071565473
private def upper : ℕ :=
  9173994465440839438223927253512700239163740499828372915537900867010770426241352250517763776114179170679505

private def squareLoop (a gain n : ℕ) : ℕ := Nat.rec (motive := fun _ => ℕ) a (fun _ z => (z*z)/scale + gain) n

private theorem square_interval (x : ℝ) (a b n : ℕ) (lo : (a : ℝ) / scale ≤ x)
    (hi : x ≤ (b : ℝ) / scale) :
    (squareLoop a 0 n : ℝ) / scale ≤ x ^ (2^n) ∧
      x ^ (2^n) ≤ (squareLoop b 1 n : ℝ) / scale := by
  have sp : 0 < scale := by decide
  have sp' : (0 : ℝ) < scale := by exact_mod_cast sp
  have xp : 0 ≤ x := (by positivity : (0 : ℝ) ≤ a / (scale : ℝ)).trans lo
  induction n with
  | zero => rw [pow_zero,pow_one]; exact ⟨lo,hi⟩
  | succ n ih =>
    let l := squareLoop a 0 n
    let u := squareLoop b 1 n
    rw [pow_succ,pow_mul,pow_two]
    change (↑(l*l/scale + 0) : ℝ) / scale ≤ _ ∧ _ ≤ (↑(u*u/scale + 1) : ℝ) / scale
    constructor
    · refine le_trans ?_ (mul_self_le_mul_self (by positivity) ih.1)
      rw [add_zero,div_mul_div_comm]
      field_simp
      rw [pow_two]
      exact_mod_cast Nat.div_mul_le_self (l*l) scale
    · refine le_trans (mul_self_le_mul_self (by positivity) ih.2) ?_
      rw [div_mul_div_comm]
      field_simp
      rw [pow_two,mul_comm (scale : ℝ)]
      exact_mod_cast ((Nat.div_lt_iff_lt_mul sp).mp (Nat.lt_succ_self (u*u/scale))).le

set_option maxHeartbeats 1600000 in
private theorem bracketing :
    (gridBase : ℝ) / 2^263 ≤ Real.log 2 ∧ Real.log 2 ≤ ((gridBase+1 : ℕ) : ℝ) / 2^263 := by
  have a : Real.exp ((gridBase : ℝ) / 2^295) ≤ ((lower+2 : ℕ) : ℝ) / scale := by
    have h := Real.exp_bound (x := (gridBase : ℝ)/2^295) (by norm_num [gridBase]) (n := 11) (by decide)
    rw [abs_le] at h
    norm_num [gridBase,scale,lower,Finset.sum_range_succ,Nat.factorial] at h ⊢
    linarith
  have b : (upper : ℝ) / scale ≤ Real.exp (((gridBase+1 : ℕ) : ℝ) / 2^295) := by
    have h := Real.exp_bound (x := ((gridBase+1 : ℕ) : ℝ)/2^295) (by norm_num [gridBase]) (n := 11) (by decide)
    rw [abs_le] at h
    norm_num [gridBase,scale,upper,Finset.sum_range_succ,Nat.factorial] at h ⊢
    linarith
  have lift (k : ℕ) : Real.exp ((k : ℝ) / 2^263) = Real.exp ((k : ℝ) / 2^295) ^ (2^32 : ℕ) := by
    rw [← Real.exp_nat_mul]
    apply congrArg Real.exp
    push_cast
    rw [show 295 = 263+32 by decide,pow_add]
    field_simp
    norm_num
  have sp : (0 : ℝ) < scale := by exact_mod_cast (show 0 < scale by decide)
  constructor
  · rw [← Real.exp_le_exp,Real.exp_log (by norm_num),lift]
    apply le_trans (square_interval _ 0 (lower+2) 32 (by simpa using Real.exp_nonneg _) a).2
    rw [div_le_iff₀ sp]
    exact_mod_cast (show squareLoop (lower+2) 1 32 ≤ 2*scale by decide)
  · rw [← Real.exp_le_exp,Real.exp_log (by norm_num),lift]
    have hi : Real.exp (((gridBase+1 : ℕ) : ℝ) / 2^295) ≤ ((upper+2 : ℕ) : ℝ) / scale := by
      have h := Real.exp_bound (x := ((gridBase+1 : ℕ) : ℝ)/2^295) (by norm_num [gridBase]) (n := 11) (by decide)
      rw [abs_le] at h
      norm_num [gridBase,scale,upper,Finset.sum_range_succ,Nat.factorial] at h ⊢
      linarith
    apply le_trans _ (square_interval _ upper (upper+2) 32 b hi).1
    rw [le_div_iff₀ sp]
    exact_mod_cast (show 2*scale ≤ squareLoop upper 0 32 by decide)

end
end Whiteout.CoinLog
