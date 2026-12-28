import tests.Whiteout.CoinGrid
import tests.Whiteout.CoinHorner
import tests.Whiteout.CoinExponent

/-! # Reference exponential on every nonnegative Q192 input -/

namespace Whiteout.CoinExp
noncomputable section

run_cmd do
  for m in [`CoinGrid,`CoinFactors,`CoinHorner,`CoinExponent] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hidden := if m == `CoinHorner then [`unit,`reduce,`step] else if m == `CoinExponent then [`mantissa] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hidden :: s.openDecls }

private def scaledQ (r : ℕ) : ℝ := (r:ℝ) / 2^256

private def high (g : ℕ) := g / 16 % 16
private def low (g : ℕ) := g % 16

private def evalGrid (g r : ℕ) :=
  (mant r (coarse[high g]?.getD 0) (fine[low g]?.getD 0),g / 256)

private def ref (v : ℕ) :=
  let a := v * 2^64
  if a < 2 * step 15 then evalGrid (reduce 16 a).1 (reduce 16 a).2 else (0,256)

private theorem split (g : ℕ) :
    (g:ℝ) * unit / 2^256 =
      (g / 256 : ℕ) * Real.log 2 + high g * Real.log 2 / 16 + low g * Real.log 2 / 256 := by
  have eq : g = g / 256 * 256 + high g * 16 + low g := by unfold high low; omega
  change (g:ℝ) * _ / _ = _
  conv => lhs; rw [eq]
  push_cast
  delta unit
  ring

private theorem rescale (v : ℕ) :
    (((v*2^64 : ℕ):ℝ) / 2^256) = (v:ℝ) / 2^192 := by
  push_cast
  ring

private theorem interval (v g r : ℕ) (h : (g:ℝ) * unit + r - ((v*2^64 : ℕ):ℝ) ∈ Set.Icc (0:ℝ) 16) :
    |(v:ℝ)/2^192 - ((g / 256 : ℕ) * Real.log 2 + high g * Real.log 2 / 16 +
      low g * Real.log 2 / 256 + scaledQ r)| ≤ 16 * ulp := by
  rw [← split,← rescale,abs_sub_comm,scaledQ,← add_div,← sub_div,abs_div,
    abs_of_nonneg h.1,abs_of_pos (by positivity : (0:ℝ) < 2^256),ulp,← mul_div_assoc,mul_one]
  exact div_le_div_of_nonneg_right h.2 (by positivity)

private theorem stopped (v : ℕ) (h : 2 * step 15 ≤ v * 2^64) :
    256 * Real.log 2 - 2 * ulp ≤ (v:ℝ) / 2^192 := by
  have bound : (2:ℝ) * step 15 ≤ ((v*2^64 : ℕ):ℝ) := by exact_mod_cast h
  have le := (entry 15 (by decide)).2
  change (2:ℝ)^15 * (Real.log 2 * 2^248) ≤ (step 15:ℝ) + 1 at le
  rw [← rescale,le_div_iff₀ (by positivity),ulp]
  rw [sub_mul,mul_assoc (2:ℝ) (1 / 2^256),one_div,inv_mul_cancel₀ (by positivity),mul_one]
  linarith only [le,bound]

private def Good (v : ℕ) (p : ℕ × ℕ) :=
  p.1 < 2^192 ∧ p.2 ≤ 256 ∧
    |(p.1:ℝ) / 2^192 / 2^p.2 - Real.exp (-((v:ℝ)/2^192))| ≤ 1/2^190

private theorem live_grid (v g r : ℕ) (count : g < 2^16)
    (hr : scaledQ r ≤ 3/1000)
    (e : (g:ℝ) * unit + r - ((v*2^64 : ℕ):ℝ) ∈ Set.Icc (0:ℝ) 16) :
    Good v (evalGrid g r) := by
  have c := (factors (i := high g) (Nat.mod_lt _ (by decide))).1
  have f := (factors (i := low g) (Nat.mod_lt _ (by decide))).2
  refine ⟨mant_fit r _ _ c.1 f.1,show g / 256 ≤ 256 by omega,?_⟩
  have d := interval v g r e
  exact mantissa _ _ _ _ _ _ _ (by positivity : 0 ≤ (v:ℝ)/2^192)
    hr c.1 f.1 d (by rw [← neg_div,← neg_mul]; exact c.2)
      (by rw [← neg_div,← neg_mul]; exact f.2)

private theorem off (v : ℕ) (h : 2 * step 15 ≤ v * 2^64) : Good v (0,256) := by
  refine ⟨by decide,le_rfl,?_⟩
  simp only [Nat.cast_zero,zero_div]
  exact cutoff _ (stopped v h)

private theorem accuracy (v : ℕ) : Good v (ref v) := by
  rw [ref]
  split
  · next live =>
    exact live_grid v _ _ (size 16 _) (tiny _ live)
      (by simpa only [Nat.cast_ofNat] using error 16 (v*2^64) (by decide))
  · next h => exact off v (le_of_not_gt h)

private theorem all_inputs : exponentialAccuracy (fun v => (ref v).1) (fun v => (ref v).2) :=
  fun v _ _ => accuracy v

end
end Whiteout.CoinExp
