import tests.Whiteout.CoinPeak
import tests.Whiteout.CoinLine

/-! # Curvature, signed linear coefficient and the integer peak -/

namespace Whiteout.CoinCoefficients
noncomputable section

run_cmd do
  for m in [`CoinPeak,`CoinLine] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def centerAt (h n : ℤ) :=
  if |n| < 2^67 then peak h n else (-2*n+h)/(2*h)

private theorem extended {h n : ℤ} (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) :
    |(centerAt h n:ℝ)*h+n| ≤ (h:ℝ)/2 := by
  rw [centerAt]
  split
  · next h' => exact nearest lo hi h'
  · let p := (-2*n+h)/(2*h)
    have hp : 0 < 2*h := by omega
    have lower : -2*n+h < (p+1)*(2*h) :=
      (Int.ediv_lt_iff_lt_mul hp).mp (by change p < p+1; omega)
    have upper : p*(2*h) ≤ -2*n+h := (Int.le_ediv_iff_mul_le hp).mp le_rfl
    have a : -(h:ℝ) < 2*((p:ℝ)*h+n) := by
      exact_mod_cast (show -h < 2*(p*h+n) by linarith)
    have b : 2*((p:ℝ)*h+n) ≤ (h:ℝ) := by exact_mod_cast (show 2*(p*h+n) ≤ h by linarith)
    rw [abs_le]
    change -(↑h / 2) ≤ (p:ℝ)*h+n ∧ (p:ℝ)*h+n ≤ ↑h / 2
    constructor <;> linarith

private structure LineInputs (κ τ : ℝ) (i : ℤ) where
  h : ℤ
  n : ℤ
  low : 25256^2 ≤ h
  high : h ≤ 2*25256^2
  kh : (h:ℝ) = 16 * width * κ
  nh : (n:ℝ) = 16 * width * (τ + κ*4*i)

private def line {κ τ : ℝ} {i : ℤ} (a : LineInputs κ τ i) : Line κ τ i :=
  Line.mk a.h a.n (centerAt a.h a.n)
    (show (25256^2:ℕ) ≤ (a.h:ℝ) by exact_mod_cast a.low)
    (show (a.h:ℝ) ≤ 2 * ((25256^2:ℕ):ℝ) by exact_mod_cast a.high)
    a.kh a.nh (extended a.low a.high)

end
end Whiteout.CoinCoefficients
