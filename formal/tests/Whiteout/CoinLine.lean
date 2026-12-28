import tests.Whiteout.CoinSeed
import tests.Whiteout.CoinScale

/-! # Transport classes from integer curvature and linear coefficients -/

namespace Whiteout.CoinLine
noncomputable section

run_cmd do
  for m in [`CoinRayTail,`CoinRays,`CoinSeed] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def weight (a : ℤ) := seed a.toNat
private def width : ℝ := (sq : ℝ)
private theorem positive : 0 < width := by unfold width; exact_mod_cast (show (0:ℕ) < sq by decide)

private theorem ideal (a : ℤ) (z : ℝ) (eq : (a:ℝ) = z) (pos : 0 ≤ z) :
    Seed.ideal (weight a) = Real.exp (-z / (32 * width)) := by
  have p : (0:ℤ) ≤ a := by exact_mod_cast (pos.trans_eq eq.symm)
  change Real.exp (-target a.toNat) = _
  rw [target,← Int.cast_natCast,Int.toNat_of_nonneg p,eq,neg_div]
  rfl

private structure Line (κ τ : ℝ) (i : ℤ) where
  h : ℤ
  n : ℤ
  peak : ℤ
  low : width ≤ h
  high : (h:ℝ) ≤ 2 * width
  kh : (h:ℝ) = 16 * width * κ
  nh : (n:ℝ) = 16 * width * (τ + κ*4*i)
  nearest : |(peak:ℝ)*h+n| ≤ (h:ℝ)/2

variable {κ τ : ℝ} {i : ℤ} (l : Line κ τ i)

private def center (a b : ℤ) := weight ((b-a)*((b+a)*l.h+2*l.n))
private def ratio (b d : ℤ) := weight (d*((2*b+d)*l.h+2*l.n))
private def speed := weight (32*l.h)

private theorem at_center (a b : ℤ) (p : 0 ≤ gap l.h l.n a b) :
    Seed.ideal (center l a b) = term width l.h l.n a b := by
  apply ideal _ _ _ p
  unfold gap
  push_cast
  rfl

private theorem at_ratio (b d : ℤ) (p : admissible l.h l.n b d) :
    Seed.ideal (ratio l b d) = rate width l.h l.n b d := by
  apply ideal _ _ _ (ratio_nonneg p)
  push_cast
  rfl

private theorem at_speed : Seed.ideal (speed l) = decay width l.h := by
  have hp := positive.trans_le l.low
  apply ideal _ _ _ (show (0:ℝ) ≤ 32*l.h by positivity)
  push_cast
  rfl

private def whole (r : ℤ) :
    {s : Series // Series.ideal s = Whiteout.Sampler.total (Whiteout.Sampler.weight κ τ r) *
      (Whiteout.Sampler.weight κ τ l.peak i)⁻¹ ∧
      1/2 ≤ Whiteout.Sampler.moveEnvelope * Series.ideal s} := by
  let b := start l.h l.n l.peak r
  have hp := positive.trans_le l.low
  have c := closest r hp l.nearest
  have hw := at_center l l.peak b (center_nonneg b hp l.nearest)
  have hl := at_ratio l b (-4) (by push_cast; exact full_left c.1)
  have hr := at_ratio l b 4 (by push_cast; exact full_right c.1)
  push_cast at hl hr
  refine ⟨full width l.h l.n l.peak b positive l.low c.1 _ _ _ _ hw hl hr (at_speed l),?_⟩
  obtain ⟨j,hj⟩ := c.2
  have eq : (b:ℝ) = r + 4 * (j:ℝ) := by exact_mod_cast hj
  exact full_form r j eq l.kh l.nh positive l.low l.high c.1 _ _ _ _ hw hl hr (at_speed l)

private def half (r : ℤ) (lo : 0 ≤ r) (hi : r < 4)
    (mass : 0 < Whiteout.Sampler.total (Whiteout.Sampler.weight κ τ r)) :
    {s : Series // let f := Whiteout.Sampler.weight κ τ r
      Series.ideal s = (if 0 < (l.n:ℝ) then Whiteout.Sampler.total f - Whiteout.Sampler.below f i
        else Whiteout.Sampler.below f i) / Whiteout.Sampler.weight κ τ 0 i} := by
  let b := if 0 < l.n then r else r-4
  let d : ℤ := if 0 < l.n then 4 else -4
  have hb : (b:ℝ) = if 0 < (l.n:ℝ) then (r:ℝ) else (r:ℝ)-4 := by
    dsimp only [b]
    split <;> next h => simp [h]
  have hd : (d:ℝ) = if 0 < (l.n:ℝ) then 4 else -4 := by
    dsimp only [d]
    split <;> next h => simp [h]
  have dir : (d:ℝ) = 4 ∨ (d:ℝ) = -4 := by rw [hd]; split <;> simp
  have orig := tail_origin (n := l.n) (r := r) (positive.trans_le l.low)
    (by exact_mod_cast lo) (by exact_mod_cast hi)
  dsimp only at orig
  rw [← hb,← hd] at orig
  have hw := at_center l 0 b (by push_cast; exact orig.1)
  push_cast at hw
  have hr := at_ratio l b d ⟨dir,(by linarith [orig.2,positive.trans_le l.low])⟩
  exact ⟨side width l.h l.n b d positive l.low dir orig.2 _ _ _ hw hr (at_speed l),
    side_form r l.kh l.nh mass positive l.low hb hd dir orig.2 _ _ _ hw hr (at_speed l)⟩

end
end Whiteout.CoinLine
