import tests.Whiteout.CoinRows

/-! # Integer Q192 thresholds for a transport step -/

namespace Whiteout.StepCuts
open Whiteout.Sampler (Stage)
noncomputable section

run_cmd do
  for m in [`CoinCoefficients,`CoinLine,`CoinRayTail,`CoinRays,`CoinGate,`CoinScale,`CoinSeed,
      `CoinPeak,`CoinDummy,`CoinRows] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hide := if m == `CoinPeak then [`rounded,`iterate] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hide :: s.openDecls }

private abbrev Cuts := ℕ × ℕ × ℕ × ℕ

private def fields (g : Gates (2^192)) : Cuts :=
  (Gates.scale g,Gates.minus g,Gates.keep g,Gates.dummy g)

private def raySum (h n b step : ℤ) (w : ℕ) : ℕ :=
  let r := rounded (step*((2*b+step)*h+2*n)).toNat
  let d := rounded (32*h).toNat
  ∑ i ∈ Finset.range 21, (iterate product w r d (i+1)).1

private def baseAt (h n p offset : ℤ) : ℤ :=
  let above := p + (offset-p)%4
  if above*h+n > 2*h then above - 4 else above

private def fullSum (h n p offset : ℤ) : ℕ :=
  let b := baseAt h n p offset
  let w := rounded ((b-p)*((b+p)*h+2*n)).toNat
  w + (raySum h n b (-4) w + raySum h n b 4 w)

private def tailSum (h n offset : ℤ) : ℕ :=
  let b := origin n offset
  let w := rounded (b*(b*h+2*n)).toNat
  w + raySum h n b (direction n) w

private def cutsAt (h n p : ℤ) (r : Fin 4) : Cuts :=
  let a := fullSum h n p 0
  let b := fullSum h n p r.val
  let x := product (tailSum h n r.val) a
  let y := product (tailSum h n 0) b
  (product denominator a, oriented (decide (0 < n)) x y, b, dummyCut r)

private def cuts (h n : ℤ) (r : Fin 4) : Cuts := cutsAt h n (centerAt h n) r

private theorem cuts_eq_peak {h n : ℤ} (hn : |n| < 2^67) (r : Fin 4) :
    cuts h n r = cutsAt h n (peak h n) r := by
  delta cuts centerAt
  rw [ite_eq_left hn]

private theorem start_eq (h n p r : ℤ) : start h n p r = baseAt h n p r := by
  let z := p + (r-p)%4
  have e : (z:ℝ)*h+n > (2:ℝ)*h ↔ z*h+n > 2*h := by norm_cast
  exact if_congr e rfl rfl

variable {κ τ : ℝ} {i : ℤ} (l : Line κ τ i)

private theorem whole_eq (r : ℤ) :
    total (whole l r).val = fullSum (Line.h l) (Line.n l) (Line.peak l) r := by
  let b := start (Line.h l) (Line.n l) (Line.peak l) r
  let w := center l (Line.peak l) b
  change Seed.value w +
    (∑ j : Fin 2, ray w (pair (ratio l b (-4)) (ratio l b 4) j) (speed l)) = _
  rw [Fin.sum_univ_two]
  delta fullSum
  rw [← start_eq]
  rfl

private theorem half_eq (r : ℤ) (lo : 0 ≤ r) (hi : r < 4)
    (mass : 0 < Whiteout.Sampler.total (Whiteout.Sampler.weight κ τ r)) :
    total (half l r lo hi mass).val = tailSum (Line.h l) (Line.n l) r := by
  let b := origin (Line.n l) r
  let d := direction (Line.n l)
  let w := center l 0 b
  change Seed.value w + (∑ _j : Fin 1, ray w (ratio l b d) (speed l)) = _
  rw [Fin.sum_univ_one]
  dsimp only [w]
  delta center
  rw [sub_zero,add_zero]
  rfl

private theorem build_eq {X L : Type} (s : Stage X L) (x : X)
    (l : Line (s.κ (s.source x).1) (s.τ (s.source x).1) (s.source x).2)
    (mass : 0 < Whiteout.Sampler.total (s.A (s.source x).1) ∧
      0 < Whiteout.Sampler.total (s.B (s.source x).1))
    (hp : Line.peak l = centerAt (Line.h l) (Line.n l)) :
    fields (build s x l mass).1 = cuts (Line.h l) (Line.n l) s.residue := by
  have sign : decide (0 < (Line.n l:ℝ)) = decide (0 < Line.n l) := by simp
  delta fields build
  dsimp only
  rw [whole_eq,whole_eq,half_eq,half_eq,sign,hp]
  rfl

end
end Whiteout.StepCuts
