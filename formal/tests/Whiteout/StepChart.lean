import tests.Whiteout.CoinCreate

/-! # A lift coordinate and a translated integer payload on each transport line -/

namespace Whiteout.StepChart
open Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`CoinCoefficients,`CoinCoset,`CoinSeed,`CoinLine] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinSeed `Whiteout.CoinSeed
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `sigmaSquared (ns ++ `sq) :: s.openDecls }

private abbrev Index := Fin 64
private abbrev Lifts := Index → ℤ
private abbrev Payloads := Fin 1410304 → ℤ
private abbrev Space := Lifts × Payloads
private abbrev LineKey := (Fin 63 → ℤ) × Payloads

private def innerZ (u v : Payloads) := ∑ i, u i * v i
private def curvature (v : Payloads) : ℝ := 1/16 + (innerZ v v : ℝ) / 25256^2
private def slopeAt (v z : Payloads) : ℝ := (innerZ z v : ℝ) / 25256^2
private def energy (v : Payloads) : ℤ := 25256^2 + 16 * innerZ v v
private def numerator (v : Payloads) (j : Index) (x : Space) : ℤ :=
  4 * x.1 j * 25256^2 + 16 * innerZ x.2 v

private def chart (v : Payloads) (j : Index) (r : ℤ) : Space ≃ LineKey × ℤ where
  toFun x := ((Fin.removeNth (α := fun _ => ℤ) j x.1,
    fun i => x.2 i - (4*x.1 j+r)*v i),x.1 j)
  invFun y := (Fin.insertNth (α := fun _ => ℤ) j y.2 y.1.1,
    fun i => y.1.2 i + (4*y.2+r)*v i)
  left_inv := by
    rintro ⟨u,z⟩
    exact Prod.ext (Fin.insertNth_self_removeNth (α := fun _ => ℤ) j u)
      (funext fun i => sub_add_cancel _ _)
  right_inv := by
    rintro ⟨⟨u,z⟩,k⟩
    dsimp only
    rw [Fin.insertNth_apply_same,Fin.removeNth_insertNth]
    simp only [add_sub_cancel_right]

private theorem move (v : Payloads) (j : Index) (x : Space) (r b : ℤ) :
    (chart v j r).symm ((chart v j 0 x).1,x.1 j-b) =
    (Function.update x.1 j (x.1 j-b), fun i => x.2 i + (r-4*b)*v i) := by
  refine Prod.ext (Fin.insertNth_removeNth (α := fun _ => ℤ) j _ _) ?_
  funext i
  change x.2 i - (4 * x.1 j + 0)*v i + (4*(x.1 j-b)+r)*v i = _
  ring

private theorem shift_inner (u v w : Payloads) (m : ℤ) :
    innerZ (fun i => u i + m*w i) v = innerZ u v + m*innerZ w v := by
  simp only [innerZ,add_mul,mul_assoc,Finset.sum_add_distrib,Finset.mul_sum]

private theorem bounds (v : Payloads) (ok : 16 * innerZ v v ≤ 25256^2) :
    1/16 ≤ curvature v ∧ curvature v ≤ 1/8 := by
  have n : 0 ≤ innerZ v v := Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have a : (0 : ℝ) ≤ innerZ v v := by exact_mod_cast n
  have b : 16 * (innerZ v v : ℝ) ≤ 25256^2 := by exact_mod_cast ok
  unfold curvature
  constructor <;> linarith

private def inputs (v : Payloads) (j : Index) (ok : 16 * innerZ v v ≤ 25256^2) (x : Space) :
    LineInputs (curvature v) (slopeAt v (chart v j 0 x).1.2) (x.1 j) := by
  refine LineInputs.mk (energy v) (numerator v j x) ?_ ?_ ?_ ?_
  · have n : 0 ≤ innerZ v v := Finset.sum_nonneg fun i _ => mul_self_nonneg _
    unfold energy
    omega
  · unfold energy; omega
  · delta energy curvature width sigmaSquared
    push_cast
    ring
  · have e : (chart v j 0 x).1.2 = fun i => x.2 i + (-(4*x.1 j))*v i := by
      funext i
      change x.2 i - (4*x.1 j+0)*v i = _
      ring
    delta numerator slopeAt curvature width sigmaSquared
    rw [e,shift_inner]
    push_cast
    ring

end
end Whiteout.StepChart
