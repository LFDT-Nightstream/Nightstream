import ProtogaLattice.Proofs.Compression.Lib.SumCheck
import Mathlib.Tactic.FinCases

/-! # Four-point interpolation for lane gates and cubic main rounds -/

namespace ProtogaLattice.Compression.Verifier.MainRounds

open ProtogaLattice.Compression.Lib

variable {K : Type} [Field K]

/-- Constant-first message from the values of a cubic at 0, 1, 2 and 3.
These points are distinct when the characteristic divides neither two nor three. -/
def cubicData (f : K → K) : Vector K 4 :=
  let a := f 0
  let b := f 1
  let c := f 2
  let d := f 3
  let sixth := (6 : K)⁻¹
  let c₃ := (d - 3 * c + 3 * b - a) * sixth
  let c₂ := (3 * c - 6 * b + 3 * a) * sixth - 3 * c₃
  #v[a, b - a - c₂ - c₃, c₂, c₃]

def cubic (f : K → K) : Fin 4 → K := (cubicData f).get

theorem cubic_eq (p : Polynomial K) (degree : p.natDegree ≤ 3) (six : (6 : K) ≠ 0) :
    coeffPoly (cubic p.eval) = p := by
  have eval (x : K) : p.eval x =
      p.coeff 0 + p.coeff 1 * x + p.coeff 2 * x ^ 2 + p.coeff 3 * x ^ 3 := by
    have h := coeffPoly_eval (fun i : Fin 4 => p.coeff i) x
    rw [coeffPoly_coeff p degree] at h
    rw [h]
    simp [Fin.sum_univ_succ, add_assoc]
  refine Eq.trans (congrArg coeffPoly ?_) (coeffPoly_coeff p degree)
  funext i
  fin_cases i <;> simp [cubic, cubicData, Vector.get, eval] <;> field_simp <;> ring

end ProtogaLattice.Compression.Verifier.MainRounds
