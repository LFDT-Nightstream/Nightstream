import tests.Whiteout.SetupWeights
import ProtogaLattice.Implementation.Compression.Akita.Recursive.Cubic
import ProtogaLattice.Spec.Compression.Akita.StageTwo.Relation

/-! # Binary stage weights at the three physical witness layouts -/

namespace Whiteout.RefBinary
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib AkitaRecursiveCubic
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

run_cmd do
  for m in [`SetupLayout,`SetupWeights] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev Selected (g : Shape) (i : ℕ) :=
  (mapStart g ≤ i ∧ i < mapEnd g) ∨ (topStart g ≤ i ∧ i < topEnd g)

private def binary (g : Shape) (x : List E) (gamma : E) (i : ℕ) :=
  if Selected g i then gamma * eqAt x i else 0

private theorem by_intervals (g : Shape) (x : List E) (gamma : E) :
    binary g x gamma = fun i => intervalTable (mapStart g) (mapEnd g) gamma x i +
      intervalTable (topStart g) (topEnd g) gamma x i := by
  funext i
  have disjoint : mapEnd g ≤ topStart g := by delta topStart; omega
  delta binary Selected intervalTable
  split_ifs <;> first | rfl | omega | exact (add_zero _).symm | exact (zero_add _).symm

private theorem binary_eq (i : Fin 3) (x y : List E) (gamma : E)
    (hx : x.length = arity i) (hy : y.length = arity i) :
    mle y (binary (shape i) x gamma) = gamma * restricted (shape i) x y := by
  have width : topEnd (shape i) ≤ 2^y.length := by
    rw [← hx.trans hy.symm,hx]
    fin_cases i <;> decide
  have first : mapEnd (shape i) ≤ 2^y.length := by
    delta topEnd topStart at width
    omega
  rw [by_intervals,mle_add,interval_mle _ _ _ _ _ first,interval_mle _ _ _ _ _ width,← mul_add]
  rfl

private theorem vanishes (g : Shape) (x : List E) (gamma : E) (i : ℕ) (d : E)
    (h : Selected g i → d = 0 ∨ d = -1) :
    binary g x gamma i * AkitaDigitRange.image d = 0 := by
  delta binary
  split
  · next hi =>
    rcases h hi with rfl|rfl <;> simp [AkitaDigitRange.image]
  · rw [zero_mul]

private theorem zero_sum (g : Shape) (x : List E) (gamma : E) (d l : ℕ → E)
    (h : ∀ i, Selected g i → d i = 0 ∨ d i = -1) :
    AkitaStageTwoRelation.otherClaim ⟨d,l,binary g x gamma⟩ x.length =
      cubeSum x.length (fun i => d i * l i) := by
  delta AkitaStageTwoRelation.otherClaim
  apply congrArg (cubeSum x.length)
  funext i
  dsimp only
  rw [vanishes g x gamma i _ (h i),add_zero]

end
end Whiteout.RefBinary
