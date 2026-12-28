import tests.Whiteout.RefRounds
import tests.Whiteout.RefApp
import tests.Whiteout.SaltUnit

/-! # Producing the masked layer messages from the two honest round polynomials -/

namespace Whiteout.RefMessages
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`SaltDigits,`RefPad,`RefRounds,`BindingMasked] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPad `Whiteout.RefPad
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `padAt (ns ++ `slots) :: .explicit `cell (ns ++ `stage) :: s.openDecls }

open AkitaStageTwoRelation
variable {n : ℕ} (l : LayerWire n) (ring : ℕ) (t : Tables E) (m : Message)

private def perm (j : Fin n) : Fin n :=
  ⟨(j.val + (n-ring)) % n,Nat.mod_lt _ (Nat.zero_lt_of_lt j.isLt)⟩

private def taus := List.ofFn fun j => LayerWire.tau l (perm ring j)
private def x := List.ofFn (LayerWire.rangePoint l)
private def y := List.ofFn (LayerWire.evalPoint l)
private def images (t : Tables E) (j : ℕ) := AkitaDigitRange.image (t.witness j)

private def imageValue := mle (x l) (images t)
private def evalValue := mle (y l) t.witness

private def rPoly := AkitaDigitRounds.honest (images t) (taus l ring)
private def ePoly := rounds t (x l) (LayerWire.batch l)

private def fill (i : Fin 3) (parent : Fin 816) : LayerWire n :=
  LayerWire.mk (LayerWire.opening l) (LayerWire.foldTape l) (LayerWire.child l)
    (LayerWire.childStart l) (LayerWire.alpha l) (LayerWire.tau l) (LayerWire.relations l)
    (fun j h => high (rPoly l ring t ((x l).take j.val)) h +
      padAt m (slot (parent.val+1+4*j.val+h.val)))
    (LayerWire.rangePoint l) (imageValue l t + padAt m (rangeSlot i))
    (LayerWire.binary l) (LayerWire.batch l)
    (fun j h => body (ePoly l t ((y l).take j.val)) h +
      padAt m (slot ((rangeSlot i).val+1+3*j.val+h.val)))
    (LayerWire.evalPoint l) (evalValue l t + padAt m (evalSlot i))

variable (a : Head) (i : Fin 3) (parent : Fin 816)
private def ranges := rangeHints (fill l ring t m i parent) ring (parent.val+1)
private def evals := evalHints (fill l ring t m i parent) ((rangeSlot i).val+1)

private theorem range_taus :
    (ranges l ring t m i parent).map RangeHint.tau = taus l ring := by
  delta ranges rangeHints
  rw [List.map_ofFn]
  rfl

private theorem range_point :
    (ranges l ring t m i parent).map RangeHint.r = x l := by
  delta ranges rangeHints
  rw [List.map_ofFn]
  rfl

private theorem eval_point :
    (evals l ring t m i parent).map Hint.r = y l := by
  delta evals evalHints
  rw [List.map_ofFn]
  rfl

private theorem range_fresh (j : ℕ) (h : j < (ranges l ring t m i parent).length) :
    ((ranges l ring t m i parent)[j]).clear (nativeVec a m middle) =
      high (rPoly l ring t (((ranges l ring t m i parent).take j).map RangeHint.r)) := by
  rw [List.map_take,range_point]
  delta ranges rangeHints
  erw [List.getElem_ofFn]
  funext k
  delta RangeHint.clear
  rw [values]
  exact add_sub_cancel_right _ _

private theorem eval_fresh (j : ℕ) (h : j < (evals l ring t m i parent).length) :
    (Hint.clear (nativeVec a m middle) ((evals l ring t m i parent)[j])).1 =
      body (ePoly l t (((evals l ring t m i parent).take j).map Hint.r)) := by
  rw [List.map_take,eval_point]
  delta evals evalHints
  erw [List.getElem_ofFn]
  funext k
  dsimp only [Hint.clear]
  rw [values]
  exact add_sub_cancel_right _ _

end
end Whiteout.RefMessages
