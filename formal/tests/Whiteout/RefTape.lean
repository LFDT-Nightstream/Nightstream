import tests.Whiteout.RefLevel

/-! # Reading clear prover polynomials back through masked wire slots -/

namespace Whiteout.RefTape
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`SaltDigits,`RefPad,`RefRounds,`BindingMasked,`RefMessages] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPad `Whiteout.RefPad
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `padAt (ns ++ `slots) :: .explicit `cell (ns ++ `stage) :: s.openDecls }

variable {n : ℕ} (l : LayerWire n) (ring : ℕ) (m : Message)
    (a : Head) (i : Fin 3) (parent : Fin 816)

private def emit : LayerWire n :=
  LayerWire.mk (LayerWire.opening l) (LayerWire.foldTape l) (LayerWire.child l)
    (LayerWire.childStart l) (LayerWire.alpha l) (LayerWire.tau l) (LayerWire.relations l)
    (fun j h => LayerWire.rangeMsgs l j h + padAt m (slot (parent.val+1+4*j.val+h.val)))
    (LayerWire.rangePoint l) (LayerWire.image l + padAt m (rangeSlot i))
    (LayerWire.binary l) (LayerWire.batch l)
    (fun j h => LayerWire.evalMsgs l j h + padAt m (slot ((rangeSlot i).val+1+3*j.val+h.val)))
    (LayerWire.evalPoint l) (LayerWire.value l + padAt m (evalSlot i))

private def rSteps :=
  List.ofFn fun j : Fin n => (LayerWire.tau l (perm ring j),LayerWire.rangeMsgs l j,LayerWire.rangePoint l j)

private def eSteps := List.ofFn fun j : Fin n => (LayerWire.evalMsgs l j,LayerWire.evalPoint l j)

private def rangeClaim := (rSteps l ring).foldl (fun z r => AkitaFactored.advance z r.1 r.2.1 r.2.2) 0

private theorem runRange_eq (s : Vec slices) (ms : List RangeHint) (c : E) :
    runRange s ms c = (ms.map fun h => (h.tau,h.clear s,h.r)).foldl
      (fun z r => AkitaFactored.advance z r.1 r.2.1 r.2.2) c := by
  induction ms generalizing c with
  | nil => rfl
  | cons h hs ih =>
    change runRange s hs (h.q s c h.r) = _
    rw [ih,quartic,List.map_cons,List.foldl_cons]

private theorem range_read :
    (rangeOutput (rangeHints (emit l m i parent) ring (parent.val+1))).decode (nativeVec a m middle) =
      rangeClaim l ring := by
  delta rangeOutput
  rw [range_advance,runRange_eq]
  have eq : ((rangeHints (emit l m i parent) ring (parent.val+1)).map fun h =>
      (h.tau,h.clear (nativeVec a m middle),h.r)) = rSteps l ring := by
    delta rangeHints rSteps
    rw [List.map_ofFn]
    apply congrArg List.ofFn
    funext j
    refine Prod.ext rfl (Prod.ext ?_ rfl)
    funext h
    dsimp only [Function.comp_apply,RangeHint.clear]
    rw [values]
    exact add_sub_cancel_right _ _
  rw [eq]
  simp only [ClaimForm.decode,List.map_nil,List.sum_nil,add_zero]
  rfl

private theorem hints_read :
    (evalHints (emit l m i parent) ((rangeSlot i).val+1)).map (Hint.clear (nativeVec a m middle)) =
      eSteps l := by
  delta evalHints eSteps
  rw [List.map_ofFn]
  apply congrArg List.ofFn
  funext j
  refine Prod.ext ?_ rfl
  funext h
  dsimp only [Function.comp_apply,Hint.clear]
  rw [values]
  exact add_sub_cancel_right _ _

end
end Whiteout.RefTape
