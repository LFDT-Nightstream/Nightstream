import tests.Whiteout.RefFinish
import tests.Whiteout.RefResHash

/-! # Folding the same zero-extended cut used by the residual commitment -/

namespace Whiteout.RefCut
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`SaltDigits,`RefRes,`BindingMasked,`RefTape,`RefFinish,`LinearMatrix] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPad `Whiteout.RefPad
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `padAt (ns ++ `slots) :: .explicit `cell (ns ++ `stage) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingMasked `Whiteout.BindingMasked
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `WeightsAt (ns ++ `Weights) ::
      .explicit `lower (ns ++ `stage) :: .explicit `batchWt (ns ++ `Weights.packed) ::
      .explicit `parentWt (ns ++ `Weights.parent) :: .explicit `binWt (ns ++ `Weights.binary) ::
      .explicit `linWt (ns ++ `Weights.linear) :: s.openDecls }

private def digits (d : CutDigits) (i : ℕ) : E :=
  if i < 976256 then algebraMap (ZMod Q) E (CutDigits.digitAt d i : ZMod Q) else 0

private def reduce (point : List E) (t : ℕ → E) := point.foldl (fun f r => bindLow r f) t

private theorem reduces (pt : List E) (t : ℕ → E) : reduce pt t 0 = mle pt t := by
  induction pt generalizing t with
  | nil => rfl
  | cons r rest ih => exact ih (bindLow r t)

private def writeLast (l : LayerWire 20) (z : E) : LayerWire 20 :=
  LayerWire.mk (LayerWire.opening l) (LayerWire.foldTape l) (LayerWire.child l)
    (LayerWire.childStart l) (LayerWire.alpha l) (LayerWire.tau l) (LayerWire.relations l)
    (LayerWire.rangeMsgs l) (LayerWire.rangePoint l) (LayerWire.image l)
    (LayerWire.binary l) (LayerWire.batch l) (LayerWire.evalMsgs l) (LayerWire.evalPoint l)
    z

private theorem point_write (l : LayerWire 20) (z : E) :
    LayerWire.evalPoint (writeLast l z) = LayerWire.evalPoint l := rfl

private def close (l : LayerWire 20) (d : CutDigits) : LayerWire 20 :=
  writeLast l (reduce (List.ofFn (LayerWire.evalPoint l)) (digits d) 0)

private theorem table (st : Stream) (d : CutDigits) (r : Randomness) (m : Message) :
    cutTable (nativeVec (makeHead st d r) m middle) = digits d := by
  funext i
  delta cutTable digits
  split_ifs with hi
  · rw [cut_digit st d r m i hi]
  · rfl

private theorem endpoint (st : Stream) (d : CutDigits) (r : Randomness) (m : Message)
    (l : LayerWire 20) (src : E) (w : WeightsAt) :
    value (nativeVec (makeHead st d r) m middle)
      ((stageAtWire (close l d) 6 m 2 670 src w).w 2) =
      mle (List.ofFn (LayerWire.evalPoint l)) (cutTable (nativeVec (makeHead st d r) m middle)) := by
  rw [out,table]
  exact reduces _ _

end
end Whiteout.RefCut
