import tests.Whiteout.RefLayer

/-! # Generated masked stages satisfy their three native equations -/

namespace Whiteout.RefLevel
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`SaltDigits,`RefPad,`RefRounds,`BindingMasked,`RefMessages,`RefLayer] do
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

open AkitaStageTwoRelation
variable {n : ℕ} (l : LayerWire n) (ring : ℕ) (t : Tables E) (m : Message)
    (a : Head) (i : Fin 3) (parent : Fin 816)
variable (src : E) (w : WeightsAt)

private def sq := (imageValue l t)^2 + padAt m (stageIndex i 1)
private def level := lower (fill l ring t m i parent) ring i parent src (sq l t m i) w

local notation "v" => nativeVec a m middle
local notation "b" => level l ring t m i parent src w

private theorem image_read : value v (Stage.image b i) = imageValue l t := by
  rw [← Stage.decode_range,Stage.rangeForm,masked_decode,values]
  exact add_sub_cancel_right _ _

private theorem eval_read : value v (Stage.w b i) = evalValue l t := by
  rw [← Stage.decode_w,Stage.wForm,masked_decode,values]
  exact add_sub_cancel_right _ _

private theorem square_read : value v (Stage.squareTerm b i) = imageValue l t ^ 2 := by
  delta Stage.squareTerm
  rw [value_sub,constant_value,show 16 + 3*i.val = 15 + 3*i.val + (1 : Fin 3).val by
    change 16 + 3*i.val = 15 + 3*i.val + 1
    omega,cell a m i 1]
  exact add_sub_cancel_right _ _

private def initialForm :=
  (((masked (imageValue l t + padAt m (rangeSlot i)) (rangeSlot i)).mul
    (LayerWire.batch l)).plus ⟨batchWt w,[]⟩).plus ((masked src parent).mul (parentWt w))

private theorem start (equation : otherClaim t n = batchWt w + parentWt w * (src - padAt m parent)) :
    (initialForm l t m i parent src w).decode v =
      LayerWire.batch l * imageValue l t + otherClaim t n := by
  delta initialForm
  rw [ClaimForm.plus_decode,ClaimForm.plus_decode,ClaimForm.mul_decode,ClaimForm.mul_decode,
    masked_decode,masked_decode,values,values,add_sub_cancel_right,equation]
  simp only [ClaimForm.decode,List.map_nil,List.sum_nil,add_zero,add_assoc]

private theorem holds (small : Small t.witness)
    (equation : otherClaim t n = batchWt w + parentWt w * (src - padAt m parent))
    (bin : binWt w = LayerWire.batch l * eqEval (x l) (y l) + mle (y l) t.binary)
    (lin : linWt w = mle (y l) t.linear) : Stage.Holds b i v := by
  refine ⟨?_,?_,?_⟩
  · rw [square_read,image_read]
  · rw [image_read]
    refine (first l ring t m a i parent small).trans ?_
    change AkitaDigitRange.leaf (imageValue l t) = (0:E) + -144 * imageValue l t +
      108 * imageValue l t ^ 2 + -20 * imageValue l t ^ 3 + 1 * imageValue l t ^ 4
    delta AkitaDigitRange.leaf
    ring
  · rw [eval_read]
    change ((evals l ring t m i parent).foldl Hint.next
       (initialForm l t m i parent src w)).decode v =
      evalValue l t * (binWt w * (evalValue l t + 1) + linWt w)
    rw [finish_decode,start l t m a i parent src w equation,second,bin,lin]
    delta output AkitaDigitRange.image
    ring

end
end Whiteout.RefLevel
