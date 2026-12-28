import tests.Whiteout.RefTape

/-! # Successful range and relation session exits imply the native stage equations -/

namespace Whiteout.RefFinish
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`SaltDigits,`RefPad,`RefTape,`BindingMasked] do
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

variable {n : ℕ} (l : LayerWire n) (ring : ℕ) (m : Message) (a : Head)
    (i : Fin 3) (parent : Fin 816) (src : E) (w : WeightsAt) (prior returned : E)

private def extra := LayerWire.image l ^ 2 + padAt m (stageIndex i 1)
private def stageAtWire := lower (emit l m i parent) ring i parent src (extra l m i) w

private def result :=
  AkitaStageTwoRounds.finish (eSteps l)
    (LayerWire.batch l * LayerWire.image l + batchWt w + parentWt w * prior)

-- akita-types/src/stage_checks.rs::check_range_leaf, stage_sessions.rs::finish,
-- akita-prover/src/protocol/prove/fold/sumcheck.rs::prove_stage2.
private def finish : Option E := by
  classical
  exact do
    let ri := LayerWire.image l
    let sq := ri * ri
    guard (sq * (sq + ri * (-20) + 108) = rangeClaim l ring + ri * 144)
    let wi := LayerWire.value l
    guard (returned = wi * (binWt w * (wi+1) + linWt w))
    guard (result l w prior = returned)
    return sq

local notation "v" => nativeVec a m middle
local notation "b" => stageAtWire l ring m i parent src w

private theorem out : value v (Stage.w b i) = LayerWire.value l := by
  rw [← Stage.decode_w,Stage.wForm,masked_decode,values]
  exact add_sub_cancel_right _ _

private def initial :=
  (((masked (LayerWire.image l + padAt m (rangeSlot i)) (rangeSlot i)).mul
    (LayerWire.batch l)).plus ⟨batchWt w,[]⟩).plus ((masked src parent).mul (parentWt w))

private theorem passed (aux : E) (fromParent : prior = src - padAt m parent)
    (ok : finish l ring w prior returned = some aux) :
    aux = LayerWire.image l ^ 2 ∧ Stage.Holds b i v := by
  classical
  simp only [finish,guard,pure,failure,Option.bind_eq_bind,Option.ite_none_right_eq_some,
    Option.bind_eq_some_iff,Option.some.injEq] at ok
  obtain ⟨_,⟨hr,_⟩,_,⟨hb,_⟩,_,⟨hf,_⟩,ha⟩ := ok
  have readImage : value v (Stage.image b i) = LayerWire.image l := by
    rw [← Stage.decode_range,Stage.rangeForm,masked_decode,values]
    exact add_sub_cancel_right _ _
  refine ⟨by rw [← ha,pow_two],?_,?_,?_⟩
  · delta Stage.squareTerm
    rw [readImage,value_sub,constant_value,
      show 16 + 3*i.val = 15 + 3*i.val + (1 : Fin 3).val by
        change 16 + 3*i.val = 15 + 3*i.val + 1
        omega,cell a m i 1]
    exact add_sub_cancel_right _ _
  · rw [readImage]
    change (rangeOutput (rangeHints (emit l m i parent) ring (parent.val+1))).decode v =
      (0:E) + -144 * LayerWire.image l + 108 * LayerWire.image l^2 +
      -20 * LayerWire.image l^3 + 1 * LayerWire.image l^4
    rw [range_read,eq_sub_of_add_eq hr.symm]
    ring
  · rw [out]
    change ((evalHints (emit l m i parent) ((rangeSlot i).val+1)).foldl Hint.next
       (initial l m i parent src w)).decode v =
      LayerWire.value l * (binWt w * (LayerWire.value l + 1) + linWt w)
    rw [finish_decode,hints_read,← hb,← hf,fromParent,result,initial,ClaimForm.plus_decode,
      ClaimForm.plus_decode,ClaimForm.mul_decode,ClaimForm.mul_decode,masked_decode,masked_decode,
      values,values,add_sub_cancel_right]
    simp only [ClaimForm.decode,List.map_nil,List.sum_nil,add_zero]

end
end Whiteout.RefFinish
