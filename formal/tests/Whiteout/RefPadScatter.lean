import tests.Whiteout.RefPadRadix

/-! # Scattering pad digits in setup order recovers every sampled pad -/

namespace Whiteout.RefPadScatter
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`SaltDigits,`RefPad,`RefPadRadix] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPad `Whiteout.RefPad
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .explicit `decodePad (ns ++ `decode) :: s.openDecls }

private theorem live (i : ↥(regularIndices 816)) : i.val < 816 ∧ i.val ∉ operands := by
  simpa only [regularIndices,Finset.mem_sdiff,Finset.mem_range,List.mem_toFinset] using i.property

private def rankAt (i : ↥(regularIndices 816)) : Fin 792 :=
  ⟨regularSlot i.val,regular_bound (live i).1 (live i).2⟩

private theorem unique : Function.Bijective rankAt := by
  rw [Fintype.bijective_iff_injective_and_card]
  constructor
  · intro i j eq
    have same : regularSlot i.val = regularSlot j.val := congrArg Fin.val eq
    apply Subtype.ext
    rcases lt_trichotomy i.val j.val with h|h|h
    · exact ((regular_strict h (live i).2).ne same).elim
    · exact h
    · exact ((regular_strict h (live j).2).ne same.symm).elim
  · rw [Fintype.card_coe,Fintype.card_fin,regular_count]
    decide

private def position : ↥(regularIndices 816) ≃ Fin 792 := Equiv.ofBijective rankAt unique

private def regularAt (i : Fin 792) : Fin 816 :=
  ⟨(position.symm i).val,(live _).1⟩

private theorem regular_inverse (i : Fin 816) (h : i.val ∉ operands) :
    regularAt ⟨regularSlot i.val,regular_bound i.isLt h⟩ = i := by
  let x : ↥(regularIndices 816) := ⟨i.val, by simp [regularIndices,h,i.isLt]⟩
  apply Fin.ext
  exact congrArg Subtype.val (position.symm_apply_apply x)

private def operandAt (i : Fin 24) : Fin 816 :=
  let j : Fin operands.length := ⟨i.val,by rw [show operands.length = 24 by decide]; exact i.isLt⟩
  ⟨operands.get j,(show ∀ n ∈ operands, n < 816 by decide) _ (List.get_mem _ _)⟩

private theorem operand_inverse (i : Fin 816) (h : i.val ∈ operands) :
    operandAt ⟨operands.idxOf i.val,operand_index h⟩ = i := by
  apply Fin.ext
  exact List.idxOf_get _

private def pack (fields : Fin 816 → E) (mask : Fin 63 → E) : Message :=
  Message.mk
    (fun i => encode (fields (regularAt ⟨i.val/32,by omega⟩)) ⟨i.val%32,by omega⟩)
    (fun i => encode (fields (operandAt i)))
    (fun i => encode (mask i))

private theorem unpack (fields : Fin 816 → E) (mask : Fin 63 → E) :
    slots (pack fields mask) = fields := by
  funext i
  delta slots
  split
  · next h =>
    change decodePad (encode (fields (operandAt ⟨_,operand_index h⟩))) = _
    rw [operand_inverse i h,decode_encode]
  · next h =>
    refine Eq.trans ?_ (decode_encode (fields i))
    apply congrArg decodePad
    funext j
    have b := regular_bound i.isLt h
    dsimp only [pack]
    have a : (⟨(regularSlot i.val*32+j.val)/32,by omega⟩ : Fin 792) =
        ⟨regularSlot i.val,b⟩ := Fin.ext (by dsimp only; omega)
    have c : (⟨(regularSlot i.val*32+j.val)%32,by omega⟩ : Fin 32) = j :=
      Fin.ext (by dsimp only; omega)
    rw [a,c,regular_inverse i h]

private theorem mask_digit (a : Head) (m : Message) (t : Fin 63) (j : Fin 32) :
    digit (nativeVec a m middle) (packedIndex 99 24 j t.succ) =
      (signed (Message.mask m t j) : ZMod Q) := by
  rw [read_packed a m 24 le_rfl]
  have p : t.succ.val = t.val + 1 := rfl
  delta component
  rw [dite_eq_right (by delta idx; omega),dite_eq_right (by delta idx; omega),
    ite_eq_right (by delta idx; omega)]
  have index : idx 24 j t.succ%256/4-1 = t.val := by delta idx; omega
  have pos : plane (idx 24 j t.succ-74496) = j := Fin.ext (by dsimp only [plane,idx]; omega)
  rw [pos]
  exact congrArg (fun x => (signed (Message.mask m x j) : ZMod Q)) (Fin.ext index)

private theorem read_mask (a : Head) (fields : Fin 816 → E) (mask : Fin 63 → E) (t : Fin 63) :
    packedValue 99 24 (nativeVec a (pack fields mask) middle) t.succ = mask t := by
  exact (congrArg decodeDigits (funext (mask_digit a (pack fields mask) t))).trans
    (decode_encode (mask t))

end
end Whiteout.RefPadScatter
