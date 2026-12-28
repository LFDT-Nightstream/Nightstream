import tests.Whiteout.SaltDigits

/-! # Unpacking all regular, operand and stage pad positions -/

namespace Whiteout.RefPad
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`SaltDigits] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def regularIndices (n : ℕ) := Finset.range n \ operands.toFinset

private theorem regular_count (n : ℕ) : (regularIndices n).card = regularSlot n := by
  have uniq : operands.Nodup := by decide
  have lower : (operands.filter (· < n)).toFinset = Finset.range n ∩ operands.toFinset := by
    ext k
    simp [and_comm]
  have cut : regularIndices n = Finset.range n \ (Finset.range n ∩ operands.toFinset) := by
    ext k
    simp [regularIndices]
  rw [cut,Finset.card_sdiff_of_subset Finset.inter_subset_left,Finset.card_range,← lower,
    List.toFinset_card_of_nodup (uniq.filter _)]
  rfl

private theorem regular_strict {i j : ℕ} (lt : i < j) (h : i ∉ operands) :
    regularSlot i < regularSlot j := by
  rw [← regular_count,← regular_count]
  apply Finset.card_lt_card
  refine ⟨Finset.sdiff_subset_sdiff (Finset.range_mono lt.le) (by rfl), ?_⟩
  intro back
  have has : i ∈ regularIndices j := by simp [regularIndices,lt,h]
  have bad := back has
  simp [regularIndices] at bad

private theorem regular_bound {i : ℕ} (hi : i < 816) (h : i ∉ operands) :
    regularSlot i < 792 :=
  (regular_strict hi h).trans_le (by decide)

private def decode (x : Fin 32 → Nibble) := decodeDigits fun j => (signed (x j) : ZMod Q)

private def slots (m : Message) (i : Fin 816) :=
  if h : i.val ∈ operands then decode (Message.operand m ⟨_,operand_index h⟩)
  else decode (fun j => Message.regular m ⟨regularSlot i.val * 32 + j.val, by
    have := regular_bound i.isLt h
    omega⟩)

variable (a : Head) (m : Message)

private theorem rd (n : ℕ) (h : n < 76544) :
    digit (nativeVec a m middle) (padStart+n) = (component m n : ZMod Q) := by
  delta nativeVec
  rw [response_digit _ _ (by delta padStart; omega)]
  delta flat
  rw [ite_eq_right (by delta padStart; omega),ite_eq_left (by delta padStart; omega),
    show padStart+n-1310976 = n by delta padStart; omega]

private theorem regular_digit (i : ℕ) (h : i < 792) (j : Fin 32) :
    digit (nativeVec a m middle) (regularIndex i j) =
      (signed (Message.regular m ⟨i*32+j.val,by omega⟩) : ZMod Q) := by
  delta regularIndex
  rw [add_assoc,rd a m _ (by omega)]
  delta component
  rw [dite_eq_left (by omega)]

private def idx (i : ℕ) (j : Fin 32) (t : Fin 64) :=
  25344 + i*2048 + j.val/4*256 + t.val*4 + j.val%4

private theorem read_packed (i : ℕ) (hi : i ≤ 24) (j : Fin 32) (t : Fin 64) :
    digit (nativeVec a m middle) (packedIndex 99 i j t) =
      (component m (idx i j t) : ZMod Q) := by
  rw [show packedIndex 99 i j t = padStart + idx i j t by delta packedIndex idx; omega]
  exact rd a m _ (by delta idx; omega)

private theorem operand_digit (i : ℕ) (hi : i < 24) (j : Fin 32) :
    digit (nativeVec a m middle) (packedIndex 99 i j 0) =
      (signed (Message.operand m ⟨i,hi⟩ j) : ZMod Q) := by
  rw [read_packed a m i hi.le]
  have hj : (0 : Fin 64).val = 0 := rfl
  delta component
  rw [dite_eq_right (by delta idx; omega),dite_eq_left (by delta idx; omega),
    ite_eq_left (by delta idx; omega)]
  have index : (idx i j 0-25344)/2048 = i := by delta idx; omega
  have pos : plane (idx i j 0-25344) = j := Fin.ext (by dsimp only [plane,idx]; omega)
  rw [pos]
  exact congrArg (fun x => (signed (Message.operand m x j) : ZMod Q)) (Fin.ext index)

private theorem mask : packedValue 99 24 (nativeVec a m middle) 0 = 0 := by
  have h (j : Fin 32) : component m (idx 24 j 0) = 0 := by
    have hz : (0 : Fin 64).val = 0 := rfl
    delta component
    rw [dite_eq_right (by delta idx; omega),dite_eq_right (by delta idx; omega),
      ite_eq_left (by delta idx; omega)]
  simp only [packedValue,decodeDigits,read_packed a m 24 le_rfl,h,Int.cast_zero,map_zero,mul_zero,
    Finset.sum_const_zero]

private theorem scalar : ∀ i, i < 24 → IsScalar (nativeVec a m middle) (packed 99 i) := by
  intro i hi
  apply scalar_of_tail
  intro t ht
  have nonzero : t.val ≠ 0 := fun hz => ht (Fin.ext hz)
  have h (j : Fin 32) : component m (idx i j t) = 0 := by
    delta component
    rw [dite_eq_right (by delta idx; omega),dite_eq_left (by delta idx; omega),
      ite_eq_right (by delta idx; omega)]
  rw [packed_coeff]
  simp only [packedValue,decodeDigits,read_packed a m i hi.le,h,Int.cast_zero,map_zero,mul_zero,
    Finset.sum_const_zero]

private theorem values (i : Fin 816) :
    value (nativeVec a m middle) (slotTerm i.val) = slots m i := by
  rw [slot_value]
  by_cases h : i.val ∈ operands
  · rw [ite_eq_left h,slots,dite_eq_left h]
    exact congrArg decodeDigits (funext (operand_digit a m _ (operand_index h)))
  · rw [ite_eq_right h,slots,dite_eq_right h]
    exact congrArg decodeDigits (funext (regular_digit a m _ (regular_bound i.isLt h)))

private theorem app : pads appPads (nativeVec a m middle) = fun i => slots m ⟨i.val,by omega⟩ :=
  funext fun i => values a m ⟨i.val,by omega⟩

private def stageIndex (i j : Fin 3) : Fin 816 :=
  ![![451,813,521],![606,814,670],![751,815,812]] i j

private theorem stage (i j : Fin 3) :
    value (nativeVec a m middle) (packed 99 (15 + 3*i.val + j.val)) = slots m (stageIndex i j) := by
  have eq : slotTerm (n := slices) (stageIndex i j).val = packed 99 (15 + 3*i.val + j.val) := by
    fin_cases i <;> fin_cases j <;> rfl
  rw [← eq,values]

end
end Whiteout.RefPad
