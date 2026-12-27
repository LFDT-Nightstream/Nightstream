import tests.Whiteout.NativeRows
import tests.Whiteout.ResidualShape

/-! # The registered create layout in setup order -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

abbrev slices := 22036

def operands : List ℕ :=
  Residual.registeredOperands ++ [451,813,521,606,814,670,751,815,812]

def regularSlot (i : ℕ) := i - (operands.filter (· < i)).length

def slotTerm {n : ℕ} (i : ℕ) : Term n :=
  if i ∈ operands then packed 99 (operands.idxOf i) else regular (regularSlot i)

def appPads {n : ℕ} : Slots (Term n) := fun i => slotTerm i.val

theorem slot_value {n : ℕ} (s : Vec n) (i : ℕ) :
    value s (slotTerm i) =
      if i ∈ operands then packedValue 99 (operands.idxOf i) s 0
      else decodeDigits (fun h => digit s (regularIndex (regularSlot i) h)) := by
  unfold slotTerm
  split
  · exact packed_coeff ..
  · exact regular_ct ..

theorem endpoint_pad {n : ℕ} (s : Vec n) :
    pads appPads s 358 = decodeDigits (fun h => digit s (regularIndex 343 h)) := by
  change value s (slotTerm 358) = _
  rw [slot_value,ite_eq_right (by decide : 358 ∉ operands),
    show regularSlot 358 = 343 by decide]

theorem operand_index {i : ℕ} (h : i ∈ operands) : operands.idxOf i < 24 := by
  rw [show 24 = operands.length by decide]
  exact List.idxOf_lt_length_iff.mpr h

def Aligned (rel : Residual.Relation E) :=
  rel.products.map Residual.ProductRow.layout = Residual.productLayout

theorem app_length {rel : Residual.Relation E} (h : Aligned rel) : rel.products.length = 14 := by
  rw [← List.length_map (f := Residual.ProductRow.layout),h]
  rfl

private theorem left_operands : ∀ l ∈ Residual.productLayout,
    ∀ p ∈ l.pairs, p.1 ∈ operands := by
  decide

theorem app_operands {rel : Residual.Relation E} (h : Aligned rel)
    (row : Residual.ProductRow E) (hr : row ∈ rel.products)
    (q : Residual.ProductPair E) (hq : q ∈ row.first :: row.rest) : q.pad.val ∈ operands := by
  have layout : row.layout ∈ Residual.productLayout := h ▸ List.mem_map_of_mem hr
  exact left_operands _ layout (q.pad.val, q.y.indices) (List.mem_map.mpr ⟨q,hq,rfl⟩)

theorem app_inputs {rel : Residual.Relation E} (h : Aligned rel) {n : ℕ} {s : Vec n}
    (sc : ∀ i, i < 24 → IsScalar s (packed 99 i)) :
    ∀ row ∈ rel.products, ScalarInputs appPads s row := by
  intro row hr q hq
  have mem := app_operands h row hr q hq
  rw [appPads,slotTerm,ite_eq_left mem]
  exact sc _ (operand_index mem)

end
end Whiteout.Native
