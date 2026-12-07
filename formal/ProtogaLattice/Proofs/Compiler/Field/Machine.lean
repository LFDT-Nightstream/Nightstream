import ProtogaLattice.Implementation.IVC.Compiler.Gates.AigMachine

/-!
# Finite machines for v1 field operations on two 64-bit inputs
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FieldMachine

open Turing Std.Sat Std.Tactic.BVDecide CompilerAig

def pin (b : BVBit) : Option (Fin (64+64)) := if h : b.idx.val < 64 then
  if b.var = 0 then some ((⟨b.idx.val,h⟩ : Fin 64).castAdd 64) else some (Fin.natAdd 64 ⟨b.idx.val,h⟩)
  else none

def input (x y : F) : Fin (64+64) → Bool :=
  Fin.addCases (fun i => x.val.testBit i.val) (fun i => y.val.testBit i.val)

theorem input_left (x y : F) (i : Fin 64) : input x y (i.castAdd 64) = x.val.testBit i.val := Fin.addCases_left ..

theorem input_right (x y : F) (i : Fin 64) : input x y (Fin.natAdd 64 i) = y.val.testBit i.val := Fin.addCases_right ..

def packed (x : F) : List UInt8 := List.ofFn fun i : Fin 64 => ascii (x.val.testBit i.val)

theorem pack_input (x y : F) : List.ofFn (fun i => ascii (input x y i)) = packed x ++ packed y := by
  rw [List.ofFn_add]
  change (List.ofFn fun i : Fin 64 => ascii (input x y (i.castAdd 64))) ++
      (List.ofFn fun i : Fin 64 => ascii (input x y (Fin.natAdd 64 i))) = _
  simp only [input_left,input_right,packed]

theorem get_assign (x y : F) (i : ℕ) : ((FieldCircuit.assign x y).get i).bv.toNat =
    if i = 0 then x.val else y.val := by
  cases i with
  | zero => exact Nat.mod_eq_of_lt (lt_trans (FieldCircuit.field_width x) (by decide))
  | succ i =>
    change (BitVec.ofNat 128 y.val).toNat = _
    rw [ite_eq_right (by omega)]
    exact Nat.mod_eq_of_lt (lt_trans (FieldCircuit.field_width y) (by decide))

theorem atom_input (x y : F) : atoms pin (input x y) = (FieldCircuit.assign x y).toAIGAssignment := by
  funext b
  rw [BVExpr.Assignment.toAIGAssignment_apply]
  change _ = ((FieldCircuit.assign x y).get b.var).bv.toNat.testBit b.idx.val
  rw [get_assign]
  by_cases valid : b.idx.val < 64
  · by_cases first : b.var=0
    · simp only [atoms,pin,valid,first,ite_true,dite_eq_left,Option.elim_some,input_left]
    · simp only [atoms,pin,valid,first,ite_false,dite_eq_left,Option.elim_some,input_right]
  · have high (u : F) : u.val.testBit b.idx.val = false :=
      Nat.testBit_lt_two_pow ((FieldCircuit.field_width u).trans_le (Nat.pow_le_pow_right (by decide) (by omega)))
    by_cases first : b.var=0 <;> simp [atoms,pin,first,valid,high]

def refs (mul : Bool) := List.ofFn fun j : Fin 64 => (FieldCircuit.graph mul).vec.get j.val j.isLt

def machine (mul : Bool) := CompilerAig.machine (FieldCircuit.graph mul).aig pin (refs mul)

/-- Both operands and the answer contain exactly 64 bits in increasing bit order. The
machine preserves an arbitrary suffix and visits each shared circuit node in dependency order. -/
theorem steps (mul : Bool) (x y : F) (tail : List UInt8) :
    (machine mul).step (initList (machine mul) (packed x ++ (packed y ++ tail))) =
      some (haltList (machine mul) (packed (FieldCircuit.value mul x y) ++ tail)) := by
  have ran := CompilerAig.steps (FieldCircuit.graph mul).aig pin (refs mul) (input x y) tail
  rw [pack_input,List.append_assoc] at ran
  have converted : (refs mul).map (fun x' => ascii (AIG.denote (atoms pin (input x y)) ⟨(FieldCircuit.graph mul).aig,x'⟩)) =
      packed (FieldCircuit.value mul x y) := by
    rw [atom_input]
    simp only [refs,List.map_ofFn,Function.comp_def,FieldCircuit.graph_bit,packed]
  rw [converted] at ran
  exact ran

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FieldMachine
