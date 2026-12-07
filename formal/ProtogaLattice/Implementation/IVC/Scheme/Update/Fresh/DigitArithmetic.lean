import ProtogaLattice.Proofs.Compiler.Field.Machine
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockFold

/-!
# Horner evaluation of little-endian DR-033 column digits
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshDigitArithmetic

open Protocols.IVC Turing CompilerModel CompilerModel.CompilerCCS Std.Sat Std.Tactic.BVDecide CompilerAig

def update (acc digit : F) := digit + 3*acc

def expression : BVExpr 64 :=
  let mul : BVExpr 66 := .bin (.var 1) .mul (.const 3)
  let add : BVExpr 66 := .bin (.var 0) .add mul
  .extract 0 64 (.bin add .umod (.const (BitVec.ofNat 66 Params.v1Modulus)))

theorem evaluate (acc digit : F) :
    expression.eval (FieldCircuit.assign digit acc) = BitVec.ofNat 64 (update acc digit).val := by
  have x := FieldCircuit.field_width acc
  have y := FieldCircuit.field_width digit
  apply BitVec.eq_of_toNat_eq
  change (BitVec.extractLsb' 0 64 ((((BitVec.ofNat 128 digit.val).setWidth 66) + ((BitVec.ofNat 128 acc.val).setWidth 66)*3) %
    BitVec.ofNat 66 Params.v1Modulus)).toNat = _
  simp only [BitVec.setWidth_ofNat_of_le (by decide : 66 ≤ 128),BitVec.extractLsb'_toNat,Nat.shiftRight_zero,BitVec.toNat_umod,BitVec.toNat_add,
    BitVec.toNat_mul,BitVec.toNat_ofNat,update,Fin.val_add,Fin.val_mul]
  norm_num [Nat.mod_eq_of_lt (show acc.val < 2^66 by omega),
    Nat.mod_eq_of_lt (show digit.val < 2^66 by omega),Params.v1Modulus] at *
  have fits : digit.val+acc.val*3 < 2^66 := by omega
  norm_num at fits
  rw [Nat.mod_eq_of_lt fits]
  simp [Nat.mul_comm]

def graph : AIG.RefVecEntry BVBit 64 := (BVExpr.bitblast AIG.empty ⟨expression,BVExpr.Cache.empty⟩).result.val

theorem bit (acc digit : F) (i : Fin 64) :
    AIG.denote (FieldCircuit.assign digit acc).toAIGAssignment ⟨graph.aig,graph.vec.get i i.isLt⟩ =
      (update acc digit).val.testBit i.val := by
  have h := BVExpr.denote_bitblast AIG.empty ⟨expression,BVExpr.Cache.empty⟩ (FieldCircuit.assign digit acc)
    (BVExpr.Cache.Inv_empty _) i i.isLt
  change _ = (expression.eval (FieldCircuit.assign digit acc)).getLsbD i.val at h
  rw [evaluate] at h
  unfold graph
  simpa only [BitVec.getLsbD_ofNat,decide_eq_true i.isLt,Bool.true_and] using h

def refs := List.ofFn fun j : Fin 64 => graph.vec.get j.val j.isLt

def program : BytePipeline.Program (LaneCost.ByteProgram.StackId (graph.aig.decls.size+(64+64))) Unit UInt8 :=
  ⟨.inr false,(),0,(CompilerAig.machine graph.aig FieldMachine.pin refs).m⟩

theorem step (acc digit : F) : Nonempty (TM2OutputsInTime program.tm
    (FieldMachine.packed digit ++ FieldMachine.packed acc) (some (FieldMachine.packed (update acc digit))) 1) := by
  have ran := CompilerAig.steps graph.aig FieldMachine.pin refs (FieldMachine.input digit acc) []
  rw [FieldMachine.pack_input,List.append_nil,List.append_nil] at ran
  have out : refs.map (fun r => ascii (AIG.denote (atoms FieldMachine.pin (FieldMachine.input digit acc)) ⟨graph.aig,r⟩)) =
      FieldMachine.packed (update acc digit) := by
    rw [FieldMachine.atom_input]
    simp only [refs,List.map_ofFn,Function.comp_def,bit,FieldMachine.packed]
  rw [out] at ran
  exact ⟨{ steps := 1, steps_le_m := le_rfl, evals_in_steps := ran }⟩

theorem fold (digits : List F) (acc : F) :
    Nonempty (TM2OutputsInTime (BytePipeline.BlockFold.program program 64 64).tm
      (FieldMachine.packed acc ++ digits.flatMap FieldMachine.packed)
      (some (FieldMachine.packed (digits.foldl update acc))) (digits.length*3+3)) :=
  BytePipeline.BlockFold.fold_time program 64 64 1 _ _ update (fun _ => List.length_ofFn)
    (by decide) (fun _ => List.length_ofFn) step digits acc

theorem radix {n : ℕ} (f : Fin n → F) :
    (List.ofFn f).reverse.foldl update 0 = sumFin (fun i => Fin.ofNat _ (3^i.val) * f i) := by
  apply toZ_injective
  rw [toZ_sumFin]
  simp only [toZ_mul,toZ_ofNat,Nat.cast_pow,Nat.cast_ofNat]
  induction n with
  | zero => simp [toZ_zero]
  | succ n ih =>
    rw [List.ofFn_succ,List.reverse_cons,List.foldl_append,Fin.sum_univ_succ]
    simp only [List.foldl_cons,List.foldl_nil,update,toZ_add,toZ_mul,Fin.val_zero,pow_zero,one_mul,Fin.val_succ]
    rw [ih,Finset.mul_sum]
    norm_num [toZ] at *
    simp only [pow_succ]
    ring_nf

theorem circuit_control :
    controlSize program.tm = 257 + 257*(graph.aig.decls.size+130) + statementSize program.tm (program.code ()) := by
  rw [BytePipeline.program_control]
  have card : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩)
  have stackCount (m : ℕ) : Fintype.card (LaneCost.ByteProgram.StackId m) = m+2 := by
    change Fintype.card (Fin m ⊕ Bool) = _
    rw [Fintype.card_sum,Fintype.card_fin,Fintype.card_bool]
  rw [card,Fintype.card_unit,stackCount,Fintype.sum_unique]

theorem column_control :
    controlSize (BytePipeline.BlockFold.program program 64 64).tm = controlSize program.tm + 1810 := by
  rw [BytePipeline.BlockFold.control]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshDigitArithmetic
