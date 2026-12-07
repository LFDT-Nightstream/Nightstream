import ProtogaLattice.Proofs.Compiler.Field.Machine
import ProtogaLattice.Implementation.Machines.Bytecode.ByteWindow
import Lean.Data.RArray

/-!
# Compiling arithmetic on the 16 v1 digest lanes to a finite bit-circuit machine

Each arithmetic node reduces its 128-bit output by the v1 modulus. The graph
retains shared gates and reads its operands from the 1,024 input bits.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyFieldProgram

open CompilerModel CompilerCCS Std.Sat Std.Tactic.BVDecide
open Protocols.IVC BytePipeline Turing

inductive Expr where
  | var (i : Fin 16)
  | const (v : F)
  | add (x y : Expr)
  | mul (x y : Expr)

abbrev Lanes := Fin 16 → F

def value (r : Lanes) : Expr → F
  | .var i => r i
  | .const v => v
  | .add x y => value r x + value r y
  | .mul x y => value r x * value r y

def fieldOp (op : BVBinOp) (x y : BVExpr 128) : BVExpr 128 :=
  .bin (.bin x op y) .umod (.const (BitVec.ofNat 128 Params.v1Modulus))

def compile : Expr → BVExpr 128
  | .var i => .var i.val
  | .const v => .const (BitVec.ofNat 128 v.val)
  | .add x y => fieldOp .add (compile x) (compile y)
  | .mul x y => fieldOp .mul (compile x) (compile y)

def assignment (r : Lanes) : BVExpr.Assignment :=
  .branch 16 (.ofFn (fun i => ⟨BitVec.ofNat 128 (r i).val⟩) (by decide)) (.leaf ⟨0#128⟩)

theorem assigned (r : Lanes) (i : Fin 16) :
    (assignment r).get i.val = ⟨BitVec.ofNat 128 (r i).val⟩ := by
  unfold BVExpr.Assignment.get assignment
  rw [Lean.RArray.get_eq_getImpl,Lean.RArray.getImpl,ite_eq_left i.isLt,← Lean.RArray.get_eq_getImpl]
  exact Lean.RArray.get_ofFn _ _ i

theorem past (r : Lanes) (n : ℕ) (hn : 16 ≤ n) : (assignment r).get n = ⟨0#128⟩ := by
  unfold BVExpr.Assignment.get assignment
  simp only [Lean.RArray.get_eq_getImpl,Lean.RArray.getImpl,ite_eq_right (by omega : ¬n<16)]

theorem compile_value (r : Lanes) (e : Expr) :
    (compile e).eval (assignment r) = BitVec.ofNat 128 (value r e).val := by
  induction e with
  | var i => rw [compile,BVExpr.eval_var,assigned]; rfl
  | const b => rfl
  | add x y hx hy | mul x y hx hy =>
    have lx := FieldCircuit.field_width (value r x)
    have ly := FieldCircuit.field_width (value r y)
    have xv : (value r x).val < 2^128 := by omega
    have yv : (value r y).val < 2^128 := by omega
    have sum : (value r x).val + (value r y).val < 2^128 := by omega
    have product : (value r x).val * (value r y).val < 2^128 := by
      have bound := Nat.mul_lt_mul_of_lt_of_le lx ly.le (by decide : 0 < 2^64)
      nlinarith
    apply BitVec.eq_of_toNat_eq
    simp only [compile,fieldOp,BVExpr.eval,hx,hy,BVBinOp.eval,BitVec.toNat_umod,
      BitVec.toNat_add,BitVec.toNat_mul,BitVec.toNat_ofNat,Nat.mod_eq_of_lt xv,Nat.mod_eq_of_lt yv,
      Nat.mod_eq_of_lt (by decide : Params.v1Modulus < 2^128),Nat.mod_eq_of_lt sum,
      Nat.mod_eq_of_lt product,value,Fin.val_mul,Fin.val_add]
    exact (Nat.mod_eq_of_lt (lt_of_lt_of_le (Nat.mod_lt _ (by decide : 0<Params.v1Modulus)) (by decide))).symm

def vector : (m : ℕ) → (Fin m → Expr) → BVExpr (64*m)
  | 0,_ => .const 0
  | m+1,f => .append (vector m (Fin.tail f)) (.extract 0 64 (compile (f 0))) (by omega)

theorem vector_bit (r : Lanes) (m : ℕ) (f : Fin m → Expr) (j : Fin (64*m)) :
    ((vector m f).eval (assignment r)).getLsbD j.val =
      (value r (f ⟨j.val/64,by omega⟩)).val.testBit (j.val%64) := by
  induction m with
  | zero => exact Fin.elim0 j
  | succ m ih =>
    change (BitVec.cast (by omega : 64*m+64=64*(m+1)) (((vector m (Fin.tail f)).eval (assignment r)) ++
      ((compile (f 0)).eval (assignment r)).extractLsb' 0 64)).getLsbD j.val = _
    rw [BitVec.getLsbD_cast,BitVec.getLsbD_append,compile_value]
    split
    next h =>
      have i : (⟨j.val/64,by omega⟩ : Fin (m+1)) = 0 := Fin.ext (by simp; omega)
      simp only [i,Nat.mod_eq_of_lt h,BitVec.getLsbD_extractLsb',Nat.zero_add,BitVec.getLsbD_ofNat,
        h,show j.val<128 by omega,decide_true,Bool.true_and]
    next h =>
      have j' : j.val-64 < 64*m := by omega
      rw [ih (Fin.tail f) ⟨_,j'⟩]
      have idx : (⟨(j.val-64)/64,by omega⟩ : Fin m).succ = ⟨j.val/64,by omega⟩ := Fin.ext (by dsimp; omega)
      simp only [Fin.tail,idx,show (j.val-64)%64 = j.val%64 by omega]

def pin (b : BVBit) : Option (Fin 1024) :=
  if h : b.var<16 ∧ b.idx.val<64 then some ⟨64*b.var+b.idx.val,by omega⟩ else none

def input (r : Lanes) (i : Fin 1024) : Bool :=
  (r ⟨i.val/64,by omega⟩).val.testBit (i.val%64)

theorem pin_bits (r : Lanes) : CompilerAig.atoms pin (input r) = (assignment r).toAIGAssignment := by
  funext b
  rw [BVExpr.Assignment.toAIGAssignment_apply]
  by_cases hv : b.var < 16
  · let i : Fin 16 := ⟨b.var,hv⟩
    rw [assigned r i]
    have small := FieldCircuit.field_width (r i)
    have wide : (r i).val < 2^128 := by omega
    change _ = (BitVec.ofNat 128 (r i).val).toNat.testBit b.idx.val
    rw [BitVec.toNat_ofNat,Nat.mod_eq_of_lt wide]
    by_cases hb : b.idx.val < 64
    · have valid : b.var<16 ∧ b.idx.val<64 := ⟨hv,hb⟩
      simp only [CompilerAig.atoms,pin,dite_eq_left valid,Option.elim_some,input]
      have eqn : (⟨(64*b.var+b.idx.val)/64,by omega⟩ : Fin 16) = i := Fin.ext (by dsimp [i]; omega)
      rw [eqn,show (64*b.var+b.idx.val)%64 = b.idx.val by omega]
    · have zero := Nat.testBit_lt_two_pow (small.trans_le (Nat.pow_le_pow_right (by decide) (by omega : 64 ≤ b.idx.val)))
      simp [CompilerAig.atoms,pin,hb,zero]
  · rw [past r b.var (by omega)]
    simp [CompilerAig.atoms,pin,hv]

def graph {m : ℕ} (f : Fin m → Expr) := (BVExpr.bitblast AIG.empty ⟨vector m f,BVExpr.Cache.empty⟩).result.val

def outputs {m : ℕ} (f : Fin m → Expr) := List.ofFn fun i : Fin (64*m) => (graph f).vec.get i i.isLt

def encode {m : ℕ} (r : Fin m → F) := List.ofFn fun i : Fin (64*m) =>
  CompilerAig.ascii ((r ⟨i.val/64,by omega⟩).val.testBit (i.val%64))

theorem outputs_correct {m : ℕ} (f : Fin m → Expr) (r : Lanes) :
    (outputs f).map (fun ref => CompilerAig.ascii (AIG.denote (CompilerAig.atoms pin (input r)) ⟨(graph f).aig,ref⟩)) =
      encode (fun j => value r (f j)) := by
  rw [outputs,List.map_ofFn]
  apply congrArg List.ofFn
  funext i
  apply congrArg CompilerAig.ascii
  have h := BVExpr.denote_bitblast AIG.empty ⟨vector m f,BVExpr.Cache.empty⟩ (assignment r)
    (BVExpr.Cache.Inv_empty _) i i.isLt
  exact (congrArg (fun g => AIG.denote g ⟨(graph f).aig,(graph f).vec.get i i.isLt⟩) (pin_bits r)).trans
    (h.trans (vector_bit r m f i))

def program {m : ℕ} (f : Fin m → Expr) : Routine :=
  ⟨(⟨ByteProgram.io,(),0,(CompilerAig.machine (graph f).aig pin (outputs f)).m⟩ :
    Program (ByteProgram.StackId ((graph f).aig.decls.size+1024)) Unit UInt8)⟩

theorem run {m : ℕ} (f : Fin m → Expr) :
    Feasible (controlSize (program f).machine) 1 (fun p : Lanes × List UInt8 => encode p.1 ++ p.2)
      (fun p => encode (fun j => value p.1 (f j)) ++ p.2) := by
  refine ⟨program f,le_rfl,fun ⟨r,tail⟩ => ⟨{steps := 1,steps_le_m := le_rfl,evals_in_steps := ?_}⟩⟩
  have h := CompilerAig.steps (graph f).aig pin (outputs f) (input r) tail
  rw [outputs_correct] at h
  exact h

end ProtogaLattice.Exec.IVC.LaneCost.KeyFieldProgram
