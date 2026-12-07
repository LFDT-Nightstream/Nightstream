import ProtogaLattice.Spec.IVC.Compiler.Model
import Std.Tactic.BVDecide.Bitblast.BVExpr.Circuit.Lemmas.Expr

/-!
# Bit circuits for the source compiler's v1 field addition and multiplication

The standard-library bitblaster shares intermediate AND gates. The product and remainder
use 128-bit operations, so multiplication of two canonical field values cannot wrap.
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FieldCircuit

open Std.Sat Std.Tactic.BVDecide

def value (mul : Bool) (x y : F) : F := if mul then x*y else x+y

def expression (mul : Bool) : BVExpr 64 :=
  let op := if mul then BVBinOp.mul else BVBinOp.add
  let raw : BVExpr 128 := .bin (.var 0) op (.var 1)
  .extract 0 64 (.bin raw .umod (.const (BitVec.ofNat 128 Params.v1Modulus)))

def assign (x y : F) : BVExpr.Assignment :=
  .branch 1 (.leaf ⟨BitVec.ofNat 128 x.val⟩) (.leaf ⟨BitVec.ofNat 128 y.val⟩)

theorem field_width (x : F) : x.val < 2^64 := by have := x.isLt; unfold Params.v1Modulus at this; omega

theorem expression_value (mul : Bool) (x y : F) :
    (expression mul).eval (assign x y) = BitVec.ofNat 64 (value mul x y).val := by
  have hx := field_width x
  have hy := field_width y
  have x128 : x.val < 2^128 := by omega
  have y128 : y.val < 2^128 := by omega
  have sum : x.val+y.val < 2^128 := by omega
  have product : x.val*y.val < 2^128 := by
    have h := Nat.mul_lt_mul_of_lt_of_le hx hy.le (by decide : 0 < 2^64)
    nlinarith
  have q128 : Params.v1Modulus < 2^128 := by decide
  let X := BitVec.ofNat 128 x.val
  let Y := BitVec.ofNat 128 y.val
  let Q := BitVec.ofNat 128 Params.v1Modulus
  have xv : X.toNat = x.val := Nat.mod_eq_of_lt x128
  have yv : Y.toNat = y.val := Nat.mod_eq_of_lt y128
  have qv : Q.toNat = Params.v1Modulus := Nat.mod_eq_of_lt q128
  apply BitVec.eq_of_toNat_eq
  cases mul with
  | false =>
    change (BitVec.extractLsb' 0 64 ((X+Y)%Q)).toNat = (BitVec.ofNat 64 ((x+y).val)).toNat
    simp only [BitVec.extractLsb'_toNat,Nat.shiftRight_zero,BitVec.toNat_umod,BitVec.toNat_add,xv,yv,qv,
      Nat.mod_eq_of_lt sum,BitVec.toNat_ofNat,Fin.val_add]
  | true =>
    change (BitVec.extractLsb' 0 64 ((X*Y)%Q)).toNat = (BitVec.ofNat 64 ((x*y).val)).toNat
    simp only [BitVec.extractLsb'_toNat,Nat.shiftRight_zero,BitVec.toNat_umod,BitVec.toNat_mul,xv,yv,qv,
      Nat.mod_eq_of_lt product,BitVec.toNat_ofNat,Fin.val_mul]

def graph (mul : Bool) : AIG.RefVecEntry BVBit 64 :=
  (BVExpr.bitblast AIG.empty ⟨expression mul,BVExpr.Cache.empty⟩).result.val

/-- Every output node computes the matching bit of the canonical field result. -/
theorem graph_bit (mul : Bool) (x y : F) (i : Fin 64) :
    AIG.denote (assign x y).toAIGAssignment ⟨(graph mul).aig,(graph mul).vec.get i i.isLt⟩ =
      (value mul x y).val.testBit i.val := by
  have h := BVExpr.denote_bitblast AIG.empty ⟨expression mul,BVExpr.Cache.empty⟩ (assign x y)
    (BVExpr.Cache.Inv_empty _) i i.isLt
  change _ = ((expression mul).eval (assign x y)).getLsbD i.val at h
  rw [expression_value] at h
  unfold graph
  simpa only [BitVec.getLsbD_ofNat,decide_eq_true i.isLt,Bool.true_and] using h

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FieldCircuit
