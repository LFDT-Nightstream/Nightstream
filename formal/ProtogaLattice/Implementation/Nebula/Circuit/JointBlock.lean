import ProtogaLattice.Implementation.Nebula.Circuit.JointRom
import ProtogaLattice.Implementation.Nebula.Circuit.JointBundle

/-! # DR-041. Application states and memory words at each step boundary -/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory Unified
variable {p : Geometry} {a : AppShape}

def Inputs.machine (x : Inputs p a) (last : Bool) := if last then x.after else x.before

def Inputs.state (x : Inputs p a) (last : Bool) := if last then x.app.appOut else x.app.appIn

def Inputs.point (x : Inputs p a) (last : Bool) := (x.state last,image p (x.machine last))

namespace Layout

def imageWords (p : Geometry) (a : AppShape) (last : Bool) : List Expr :=
  List.ofFn fun i => Expr.bits (if last then finalValue p a i else initial p a i)

theorem imageWords_eval (last : Bool) {v : Env} (bits : (values p a v).Bits) :
    (imageWords p a last).map (Expr.eval v) =
      (List.ofFn (image p ((values p a v).machine last))).map natWord := by
  rw [imageWords,List.map_ofFn,List.map_ofFn]
  apply congrArg List.ofFn
  funext i
  cases last
  · simp only [Function.comp_apply,Bool.false_eq_true,ite_false,Inputs.machine,
      Inputs.image_before,Expr.eval_bits]
    exact bitsWord_eq (bits.initial i)
  · simp only [Function.comp_apply,ite_true,Inputs.machine,Inputs.image_after,Expr.eval_bits,
      finalValue_values]
    exact bitsWord_eq (bits.finalValue i)

end Layout

end ProtogaLattice.Exec.Memory.Joint
