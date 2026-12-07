import ProtogaLattice.Implementation.Machines.Bytecode.TypedSubroutine
import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime

/-! # Finite-control cost of a TM2 statement under a change of stack indices -/

namespace ProtogaLattice.Protocols.IVC.TypedSubroutine

open Turing

def nodes {K L V : Type} {A : K → Type} : TM2.Stmt A L V → ℕ
  | .push _ _ k | .peek _ _ k | .pop _ _ k | .load _ k => 1 + nodes k
  | .branch _ k l => 1 + nodes k + nodes l
  | .goto _ | .halt => 1

theorem nodes_eq (m : FinTM2) (s : m.Stmt) : statementSize m s = nodes s := by
  induction s <;> simp_all [statementSize,nodes]

theorem Call.nodes_code {K J L V M W : Type} {B : J → Type} (c : Call K B L V M W) (s : c.SourceCode) :
    nodes (c.code s) = nodes s := by
  induction s <;> simp_all [Call.code,nodes]

theorem nodes_cast {K L V : Type} {A B : K → Type} (h : A=B) (s : TM2.Stmt A L V) :
    nodes (cast (congrArg (fun g => TM2.Stmt g L V) h) s) = nodes s := by cases h; rfl

end ProtogaLattice.Protocols.IVC.TypedSubroutine
