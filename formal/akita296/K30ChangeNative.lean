import K30ChangeCircuit
import W22NativeRows

/-! # DR-039. Check compact history projections against unpadded native rows -/

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.K30.Change.Native

open Exec Memory Memory.Joint NativeRows Protocols.Memory HistoryBlock

variable (p : Geometry) (prog : Program) (rom : Rom p) (B : Block) (plan : NativeRows.Plan)

def check : Bool :=
  (List.finRange 4).all (fun i =>
    isZero (plan.readColumn true (priorBase p prog + i.val) - Expr.var (1 + i.val))) &&
  plan.check B (bundle p prog rom) true

theorem columns (checked : check p prog rom B plan = true) :
    ColumnCorrespondence p prog rom B (plan.readEnv B) := by
  obtain ⟨prior, ok⟩ := Bool.and_eq_true_iff.mp checked
  intro z w valid
  refine ⟨plan.holdsAt (state := true) (targets p prog rom) ok valid, ?_⟩
  funext i
  have eq := isZero_sound (B.env z w) (List.all_eq_true.mp prior i (List.mem_finRange i))
  rw [Expr.eval_sub, sub_eq_zero, Expr.eval_var, Circuit.Block.env_state] at eq
  exact eq.symm

end ProtogaLattice.Akita.K30.Change.Native

#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.readColumn
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.readEnv
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.values
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.readColumn_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.holdsAt
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.check
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.columns
