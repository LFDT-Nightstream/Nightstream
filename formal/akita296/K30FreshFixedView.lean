import K30FreshTable
import K30FreshRisk

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

open NightstreamFPrime.Spec.RandomOracle

namespace Tree

variable {Addr Z K Out : Type} (view : Z → K)

def fixedView : Tree Addr Z K Out → OracleComp Addr Ticket Out
  | .done x => .done x
  | .ticket p next => .query p fun y => fixedView (next y)
  | .extra z next => fixedView (next (view z))

theorem fixedView_bound {t : Tree Addr Z K Out} {n : ℕ} (bounded : t.Bounded n) :
    (t.fixedView view).QueryBound n := by
  suffices ∀ m, n ≤ m → (t.fixedView view).QueryBound m from this n le_rfl
  induction bounded with
  | done => exact fun _ _ => .done _ _
  | ticket p k q _ ih =>
    rintro (_ | m) h
    · omega
    · exact .query _ _ m fun y => ih y m (by omega)
  | extra z k q _ ih =>
    exact fun m h => ih (view z) m (by omega)

variable (t : Tree Addr Z K Out) (h : Addr → Ticket)

theorem fixedView_run : (t.fixedView view).run h = t.run h view := by
  induction t with
  | done => rfl
  | ticket p _ ih => exact ih (h p)
  | extra z _ ih => exact ih (view z)

theorem fixedView_queries :
    (t.fixedView view).queries h = (t.queries h view).filterMap Sum.getLeft? := by
  induction t with
  | done => rfl
  | ticket p _ ih => exact congrArg (List.cons p) (ih (h p))
  | extra z _ ih => exact ih (view z)

end Tree

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.fixedView
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.fixedView_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.fixedView_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.fixedView_queries
