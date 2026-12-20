import K30ChangeCompactLaw
import W24HistoryObserverQuery

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Compact

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Fresh24.W24
attribute [local instance low] Classical.propDecidable
attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

noncomputable section

variable {D : Deployment} {M : Type} {X A B : Type} (φ : Key D M → TypedReply × B → B)
  (aux : Point D M → B) (hash : Hash) (run : Experiment D M B A)
  (output : A → Submission D X M)

noncomputable def compile : Prover D X M :=
  Lazy.Probe.bind (comp resolve (fun p => φ p.base) aux hash run (fun _ => none) [])
    fun x => .done (output x.1)

theorem compile_run (table : Key D M → TypedReply) :
    (compile φ aux hash run output).run table =
      output (run.eval (oracle resolve (fun p => φ p.base) table aux hash run []) hash) := by
  rw [compile, HistoryObserver.bind_run, comp_run]
  exact congrArg output (simulate_oracle resolve (fun p => φ p.base) table aux hash run [])

private theorem return_bound {K V X Y : Type} {p : OracleComp K V X} {q : ℕ}
    (bounded : p.QueryBound q) (f : X → Y) :
    (Lazy.Probe.bind p (fun x => .done (f x))).QueryBound q := by
  induction bounded with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

theorem compile_bound {q d : ℕ} (bounded : run.Bound q d) :
    (compile φ aux hash run output).QueryBound q :=
  return_bound (comp_bound resolve (fun p => φ p.base) aux hash bounded (fun _ => none) [])
    (fun x => output x.1)

end
end ProtogaLattice.Akita.K30.Change.Compact

#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.compile_run
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.compile_bound
