import W24CreateVerifier
import W24CreateEndpoints

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Transaction

open Exec.IVC.CompactLane.Direct.ThreeRun (Registered)
open Fin.CommRing

theorem small_iff (tx : Create) (r : Registered) :
    ExecutesCreate tx (smallEndpoints r) (SmallRuns r) ↔
      Compact.InvocationHistory r ∧ check tx (smallEndpoints r) = true :=
  execution_iff ⟨fun ⟨t, clear, runs, _⟩ => ⟨t, clear, runs⟩, smallEndpoints_of_invocationHistory r⟩

theorem linked_iff (tx : Create) (r : Pieces.V2.Registered) :
    ExecutesCreate tx (linkedEndpoints r) (LinkedRuns r) ↔
      Starstream.TrueStatement r ∧ check tx (linkedEndpoints r) = true := by
  refine execution_iff ⟨?_, linkedEndpoints_of_trueStatement r⟩
  rintro ⟨t, clear, w, evidence, runs, _⟩
  exact (Pieces.V2.history_iff r).mpr ⟨t, clear, w, evidence, runs⟩

theorem history_iff {Id : Type} {n : ℕ} (tx : Create) (cfg : History.Policy Id n) (entry : Id) :
    let r := cfg.registry entry
    ExecutesCreate tx (historyEndpoints r) (HistoryRuns r) ↔
      History.Valid cfg entry ∧ check tx (historyEndpoints r) = true :=
  execution_iff ⟨fun ⟨ts, clear, runs, _⟩ => ⟨ts, clear, runs⟩, historyEndpoints_of_valid cfg entry⟩

end ProtogaLattice.Akita.Fresh24.Transaction

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.small_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.linked_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.history_iff
