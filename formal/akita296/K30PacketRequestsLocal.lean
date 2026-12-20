import K30Certificate
import W24ReportLocal

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.K30.Packet

open NightstreamFPrime.Spec.Compression.Akita
open K30Schedule (Registered)
open Fresh24.W24.Meter (Local segment_local tier_local terminal_local)

variable {r : Registered} {E Wire Mid : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra Zq E] [Degree2 E] {total : ℕ}
  (x : Packet r E Wire Mid total) (s : Supply)

theorem locality : Local (x.body s) := by
  apply segment_local
  apply segment_local
  cases r
  all_goals
    apply segment_local
    apply tier_local
    apply segment_local
    apply tier_local
    apply tier_local
    apply tier_local
    apply tier_local
    apply tier_local
    apply tier_local
    exact terminal_local

end ProtogaLattice.Akita.K30.Packet

#audit_axioms ProtogaLattice.Akita.K30.Packet.locality
