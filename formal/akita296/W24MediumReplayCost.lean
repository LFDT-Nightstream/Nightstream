import W24CreateReplayCost
import W24MediumCertified

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 640000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open Factored.Small.Ideal
open Starstream.Work.Bytes (compile)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

theorem replay_cost {l : Ledger} {Seed : Type} [Fintype Seed]
    (base : Registration l) (a : Producer l Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) :
    let r := Native.bindSession base
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let typed := compile Short.encoding (adapt r a)
    let p := Pieces.V2.Linked.Verifier.reduction r.protocol typed
    Starstream.ReplayCost r.protocol.registry p s stream := by
  intro r
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  intro typed p
  exact Starstream.replay_cost _ p s stream (Pieces.V2.Linked.Verifier.limited r.protocol typed s)

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.replay_cost
