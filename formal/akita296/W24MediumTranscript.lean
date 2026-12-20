import W24CreateTranscript
import W24LinkedBytes

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open Exec.Memory (F)
open Pieces.V2.Linked (Argument Draws roundCounts)

theorem tagWords_eq {witness : ByteArray} (h : DirectBytes.CanonicalW witness) :
    Wire.Native.tagWords 5 roundCounts witness =
      [5, 471, 2, 24, 23, 9, 21, 9, 10, 10, 10, 10, 10] := by
  rw [Wire.Native.tagWords, h.1]
  decide +kernel

/-- Replay `compress/transcript.rs::fresh_only` on the five registered Medium runs,
returning verifier draws and the four words following the Akita session prefix. -/
def transcript {raw : ByteArray} (runs : Fin 5 → List F)
    (a : Argument raw (fun _ => 4)) : Draws × (Fin 4 → F) :=
  Wire.Native.replayCreate roundCounts Draws.mk runs a.witness.payload a.fresh a.named a.main a.value

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.tagWords_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.transcript

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native
