import W24LinkedBytes
import W24CreatePrefix

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 340000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open Pieces.V2.Linked (roundCounts)

abbrev Body (raw : ByteArray) := Pieces.V2.Linked.Argument raw (fun _ => 4)

variable {raw other : ByteArray} (a : Body raw) (b : Body other)

theorem prefix_fields (same : a.beforeOpening = b.beforeOpening) :
    a.fresh = b.fresh ∧ a.named = b.named ∧ a.witness.payload = b.witness.payload ∧
      a.main = b.main ∧ a.value = b.value := by
  unfold Pieces.V2.Linked.Argument.beforeOpening at same
  exact Wire.Native.transcript_fields (counts := roundCounts)
    (a.canonical.1.trans b.canonical.1.symm) same

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.prefix_fields
