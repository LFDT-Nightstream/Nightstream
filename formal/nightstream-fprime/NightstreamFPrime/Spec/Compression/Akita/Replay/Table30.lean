import NightstreamFPrime.Spec.Compression.Akita.Replay.OpTable
import NightstreamFPrime.Spec.Compression.Akita.Replay.Schedules

/-! The index of the operations of `layout30` for the two rows of `key30.aks` (Akita revision
`d50f700`; `Replay/OpTable.lean`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

/-- The index of the skeleton of `layout30` for the row `w26`. -/
def opTable26 : OpTable := OpTable.of (skeleton (layout30 Key30.w26 0 0))

/-- The index of the skeleton of `layout30` for the row `w27`. -/
def opTable27 : OpTable := OpTable.of (skeleton (layout30 Key30.w27 0 0))

theorem table30_w26 : OpTable.of (skeleton (layout30 Key30.w26 0 0)) = opTable26 := rfl

theorem table30_w27 : OpTable.of (skeleton (layout30 Key30.w27 0 0)) = opTable27 := rfl

end NightstreamFPrime.Spec.Compression.Akita.Replay
