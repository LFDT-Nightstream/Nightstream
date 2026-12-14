import W24CreateTypes
import ProtogaLattice.Implementation.Compression.Piecewise.CarryInner

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open Exec.IVC.PieceWire (Claim Header Start)
open Exec.Memory (fieldModulus)

/-- The ledger resolves the create, programs and starts before reading the submitted proof.
The two headers are in coordinator, UTXO order. -/
structure Ledger where
  tx : Create
  contract : Fin 32 → UInt8
  headers : Fin 2 → Header fieldModulus
  methods : List Method
  start : Fin 3 → Start Root fieldModulus

abbrev Inputs := Fin 3 → Root

structure Submission where
  claims : Fin 3 → Claim fieldModulus
  joint : ByteArray

def endpoints (ledger : Ledger) (packet : Submission) : Endpoints where
  initial i := (ledger.start i).initial
  final i := (packet.claims i).finalState

end ProtogaLattice.Akita.Fresh24.Transaction.Wire
