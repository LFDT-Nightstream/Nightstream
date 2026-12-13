import W24MediumReplay
import W24CreateNativeChecks

set_option autoImplicit false
set_option maxRecDepth 4096
set_option synthInstance.maxSize 512
set_option maxHeartbeats 550000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

variable {l : Ledger} (r : Registration l) (raw : ByteArray)

def Accepts : Prop :=
  ∃ o : Opening l, readOpening l raw = some o ∧
    o.body.Checked (r.statement o.packet.entry) o.challenges ∧
    o.replay r.schedule = .verdict .accept

theorem accepts_iff (y : W24Link.Coupling.Y) :
    Accepts r raw ↔ ∃ o : Opening l,
      Parsed l raw ⟨⟨o.packet.entry.claims, o.packet.bytes⟩, o.packet.entry.midpoints⟩ ∧
      proofInputs o.packet.bytes = some o.packet.entry.inputs ∧
      check l.tx (endpoints l ⟨o.packet.entry.claims, o.packet.bytes⟩) = true ∧
      Pieces.V2.Linked.compact (r.statement o.packet.entry) o.packet.bytes = some o.body ∧
      o.body.Checked (r.statement o.packet.entry) o.challenges ∧
      verifyProof { ((o.typed r).job o.challenges).publicFor Keccak.sha3_256 y with
        sponge := Duplex.empty } ((o.typed r).job o.challenges).proof = .verdict .accept := by
  apply exists_congr
  intro o
  rw [readOpening_iff r, checked_iff, Opening.replay_eq r o y, and_assoc, and_assoc, and_assoc]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.accepts_iff
