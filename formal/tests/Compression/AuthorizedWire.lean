import W22AuthorizedReplay
import W22CausalState
import W22PrefixLaw
import W22NativeReadsSlots
import W22NativeSetup
import tests.Meta.AxiomAudit

/-! # Registered W22 transaction, setup and challenge boundaries -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Tests.AuthorizedWire

open Akita Akita.Automatic Akita.Automatic.Authorized
open Akita.W22.Native
open Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita.Replay

#guard Transaction.fields.length == 244
#guard Packet.envelope.length == 374
#guard Packet.trailer.length == 17
#guard (Transaction.read []).isNone
#guard (Transaction.submitted (Transaction.encode [] ++ [0])).isNone
#guard (Transaction.submitted (Transaction.fields ++ [0x58, 0])).isNone
#guard (Transaction.submitted (Transaction.encode [1, 2, 3])) == some [1, 2, 3]
#guard (Transaction.read (Transaction.encode [1, 2, 3])).isNone
#guard (List.ofFn W22.Native.start) == [71, 123, 171, 237, 318, 412, 506]
#guard (List.ofFn W22.PrefixLaw.width).sum == 110
#guard (List.range 508).filter (fun i => (slotAt i).isSome) == List.range' 72 435

example (d : Authorized.Setup) (a : Seed) {raw : List UInt8} {b : Transaction.ReplayResult}
    (ok : Transaction.verify d a raw = some b) :
    raw = Transaction.encode b.source.packet.encode ∧
    b.key.bytes = CompressedTranscript.key30Bytes ∧
    b.source.file.main.1.val = 22 ∧
    verifyProof (b.source.publication b.trace b.draws) b.source.opening = .verdict .accept := by
  obtain ⟨found, _, checked⟩ := Transaction.verified d a ok
  obtain ⟨parsed, pinned, _, _⟩ := Transaction.ran d a found
  exact ⟨(Transaction.reads parsed).1, pinned, b.source.rounds, checked⟩

example {x y : W22.BodyCodec.Frame} (different : x.nonce ≠ y.nonce) :
    W22.BodyCodec.pack x ≠ W22.BodyCodec.pack y :=
  fun same => different (congrArg W22.BodyCodec.Frame.nonce (W22.BodyCodec.pack_injective same))

example {s : Supply} {pub : Public} (same : pub.setup = SetupRows.fromSupply s) :
    (Poly.get (foldSetup pub 3) 458751).toZq = s ⟨458751, by decide⟩ :=
  SetupRows.folds same 3 ⟨458751, by decide⟩ (by decide)

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Transaction.checkpoints
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.replace
#audit_axioms ProtogaLattice.Akita.W22.PrefixLaw.uniform

end ProtogaLattice.Tests.AuthorizedWire
