import W24CreateRoute
import W24CreateSession

set_option autoImplicit false
set_option maxRecDepth 4096
set_option synthInstance.maxSize 512
set_option maxHeartbeats 350000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

structure Opening (l : Ledger) where
  packet : Raw.Packet (Entry l)
  body : Body packet.bytes

def readOpening (l : Ledger) (raw : ByteArray) : Option (Opening l) :=
  (checked l raw).bind fun x =>
    (Factored.decode .compact x.bytes (fun _ => 4) (fun _ => 7)).map fun a => ⟨x, a⟩

def Opening.replay {l : Ledger} (o : Opening l) (schedule : Schedule) : Outcome :=
  verifyProof (publicInput schedule o.packet.entry o.body) o.body.akita.payload

def openingVerdict (schedule : Schedule) (l : Ledger) (raw : ByteArray) : Option Outcome :=
  (readOpening l raw).map fun o => o.replay schedule

variable {l : Ledger} (r : Registration l) (raw : ByteArray)

private theorem decoded_iff (o : Opening l) :
    readOpening l raw = some o ↔ checked l raw = some o.packet ∧
      Factored.decode .compact o.packet.bytes (fun _ => 4) (fun _ => 7) = some o.body := by
  simp only [readOpening, Option.bind_eq_some_iff, Option.map_eq_some_iff]
  constructor
  · rintro ⟨x, ok, a, parsed, rfl⟩
    exact ⟨ok, parsed⟩
  · rintro ⟨ok, parsed⟩
    exact ⟨_, ok, _, parsed, rfl⟩

theorem readOpening_iff (o : Opening l) :
    readOpening l raw = some o ↔ checked l raw = some o.packet ∧
      Factored.Small.compact (r.statement o.packet.entry) o.packet.bytes = some o.body := by
  rw [decoded_iff]
  apply and_congr_right
  intro ok
  refine Iff.trans ?_ (Factored.Small.compact_iff (r.statement o.packet.entry) (a := o.body)).symm
  refine ⟨fun parsed => ⟨parsed, ?_⟩, And.left⟩
  have inputs := ((checked_iff l raw o.packet).mp ok).2.1
  unfold proofInputs at inputs
  rw [parsed, Option.map_some] at inputs
  exact (Option.some.inj inputs).symm

noncomputable section

def Opening.typed (o : Opening l) (r : Registration l) : Raw.Input (bindSession r).protocol :=
  replayInput r o.packet.entry o.body

def Opening.challenges (o : Opening l) : DirectBytes.Draws :=
  (transcript (runWords l o.packet.entry) o.body).1

theorem Opening.replay_eq (o : Opening l) (y : W24Link.Coupling.Y) :
    o.replay r.schedule =
      verifyProof { (o.typed r).publicFor o.challenges y with
        sponge := Duplex.empty, digest := Keccak.sha3_256 } (o.typed r).proof := by
  unfold Opening.replay
  rw [public_eq r o.packet.entry o.body y]
  rfl

theorem openingVerdict_iff (y : W24Link.Coupling.Y) :
    openingVerdict r.schedule l raw = some (.verdict .accept) ↔
      ∃ o : Opening l, checked l raw = some o.packet ∧
        Factored.Small.compact (r.statement o.packet.entry) o.packet.bytes = some o.body ∧
        verifyProof { (o.typed r).publicFor o.challenges y with
          sponge := Duplex.empty, digest := Keccak.sha3_256 } (o.typed r).proof = .verdict .accept := by
  rw [openingVerdict, Option.map_eq_some_iff]
  apply exists_congr
  intro o
  rw [readOpening_iff r, Opening.replay_eq r o y, and_assoc]

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.readOpening_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.openingVerdict_iff
