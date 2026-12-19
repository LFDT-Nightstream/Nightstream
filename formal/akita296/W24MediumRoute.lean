import W24MediumRegistration
import W24MediumSelection
import W24CreateEvents

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 320000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open Factored.Small.Ideal
open Short (DigestValue)
open Pieces.V2.Linked.Verifier (Experiment Result Oracle ReadsBytes)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

variable {l : Ledger} (r : Registration l) (raw : ByteArray)

def verify : Experiment (Entry l) (Option (Result r.protocol)) :=
  match checked l raw with
  | none => .done none
  | some packet => Pieces.V2.Linked.Verifier.verify r.protocol packet

def packet : Raw.Packet (Entry l) :=
  (checked l raw).getD ⟨r.ready.fallback, ByteArray.empty⟩

theorem verify_packet : Pieces.V2.Linked.Verifier.verify r.protocol (packet r raw) = verify r raw := by
  unfold packet verify
  cases checked l raw with
  | none => exact empty_rejected r.protocol _
  | some => rfl

def Forgery (fs : Oracle (Entry l)) (hash : ByteArray → DigestValue) : Prop :=
  ∃ x : Raw.Packet (Entry l),
    let p : Submission := ⟨x.entry.claims, x.bytes⟩
    Parsed l raw ⟨p, x.entry.midpoints⟩ ∧ proofInputs p.joint = some x.entry.inputs ∧
      check l.tx (endpoints l p) = true ∧ ReadsBytes r.protocol x fs hash ∧
      ¬ ExecutesCreate l.tx (endpoints l p) (LinkedRuns (r.statement x.entry))

theorem packet_iff (fs : Oracle (Entry l)) (hash : ByteArray → DigestValue) :
    ReadsBytes r.protocol (packet r raw) fs hash ∧
      Transaction.Linked.Wrong (fun _ => l.tx) r.protocol (packet r raw).entry ↔ Forgery r raw fs hash := by
  have accepted (x : Raw.Packet (Entry l)) (hx : checked l raw = some x) : packet r raw = x := by
    rw [packet, hx]
    rfl
  constructor
  · rintro ⟨ok, _, wrong⟩
    cases hx : checked l raw with
    | none =>
      have noPacket : packet r raw = ⟨r.ready.fallback, ByteArray.empty⟩ := by
        rw [packet, hx]
        rfl
      rw [noPacket] at ok
      obtain ⟨body, h, _⟩ := ok
      have bad : Pieces.V2.Linked.compact (r.protocol.registry r.ready.fallback) ByteArray.empty =
          none := rfl
      cases bad.symm.trans h
    | some x =>
      obtain ⟨env, inputs, pass⟩ := (checked_iff l raw x).mp hx
      rw [accepted x hx] at ok wrong
      refine ⟨x, env, inputs, pass, ok, ?_⟩
      rw [r.endpoints_eq]
      exact wrong
  · rintro ⟨x, env, inputs, pass, ok, wrong⟩
    rw [accepted x ((checked_iff l raw x).mpr ⟨env, inputs, pass⟩)]
    rw [r.endpoints_eq] at pass wrong
    exact ⟨ok, pass, wrong⟩

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.verify_packet
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.packet_iff
