import W24CreateRegistry
import W24CreateSelection

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 320000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open Factored.Small.Ideal
open Short (Experiment Result Oracle ReadsBytes DigestValue)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

def checked (l : Ledger) (raw : ByteArray) : Option (Raw.Packet (Entry l)) :=
  (select l raw).filter fun x => check l.tx (endpoints l ⟨x.entry.claims, x.bytes⟩)

theorem checked_iff (l : Ledger) (raw : ByteArray) (x : Raw.Packet (Entry l)) :
    checked l raw = some x ↔
      Parsed l raw ⟨x.entry.claims, x.bytes⟩ ∧
      proofInputs x.bytes = some x.entry.inputs ∧
      check l.tx (endpoints l ⟨x.entry.claims, x.bytes⟩) = true := by
  rw [checked, Option.filter_eq_some_iff, select_iff, and_assoc]

noncomputable section

variable {l : Ledger} (r : Registration l) (raw : ByteArray)

def verify : Experiment (Entry l) (Option (Result r.protocol)) :=
  match checked l raw with
  | none => .done none
  | some packet => Short.verify r.protocol packet

def packet : Raw.Packet (Entry l) :=
  (checked l raw).getD ⟨r.ready.fallback, ByteArray.empty⟩

theorem empty_rejected (e : Entry l) :
    Short.verify r.protocol ⟨e, ByteArray.empty⟩ = .done none := by
  have bad : Factored.Small.compact (r.protocol.registry e) ByteArray.empty = none := rfl
  unfold Short.verify Short.parse
  rw [bad]
  rfl

theorem verify_packet : Short.verify r.protocol (packet r raw) = verify r raw := by
  unfold packet verify
  cases checked l raw with
  | none => exact empty_rejected r _
  | some => rfl

def Forgery (fs : Oracle (Entry l)) (hash : ByteArray → DigestValue) : Prop :=
  ∃ x : Raw.Packet (Entry l),
    let p : Submission := ⟨x.entry.claims, x.bytes⟩
    Parsed l raw p ∧ proofInputs p.joint = some x.entry.inputs ∧
      check l.tx (endpoints l p) = true ∧ ReadsBytes r.protocol x fs hash ∧
      ¬ ExecutesCreate l.tx (endpoints l p) (SmallRuns (r.statement x.entry).registered)

theorem packet_iff (fs : Oracle (Entry l)) (hash : ByteArray → DigestValue) :
    ReadsBytes r.protocol (packet r raw) fs hash ∧
      Small.Wrong (fun _ => l.tx) r.protocol (packet r raw).entry ↔ Forgery r raw fs hash := by
  have accepted (x : Raw.Packet (Entry l)) (hx : checked l raw = some x) : packet r raw = x := by
    rw [packet, hx]
    rfl
  constructor
  · rintro ⟨ok, _, wrong⟩
    cases hx : checked l raw with
    | none =>
      rw [← Short.verify_byte_iff, verify_packet] at ok
      unfold verify at ok
      rw [hx] at ok
      obtain ⟨_, h, _⟩ := ok
      cases h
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
end ProtogaLattice.Akita.Fresh24.Transaction.Wire

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.checked_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.empty_rejected
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.verify_packet
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.packet_iff
