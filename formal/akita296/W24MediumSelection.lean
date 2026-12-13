import W24CreateVerifier
import W24MediumEnvelope
import W24MediumEntry
import W24MediumInputs

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open Factored.Small.Ideal

variable (l : Ledger) (raw : ByteArray)

def select : Option (Raw.Packet (Entry l)) := do
  let p ← decode l raw
  if h : Valid l p.claims then
    let inputs ← proofInputs p.joint
    return ⟨⟨p.claims, p.midpoints, inputs, h⟩, p.joint⟩
  else none

theorem select_iff (x : Raw.Packet (Entry l)) :
    select l raw = some x ↔
      Parsed l raw ⟨⟨x.entry.claims, x.bytes⟩, x.entry.midpoints⟩ ∧
      proofInputs x.bytes = some x.entry.inputs := by
  rw [← decode_iff]
  unfold select
  constructor
  · simp only [Option.bind_eq_bind, Option.bind_eq_some_iff]
    rintro ⟨p, decoded, selected⟩
    split at selected
    · simp only [Option.bind_eq_some_iff, pure, Option.some.injEq] at selected
      obtain ⟨inputs, found, rfl⟩ := selected
      exact ⟨decoded, found⟩
    · contradiction
  · rintro ⟨decoded, found⟩
    rw [decoded]
    dsimp only [Option.bind_eq_bind, Option.bind_some]
    rw [dite_eq_left x.entry.valid, found]
    rfl

def checked : Option (Raw.Packet (Entry l)) :=
  (select l raw).filter fun x => check l.tx (endpoints l ⟨x.entry.claims, x.bytes⟩)

theorem checked_iff (x : Raw.Packet (Entry l)) :
    checked l raw = some x ↔
      Parsed l raw ⟨⟨x.entry.claims, x.bytes⟩, x.entry.midpoints⟩ ∧
      proofInputs x.bytes = some x.entry.inputs ∧
      check l.tx (endpoints l ⟨x.entry.claims, x.bytes⟩) = true := by
  rw [checked, Option.filter_eq_some_iff, select_iff, and_assoc]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.select_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.checked_iff
