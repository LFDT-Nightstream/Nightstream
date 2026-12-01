import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Facts

/-! The equalities between the data of two wire messages of a row of `key30.aks` that the readings
of the replay of their bytes need (Akita revision `d50f700`; ePrint 2026/1983, revision of
2026-11-23, Section 5.4 and Figure 4, steps 3 and 5; `RootLinked` of `Extract/BatchLevel.lean`).

The code reads each datum once, from the wire message of its stage (`datum30`). The links of
`Key30.Tower.accepts` (`offLinks`) do not tie the opening payloads of the claims of the root and of
level 1: the code reads them at the stages 0 and 86, the model reads the claims at the fold
stages 1 and 87.

- `Sent30 wires`: the opening payload of the claim of the root of the wire message 1 is the one of
  the wire message 0, and the opening payload of the claim of level 1 of the wire message 87 is
  the one of the wire message 86. `sent30_of_data`: wire messages with one data have it. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

variable {E : Type} [CommRing E] [Algebra Zq E] {r : Key30.Row}

/-- The equalities between the data of two wire messages that the readings of the replay of their
bytes need and that the links of `Key30.Tower.accepts` do not give: the opening payloads of the
claims of the root (wire messages 0 and 1) and of level 1 (wire messages 86 and 87). -/
structure Sent30 (wires : ℕ → Key30.Wire r E) : Prop where
  root : (wires 1).data.claim.openPayload = (wires 0).data.claim.openPayload
  level₁ : (wires 87).data.claim₁.openPayload = (wires 86).data.claim₁.openPayload

/-- Wire messages with one data have `Sent30`. -/
theorem sent30_of_data {wires : ℕ → Key30.Wire r E} {note : Key30.Note r E}
    (same : ∀ k, (wires k).data = note) : Sent30 wires :=
  ⟨by rw [same, same], by rw [same, same]⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
