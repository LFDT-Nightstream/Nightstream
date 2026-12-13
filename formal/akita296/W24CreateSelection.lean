import W24CreateEnvelope
import W24CreateEntry

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open Factored.Small.Ideal

variable (l : Ledger)

/-- The original joint bytes are retained for the Akita verifier. -/
def select (bs : ByteArray) : Option (Raw.Packet (Entry l)) := do
  let p ← decode l bs
  if h : claimsOK l p = true then
    let u ← proofInputs p.joint
    return ⟨⟨p.claims, u, (claimsOK_iff l p).mp h⟩, p.joint⟩
  else none

theorem select_iff (bs : ByteArray) (x : Raw.Packet (Entry l)) :
    select l bs = some x ↔
      Parsed l bs ⟨x.entry.claims, x.bytes⟩ ∧ proofInputs x.bytes = some x.entry.inputs := by
  rw [← decode_some_iff]
  rcases x with ⟨⟨c, u, v⟩, b⟩
  unfold select
  cases found : decode l bs with
  | none => simp
  | some p =>
    rcases p with ⟨claims, joint⟩
    dsimp only [Option.bind_eq_bind, Option.bind_some]
    split
    · cases inputs : proofInputs joint with
      | none =>
        simp only [Option.bind_none, reduceCtorEq, Option.some.injEq, Submission.mk.injEq,
          false_iff, not_and]
        rintro ⟨rfl, rfl⟩
        rw [inputs]
        simp
      | some a =>
        simp only [Option.bind_some, pure, Option.some.injEq, Raw.Packet.mk.injEq,
          Submission.mk.injEq]
        constructor
        · rintro ⟨⟨rfl, rfl⟩, rfl⟩
          exact ⟨⟨rfl, rfl⟩, inputs⟩
        · rintro ⟨⟨rfl, rfl⟩, same⟩
          exact ⟨Entry.eq rfl (Option.some.inj (inputs.symm.trans same)), rfl⟩
    · rename_i bad
      simp only [reduceCtorEq, Option.some.injEq, Submission.mk.injEq, false_iff, not_and]
      rintro ⟨rfl, rfl⟩
      exact (bad ((claimsOK_iff l _).mpr v)).elim

end ProtogaLattice.Akita.Fresh24.Transaction.Wire

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.decode_some_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.select_iff
