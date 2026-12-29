import ProtogaLattice.Proofs.Compression.Opening.Stream
import tests.Meta.AxiomAudit

/-!
# The byte format of an opening proof: a toy stream and the axiom audit

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 2.

A stream of one field element, one nonce of at most two bytes and one payload of at most three
bytes. Its format bound is `8 + 2 + 7`, and a value reaches it.
-/

namespace ProtogaLattice.Tests.TwoSlotROpeningStream

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.Lane.OpeningStream

def toy : List Slot :=
  [.fields 1, .nonce 2 16384 (by decide) (by decide) (by decide), .bounded 3 (by decide)]

theorem toy_bound : maxBytes toy = 17 := rfl

theorem toy_split : fixedBytes toy = 12 ∧ payloadCap toy = 3 ∧ nonceCap toy = 2 :=
  ⟨rfl, rfl, rfl⟩

def full : Values toy :=
  (fun _ => ⟨7, by decide⟩, ⟨16383, by decide⟩, ⟨[1, 2, 3], by decide⟩, ())

theorem full_bytes : (stream toy).encode full =
    [7, 0, 0, 0, 0, 0, 0, 0, 255, 127, 3, 0, 0, 0, 1, 2, 3] := by decide

theorem full_reaches_bound : ((stream toy).encode full).length = maxBytes toy := by
  rw [full_bytes]; rfl

theorem full_read : (stream toy).exact [7, 0, 0, 0, 0, 0, 0, 0, 255, 127, 3, 0, 0, 0, 1, 2, 3] =
    some full := (stream_exact toy _ full).mpr full_bytes.symm

theorem long_nonce_refused :
    (stream toy).exact [7, 0, 0, 0, 0, 0, 0, 0, 255, 128, 0, 3, 0, 0, 0, 1, 2, 3] = none := by
  decide

end ProtogaLattice.Tests.TwoSlotROpeningStream

#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStream.readBytes_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStream.readBounded_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStream.readNonce_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStream.length_leb_le
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStream.Slot.length_le
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStream.encode_injective
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStream.stream_exact
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStream.stream_length_le
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStream.maxBytes_split
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStream.fixedBytes_le_length
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningStream.toy_bound
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningStream.toy_split
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningStream.full_bytes
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningStream.full_reaches_bound
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningStream.full_read
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningStream.long_nonce_refused
