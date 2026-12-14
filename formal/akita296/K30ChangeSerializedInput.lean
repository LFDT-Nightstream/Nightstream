import K30ChangeLive
import K30ChangeReadLayout
import K30ChangePrefixRaw

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live.Serialized

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument
open NightstreamFPrime.Spec.Compression.Akita
open Wire
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes

section

structure Submission where
  evidence : Evidence
  proof : ByteArray

structure Parsed where
  last : Lane.Change.Ends
  x : Raw
  opening : Opening.Written

private def tag (g : Lane.Change.Layout) := (g.slots, g.aux, g.rom)

private theorem tag_injective : Function.Injective tag := by
  rintro ⟨a,b,c⟩ ⟨x,y,z⟩ h
  simpa only [tag, Prod.mk.injEq, Lane.Change.Layout.mk.injEq] using h

private def pinned (b : Setup) (c : Fin 4) :=
  tag (if c = 3 then b.interleavingLayout else b.wasmLayout)

def parse (b : Setup) (raw : Submission) : Option Parsed := do
  let e := raw.evidence
  let (g, last) ← Register.read e.moduleBytes e.transactions e.layouts e.openings
  if (fun c => tag (g c)) = pinned b then
    let key ← CompressedTranscript.Key.read CompressedTranscript.key30Bytes
    let x ← parseRaw key raw.proof.data.toList
    let opening ← Opening.readOpening ⟨x.arg.opening.2.val.toArray⟩
    return ⟨last, x, opening⟩
  else none

theorem parsed {b : Setup} {raw : Submission} {p : Parsed} (ok : parse b raw = some p) :
    raw.evidence.Checked b p.last ∧ raw.proof.data.toList = p.x.bytes ∧
    Opening.readOpening ⟨p.x.arg.opening.2.val.toArray⟩ = some p.opening ∧
    ∃ key, CompressedTranscript.Key.read CompressedTranscript.key30Bytes = some key ∧
      parseRaw key raw.proof.data.toList = some p.x := by
  unfold parse at ok
  obtain ⟨⟨g,last⟩, read, next⟩ := Option.bind_eq_some_iff.mp ok
  dsimp only at next
  split at next
  · rename_i eq
    have layout : g = b.layouts := by
      funext c
      exact tag_injective (congrFun eq c)
    obtain ⟨key, pin, step⟩ := Option.bind_eq_some_iff.mp next
    obtain ⟨x, found, tail⟩ := Option.bind_eq_some_iff.mp step
    obtain ⟨opening, decoded, result⟩ := Option.bind_eq_some_iff.mp tail
    cases result
    subst g
    exact ⟨read, rawCanonical found, decoded, key, pin, found⟩
  · cases next

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.parsed
