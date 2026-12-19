import K30ChangeFile

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1



attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes

structure Raw where
  parts : Fin 4 → CompressedPrefix.Part
  arg : Argument
  witness : arg.rounds.1.val = 29
  keyCount : arg.keyRounds.1.val = 25
  profile : CompressedProfile.check (29,29) arg = true

def Raw.bytes (x : Raw) : Bytes :=
  CompressedPrefix.header ++ CompressedPrefix.bytes 4 steps x.parts ++
    (argumentCodec steps (fun _ => true)).encode x.arg

def parseRaw (key : CompressedTranscript.Key) (bs : Bytes) : Option Raw := do
  if key.bytes = CompressedTranscript.key30Bytes then
    let (parts, tail) ← CompressedPrefix.read steps bs
    let arg ← (argumentCodec steps (fun _ => true)).exact tail
    if h : arg.rounds.1.val = 29 ∧ arg.keyRounds.1.val = 25 ∧
        CompressedProfile.check (29,29) arg = true then
      some ⟨parts, arg, h.1, h.2.1, h.2.2⟩
    else none
  else none

variable {key : CompressedTranscript.Key} {bs : Bytes} {x : Raw} {ends pp : Ends} {f : File ends}

theorem rawParsed (ok : parseRaw key bs = some x) :
    key.bytes = CompressedTranscript.key30Bytes ∧
    ∃ tail, CompressedPrefix.read steps bs = some (x.parts, tail) ∧
      (argumentCodec steps (fun _ => true)).exact tail = some x.arg := by
  unfold parseRaw at ok
  split at ok
  · obtain ⟨⟨parts, tail⟩, parsed, next⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨arg, decoded, result⟩ := Option.bind_eq_some_iff.mp next
    split at result
    · cases result
      exact ⟨by assumption, tail, parsed, decoded⟩
    · contradiction
  · contradiction

theorem rawCanonical (ok : parseRaw key bs = some x) : bs = x.bytes := by
  obtain ⟨_, tail, parsed, decoded⟩ := rawParsed ok
  rw [(CompressedPrefix.parsed _ _ _ _ parsed).2, (CompressedArgument.canonical ..).mp decoded]
  rfl

theorem rawOfRead (ok : read key pp ends bs = some f) :
    ∃ x, parseRaw key bs = some x ∧ x.parts = f.parts ∧ x.arg = f.arg := by
  obtain ⟨pin, h⟩ := pinned ok
  have checks := shape ok
  obtain ⟨⟨parts, tail⟩, parsed, next⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨arg, decoded, next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨row, _, next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨ds, _, final⟩ := Option.bind_eq_some_iff.mp next
  cases final
  refine ⟨⟨parts, arg, checks.1, checks.2.1, checks.2.2⟩, ?_, rfl, rfl⟩
  unfold parseRaw
  rw [ite_eq_left pin]
  exact Option.bind_eq_some_iff.mpr ⟨(parts, tail), parsed,
    Option.bind_eq_some_iff.mpr ⟨arg, decoded, dite_eq_left checks⟩⟩

theorem readOfRaw (ok : parseRaw key bs = some x) (pp ends : Ends) :
    ∃ f, read key pp ends bs = some f ∧ f.parts = x.parts ∧ f.arg = x.arg := by
  obtain ⟨pin, tail, parsed, decoded⟩ := rawParsed ok
  let words := fun c => CompressedTranscriptStatement.registeredParts
    (pp c) (statements ends c) (x.parts c)
  have replay := CompressedTranscript.replay_available key words (29,29) x.arg (selected ends)
    ⟨x.witness, x.keyCount⟩ x.profile
  obtain ⟨draws, h⟩ := Option.isSome_iff_exists.mp replay
  refine ⟨⟨x.parts, x.arg, (29,29), draws⟩, ?_, rfl, rfl⟩
  unfold read
  rw [ite_eq_left pin]
  exact Option.bind_eq_some_iff.mpr ⟨(x.parts,tail), parsed,
    Option.bind_eq_some_iff.mpr ⟨x.arg, decoded, Option.bind_eq_some_iff.mpr
      ⟨(29,29), selected ends, Option.bind_eq_some_iff.mpr ⟨draws,h,rfl⟩⟩⟩⟩

end ProtogaLattice.Akita.K30.Change.Wire

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.rawParsed
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.rawCanonical
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.rawOfRead
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.readOfRaw
