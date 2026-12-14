import K30ChangeDeployment
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes
import ProtogaLattice.Implementation.Compression.Files.VerifiedFile

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 700000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open CompressedTranscript (key30Bytes)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey key30Bytes

abbrev Ends := Fin 4 → CompressedPrefix.State

def steps (_ : Fin 4) : ℕ := 3

def statements (ends : Ends) (c : Fin 4) : CompressedPrefix.Statement := ⟨3, 0, ends c⟩

abbrev File (ends : Ends) := CompressedVerifiedFile.File (statements ends)

abbrev Argument := CompressedArgument.Argument steps (fun _ => true)

def encode {ends : Ends} (f : File ends) : Bytes :=
  CompressedPrefix.header ++ CompressedPrefix.bytes 4 steps f.parts ++
    (argumentCodec steps (fun _ => true)).encode f.arg

def read (key : CompressedTranscript.Key) (pp ends : Ends) (bs : Bytes) : Option (File ends) :=
  if key.bytes = key30Bytes then CompressedVerifiedFile.read (statements ends) key pp bs else none

variable {key : CompressedTranscript.Key} {pp ends : Ends} {bs : Bytes} {f : File ends}

theorem pinned (ok : read key pp ends bs = some f) :
    key.bytes = key30Bytes ∧ CompressedVerifiedFile.read (statements ends) key pp bs = some f := by
  unfold read at ok
  split at ok
  · exact ⟨by assumption, ok⟩
  · contradiction

theorem selected (ends : Ends) :
    CompressedSchedule.pick (List.ofFn (CompressedPrefix.Statement.steps ∘ statements ends)) =
      some (29, 29) := by
  change CompressedSchedule.pick [3, 3, 3, 3] = some (29, 29)
  rfl

theorem canonical (ok : read key pp ends bs = some f) :
    bs = encode f ∧ f.row = (29, 29) ∧
    CompressedTranscript.replay key
      (fun c => CompressedTranscriptStatement.registeredParts (pp c) (statements ends c) (f.parts c))
      f.row f.arg = some f.draws := by
  obtain ⟨⟨parts, tail⟩, parsed, next⟩ := Option.bind_eq_some_iff.mp (pinned ok).2
  obtain ⟨arg, decoded, next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨row, picked, next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨draws, replayed, result⟩ := Option.bind_eq_some_iff.mp next
  cases result
  refine ⟨?_, Option.some.inj (picked.symm.trans (selected ends)), replayed⟩
  rw [(CompressedPrefix.parsed _ _ _ _ parsed).2, (CompressedArgument.canonical ..).mp decoded]
  rfl

theorem shape (ok : read key pp ends bs = some f) :
    f.arg.rounds.1.val = 29 ∧ f.arg.keyRounds.1.val = 25 ∧ CompressedProfile.check (29, 29) f.arg = true := by
  obtain ⟨_, row, replayed⟩ := canonical ok
  rw [row] at replayed
  have gate : (f.arg.rounds.1.val == 29 && f.arg.keyRounds.1.val == 25 &&
      CompressedProfile.check (29, 29) f.arg) = true := by
    by_contra wrong
    simp [CompressedTranscript.replay, guard, wrong] at replayed
  simpa only [Bool.and_eq_true, beq_iff_eq, and_assoc] using gate

noncomputable section

variable (d : Deployment)

def params : Ends := fun c => (d.lane c).ppElems

def native (key : CompressedTranscript.Key) (ends : Ends) (bs : Bytes) : Option (File ends) :=
  read key (params d) ends bs

variable {X : Type} (x : X)

def state (file : File ends) : PublicState d X where
  steps _ := 3
  output := x
  header c := Header.fields (file.runs (statements ends) d.room d.seed d.block d.spans c)

theorem names (file : File ends) :
    (state d x file).names = file.runs (statements ends) d.room d.seed d.block d.spans := rfl

theorem state_link (ok : read key pp ends bs = some f) (c : Fin 4) :
    ((state d x f).names c).stateLink := by
  rw [names]
  exact (CompressedVerifiedFile.read_pre (statements ends) d.room d.seed d.block d.spans
    key pp bs f (pinned ok).2 c).2.2.1

theorem registered_words (file : File ends) (c : Fin 4) :
    CompressedTranscriptStatement.registeredWords d.room d.seed d.block d.spans c
        ((state d x file).names c) =
      CompressedTranscriptStatement.registeredParts (params d c) (statements ends c) (file.parts c) :=
  CompressedTranscriptStatement.reconstructed d.room d.seed d.block d.spans c (statements ends c) (file.parts c)

end
end ProtogaLattice.Akita.K30.Change.Wire

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.pinned
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.selected
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.canonical
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.shape
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.names
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.state_link
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.registered_words
