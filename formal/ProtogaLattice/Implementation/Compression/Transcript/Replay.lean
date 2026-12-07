import ProtogaLattice.Proofs.Compression.Transcript.Total
import ProtogaLattice.Proofs.Compression.Transcript.Statement
import ProtogaLattice.Implementation.Compression.Files.ScheduledFile

/-!
# Fixed Poseidon2 replay of the kind-15 verifier

`compress/key.rs::VerificationKey::to_bytes` and `compress/verifier.rs::draws`.
The caller registers the two pinned key parts. The first part is the key commitment
in the joint opening, and both parts enter the transcript.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript

open Circuit CompressedArgument Compression.Verifier

structure Key where
  commitment : Blob
  setupPrefixes : Blob

def Key.header : Bytes := "PGL-COMPRESS-VK1".toUTF8.data.toList ++ wordBytes 8 (2^19)

def Key.bytes (key : Key) : Bytes := Key.header ++ (blob.pair blob).encode (key.commitment,key.setupPrefixes)

def Key.read (bs : Bytes) : Option Key :=
  if bs.take Key.header.length = Key.header then
    ((blob.pair blob).exact (bs.drop Key.header.length)).map (fun p => ⟨p.1,p.2⟩)
  else none

theorem Key.read_iff (bs : Bytes) (key : Key) : Key.read bs = some key ↔ bs = key.bytes := by
  constructor
  · intro h
    unfold Key.read at h
    split at h
    · rename_i prefixEq
      obtain ⟨⟨cm,suffix⟩,payload,rfl⟩ := Option.map_eq_some_iff.mp h
      rw [← List.take_append_drop Key.header.length bs, prefixEq, ((blob.pair blob).exact_iff ..).mp payload]
      rfl
    · contradiction
  · rintro rfl
    rcases key with ⟨cm,suffix⟩
    simp only [Key.read,Key.bytes,List.take_left,ite_true,List.drop_left,((blob.pair blob).exact_iff ..).mpr rfl,Option.map_some]

def tableSpan (steps : List ℕ) : ℕ := Nat.clog 2 ((CompressedSchedule.longRuns steps).length * 2^25)

variable {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}

/-- The caller-selected row sets the main round count in the tag. Replay rejects a mismatched row,
round count or commitment profile. -/
def replay (key : Key) (runWords : Fin k → List Word) (row : ℕ × ℕ) (a : Argument steps valid) :
    Option (Draws k (claimCount steps) (tableSpan (List.ofFn steps)) a.rounds.1.val a.keyRounds.1.val) := do
  guard (CompressedSchedule.pick (List.ofFn steps) == some row)
  guard (a.rounds.1.val == row.1 && a.keyRounds.1.val == 25 && CompressedProfile.check row a)
  let span := tableSpan (List.ofFn steps)
  readDraws k (claimCount steps) span a.rounds.1.val a.keyRounds.1.val
    (run (counts steps span row.1) (operations key.bytes runWords span a))

theorem replay_available (key : Key) (runWords : Fin k → List Word) (row : ℕ × ℕ) (a : Argument steps valid)
    (selected : CompressedSchedule.pick (List.ofFn steps) = some row)
    (rounds : a.rounds.1.val = row.1 ∧ a.keyRounds.1.val = 25) (profiles : CompressedProfile.check row a = true) :
    (replay key runWords row a).isSome := by
  simpa only [replay,selected,beq_self_eq_true,rounds.1,rounds.2,profiles,Bool.and_self,guard,
    decide_true,ite_true,Option.bind_eq_bind,Option.bind_some, pure, Bind.bind] using
    readDraws_run key.bytes runWords (tableSpan (List.ofFn steps)) row.1 a

end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript
