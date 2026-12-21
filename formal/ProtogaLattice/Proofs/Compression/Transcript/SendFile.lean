import ProtogaLattice.Proofs.Compression.Transcript.Substitution
import ProtogaLattice.Implementation.Compression.Files.VerifiedFile

/-! # Encoding the registered kind-15 file and recovering the generated draws -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover

open CompressedArgument CompressedVerifiedFile
attribute [local irreducible] Duplex.hash Duplex.init tag run operations runFrom Prover.transcript Prover.draws

variable {k s m l : ℕ} {steps : Fin k → ℕ}
  (p : Prover k (claimCount steps) s m l)
  (b : Blobs (fun _ => true)) (hm : m < Params.v1Modulus) (hl : l < Params.v1Modulus)
  (key : Key) (row : ℕ × ℕ)

private theorem replay_of_read (runs : Fin k → List Word) (a : Argument steps (fun _ => true))
    (d : Draws k (claimCount steps) (tableSpan (List.ofFn steps)) a.rounds.1.val a.keyRounds.1.val)
    (pick : CompressedSchedule.pick (List.ofFn steps) = some row)
    (main : a.rounds.1.val = row.1) (width : a.keyRounds.1.val = 25)
    (profiles : CompressedProfile.check row a = true)
    (readBack : readDraws k (claimCount steps) (tableSpan (List.ofFn steps))
      a.rounds.1.val a.keyRounds.1.val (run (counts steps (tableSpan (List.ofFn steps)) a.rounds.1.val)
        (operations key.bytes runs (tableSpan (List.ofFn steps)) a)) = some d) :
    replay key runs row a = some d := by
  have h : (a.rounds.1.val == row.1 && a.keyRounds.1.val == 25 && CompressedProfile.check row a) = true := by
    simp only [main,width,profiles,beq_self_eq_true,Bool.and_self]
  simp only [replay,pick,beq_self_eq_true,h,guard,ite_true,Option.bind_some,pure,Bind.bind]
  rw [← main,readBack]

private theorem atSpan_same {u v j : ℕ} (d : Draws k j s u v) : atSpan d rfl = d := by
  cases d
  rfl

theorem replay_send (runs : Fin k → List Word)
    (span : s = tableSpan (List.ofFn steps))
    (pick : CompressedSchedule.pick (List.ofFn steps) = some row)
    (main : m = row.1) (width : l = 25)
    (profiles : CompressedProfile.check row (p.send b hm hl key.bytes runs) = true) :
    replay key runs row (p.send b hm hl key.bytes runs) =
      some (atSpan (p.transcript b hm hl key.bytes runs) span.symm) := by
  subst s
  rw [atSpan_same]
  exact replay_of_read key row runs (p.send b hm hl key.bytes runs) (p.transcript b hm hl key.bytes runs)
    pick main width profiles (p.recover b hm hl key.bytes runs)

variable (st : Fin k → CompressedPrefix.Statement) (parts : Fin k → CompressedPrefix.Part)
  (pp : Fin k → CompressedPrefix.State)

def words := fun i => CompressedTranscriptStatement.registeredParts (pp i) (st i) (parts i)

local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)
variable (q : Prover k (claimCount (CompressedPrefix.Statement.steps ∘ st)) s m l)
  (span : s = tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))

def file : File st :=
  ⟨parts, q.send b hm hl key.bytes (words st parts pp), row,
   atSpan (q.transcript b hm hl key.bytes (words st parts pp)) span.symm⟩

def encode : Bytes :=
  CompressedPrefix.header ++ CompressedPrefix.bytes k ns parts ++
    (argumentCodec ns (fun _ => true)).encode (q.send b hm hl key.bytes (words st parts pp))

theorem encode_eq (r : q.Change) :
    encode b hm hl key st parts pp (q.replace r) = encode b hm hl key st parts pp q := by
  rw [encode,send_eq]
  rfl

theorem read_encode
    (legal : ∀ i, 0 < (st i).steps ∧ (st i).steps ≤ 64 ∧
      ((st i).steps = 1 → (parts i).running = laneInitAcc))
    (pick : CompressedSchedule.pick (List.ofFn ns) = some row)
    (main : m = row.1) (width : l = 25)
    (profiles : CompressedProfile.check row (q.send b hm hl key.bytes (words st parts pp)) = true) :
    read st key pp (encode b hm hl key st parts pp q) =
      some (file b hm hl key row st parts pp q span) := by
  let a := q.send b hm hl key.bytes (words st parts pp)
  have parsed := CompressedPrefix.read_encoded ns parts
    ((argumentCodec ns (fun _ => true)).encode a) legal
  have exactBytes := (canonical ns (fun _ => true) _ a).mpr rfl
  have play := q.replay_send b hm hl key row (words st parts pp) span pick main width profiles
  rw [CompressedVerifiedFile.read,encode]
  unfold a at parsed exactBytes
  rw [parsed]
  simp only [Option.bind_eq_bind,Option.bind_some,exactBytes,pick]
  erw [play]
  rfl

end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover
