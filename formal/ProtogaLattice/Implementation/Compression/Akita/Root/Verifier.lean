import ProtogaLattice.Implementation.Compression.Akita.Transcript.CommitmentDigest
import ProtogaLattice.Spec.Compression.Akita.Openings.OpeningStatement
import ProtogaLattice.Proofs.Compression.Akita.Root.Payload
import ProtogaLattice.Implementation.Compression.Files.VerifiedFile

/-!
# Kind-15 verification through the first Akita proof message

Akita d50f700 `fold/root.rs::verify_root` binds the public groups and reads the shared
opening payload before evaluation batching. The remaining verifier receives the session,
the registered setup, the parsed groups and payload, and the exact unconsumed bytes.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRootVerifier

open CompressedArgument CompressedTranscript CompressedVerifiedFile CompressedProfile AkitaOpeningStatement

structure Root where
  profiles : Profile × Profile
  statement : Statement profiles.1 profiles.2
  payload : AkitaRootPayload.Payload
  tail : Bytes

/-- Bytes absorbed after the instance descriptor and before the root batching nonce.
At d50f700 the transcript site records are diagnostic. Each of these groups is word-aligned. -/
def Root.absorbed (r : Root) : Bytes :=
  let groups := List.ofFn r.statement.requests
  groups.flatMap (fun g => AkitaCommitmentDigest.digest g.commitment) ++
    groups.flatMap (fun g => g.point.flatMap element.encode) ++
    groups.flatMap (fun g => element.encode g.value) ++ coefficients.encode r.payload

def read (row : ℕ × ℕ) (requests : Fin 3 → OpeningRequest) (proof : Bytes) : Option Root := do
  let profiles ← catalog.lookup row
  let st ← readStatement profiles.1 profiles.2 requests
  let (payload,tail) ← AkitaRootPayload.read proof
  return ⟨profiles,st,payload,tail⟩

theorem read_iff (row : ℕ × ℕ) (requests : Fin 3 → OpeningRequest) (proof : Bytes) (r : Root) :
    read row requests proof = some r ↔
    catalog.lookup row = some r.profiles ∧ requests = r.statement.requests ∧
      proof = coefficients.encode r.payload ++ r.tail := by
  constructor
  · intro ok
    obtain ⟨p,hp,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨s,hs,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨a,t⟩,ha,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    exact ⟨hp,(readStatement_iff ..).mp hs,(AkitaRootPayload.read_iff ..).mp ha⟩
  · rintro ⟨hp,hs,ha⟩
    simp only [read,hp,Option.bind_some,Option.bind_eq_bind,
      (readStatement_iff ..).mpr hs,(AkitaRootPayload.read_iff ..).mpr ha,Option.pure_def]

abbrev RemainingVerifier := Key → (ℕ × ℕ) → Bytes → Root → Bool

def verify (remaining : RemainingVerifier) : VerifyOpening := fun key row session requests proof =>
  (requests 0).commitment == key.commitment.2.val &&
    (read row requests proof).any (remaining key row session)

theorem verify_iff (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (requests : Fin 3 → OpeningRequest) (proof : Bytes) :
    verify remaining key row session requests proof = true ↔
      (requests 0).commitment = key.commitment.2.val ∧ ∃ r : Root,
      catalog.lookup row = some r.profiles ∧ requests = r.statement.requests ∧
      proof = coefficients.encode r.payload ++ r.tail ∧ remaining key row session r = true := by
  simp only [verify,Bool.and_eq_true,beq_iff_eq]
  constructor
  · rintro ⟨keyOk,passes⟩
    cases ok : read row requests proof with
    | none => simp [ok] at passes
    | some r =>
      obtain ⟨hp,hs,ha⟩ := (read_iff ..).mp ok
      exact ⟨keyOk,r,hp,hs,ha,by simpa [ok] using passes⟩
  · rintro ⟨keyOk,r,hp,hs,ha,passes⟩
    exact ⟨keyOk,by simpa [(read_iff ..).mpr ⟨hp,hs,ha⟩] using passes⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRootVerifier
