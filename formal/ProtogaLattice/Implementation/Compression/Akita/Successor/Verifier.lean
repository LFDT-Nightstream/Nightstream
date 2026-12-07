import ProtogaLattice.Spec.Compression.Akita.Successor.Relation

/-!
# Standard Akita verification through the first ring-switch challenge

`fold/relation_instance.rs::assemble_relation_instance` supplies the public terminal images
to the ring relation. After `receive_next_witness` and `ring_switch.rs::alpha`, the
continuation has the parsed opening requests and replayed root challenges, public relation RHS, successor image and alpha.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSuccessorVerifier

open CompressedArgument CompressedTranscript CompressedPrefix AkitaRootVerifier
open AkitaRootSponge AkitaFoldChallengeVerifier AkitaRelationImages

def publicRhs (r : Root) : List Field := (images r).rhs (zeroCount r.profiles.1 r.profiles.2)

abbrev RemainingVerifier := Key → (ℕ × ℕ) → Bytes → (r : Root) → Draw → Decoded r →
  AkitaSuccessor.Checkpoint → List Field → Bool

def check (remaining : RemainingVerifier) : AkitaFoldChallengeVerifier.RemainingVerifier :=
  fun key row session r d c => (AkitaSuccessor.read c).any (fun s => remaining key row session r d c s (publicRhs r))

theorem check_iff (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (r : Root) (d : Draw) (c : Decoded r) : check remaining key row session r d c = true ↔
      ∃ s, AkitaSuccessor.read c = some s ∧ remaining key row session r d c s (publicRhs r) = true := by
  cases h : AkitaSuccessor.read c <;> simp [check,h]

def verify (remaining : RemainingVerifier) : CompressedVerifiedFile.VerifyOpening :=
  AkitaRootVerifier.verify (AkitaReplayedRoot.checkDraw (AkitaFoldChallengeVerifier.check (check remaining)))

theorem accepted (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    verify remaining key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r) (s : AkitaSuccessor.Checkpoint),
        AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧
        AkitaSuccessor.read c = some s ∧ remaining key row session r d c s (publicRhs r) = true := by
  rw [verify,AkitaFoldChallengeVerifier.accepted]
  apply and_congr_right
  intro _
  constructor
  · rintro ⟨r,d,c,parsed,drawn,tail,dc,pass⟩
    obtain ⟨s,ds,ok⟩ := (check_iff ..).mp pass
    exact ⟨r,d,c,s,parsed,drawn,tail,dc,ds,ok⟩
  · rintro ⟨r,d,c,s,parsed,drawn,tail,dc,ds,ok⟩
    exact ⟨r,d,c,parsed,drawn,tail,dc,(check_iff ..).mpr ⟨s,ds,ok⟩⟩

theorem evaluations (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) (ok : verify remaining key row session req proof = true)
    (table : Fin 3 → ℕ → E)
    (extract : ∀ r d c s, AkitaRootVerifier.read row req proof = some r →
      AkitaReplayedRoot.draw row session r = some d → decode r d = some c → AkitaSuccessor.read c = some s →
      remaining key row session r d c s (publicRhs r) = true → ∃ words, AkitaPackedOpening.Partials r words table ∧
        AkitaPackedOpening.Equation r d.weights words ∧ AkitaPackedOpening.Outside r d.weights table) :
    ∀ i, (req i).value = Compression.Lib.mle (req i).point (table i) := by
  apply AkitaReplayedRoot.evaluations _ key row session req proof ok table
  intro r d parsed drawn pass
  obtain ⟨c,dc,pass⟩ := (AkitaFoldChallengeVerifier.check_iff ..).mp pass
  obtain ⟨s,ds,done⟩ := (check_iff ..).mp pass
  exact extract r d c s parsed drawn dc ds done

end ProtogaLattice.Exec.IVC.Lane.AkitaSuccessorVerifier
