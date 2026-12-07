import ProtogaLattice.Spec.Compression.Akita.StageOne.Protocol
import ProtogaLattice.Implementation.Compression.Akita.RingSwitch.Verifier

/-!
# Standard opening verifier through Stage 1

A continuation receives a checked range image and its replayed point together with
the public relation scalar used by the subsequent folding stages.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageOneVerifier

open CompressedArgument CompressedTranscript CompressedPrefix AkitaRootVerifier
open AkitaRootSponge AkitaFoldChallengeVerifier AkitaRingSwitchVerifier

abbrev RemainingVerifier := Key → (ℕ × ℕ) → Bytes → (r : Root) → Draw → Decoded r →
  AkitaSuccessor.Checkpoint → AkitaRingSwitch.Checkpoint → E → AkitaStageOne.Checkpoint → Bool

def check (remaining : RemainingVerifier) : AkitaRingSwitchVerifier.RemainingVerifier :=
  fun key row session r d c s t scalar => (AkitaStageOne.read row t).any fun stage =>
    remaining key row session r d c s t scalar stage

theorem check_iff (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (r : Root) (d : Draw) (c : Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (scalar : E) :
    check remaining key row session r d c s t scalar = true ↔ ∃ stage, AkitaStageOne.read row t = some stage ∧
      remaining key row session r d c s t scalar stage = true := by
  cases h : AkitaStageOne.read row t <;> simp [check,h]

def verify (remaining : RemainingVerifier) : CompressedVerifiedFile.VerifyOpening :=
  AkitaRingSwitchVerifier.verify (check remaining)

theorem accepted (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    verify remaining key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r)
        (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (stage : AkitaStageOne.Checkpoint),
        AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧
        AkitaSuccessor.read c = some s ∧ AkitaRingSwitch.read row s = some t ∧ AkitaStageOne.read row t = some stage ∧
        remaining key row session r d c s t (publicClaim r s t) stage = true := by
  rw [verify,AkitaRingSwitchVerifier.accepted]
  apply and_congr_right
  intro _
  constructor
  · rintro ⟨r,d,c,s,t,parsed,drawn,tail,dc,ds,dt,pass⟩
    obtain ⟨stage,st,ok⟩ := (check_iff ..).mp pass
    exact ⟨r,d,c,s,t,stage,parsed,drawn,tail,dc,ds,dt,st,ok⟩
  · rintro ⟨r,d,c,s,t,stage,parsed,drawn,tail,dc,ds,dt,st,ok⟩
    exact ⟨r,d,c,s,t,parsed,drawn,tail,dc,ds,dt,(check_iff ..).mpr ⟨stage,st,ok⟩⟩

theorem evaluations (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) (ok : verify remaining key row session req proof = true)
    (table : Fin 3 → ℕ → E)
    (extract : ∀ r d c s t stage, AkitaRootVerifier.read row req proof = some r →
      AkitaReplayedRoot.draw row session r = some d → decode r d = some c → AkitaSuccessor.read c = some s →
      AkitaRingSwitch.read row s = some t → AkitaStageOne.read row t = some stage →
      remaining key row session r d c s t (publicClaim r s t) stage = true →
      ∃ words, AkitaPackedOpening.Partials r words table ∧ AkitaPackedOpening.Equation r d.weights words ∧
        AkitaPackedOpening.Outside r d.weights table) :
    ∀ i, (req i).value = Compression.Lib.mle (req i).point (table i) := by
  apply AkitaRingSwitchVerifier.evaluations _ key row session req proof ok table
  intro r d c s t parsed drawn dc ds dt pass
  obtain ⟨stage,st,done⟩ := (check_iff ..).mp pass
  exact extract r d c s t stage parsed drawn dc ds dt st done

end ProtogaLattice.Exec.IVC.Lane.AkitaStageOneVerifier
