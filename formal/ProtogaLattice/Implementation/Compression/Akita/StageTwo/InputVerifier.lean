import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Input
import ProtogaLattice.Implementation.Compression.Akita.StageOne.Verifier

/-!
# Standard verifier through the public Stage 2 input

The continuation receives both mixing challenges, the derived input claim,
its absorb state and the remaining cubic sumcheck proof.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoInputVerifier

open CompressedArgument CompressedTranscript AkitaRootVerifier
open AkitaRootSponge AkitaFoldChallengeVerifier AkitaRingSwitchVerifier

abbrev RemainingVerifier := Key → (ℕ × ℕ) → Bytes → (r : Root) → Draw → Decoded r →
  AkitaSuccessor.Checkpoint → AkitaRingSwitch.Checkpoint → E → AkitaStageOne.Checkpoint →
  AkitaStageTwoInput.Checkpoint → Bool

def check (remaining : RemainingVerifier) : AkitaStageOneVerifier.RemainingVerifier :=
  fun key row session r d c s t scalar stage => (AkitaStageTwoInput.read r d t scalar stage).any fun input =>
    remaining key row session r d c s t scalar stage input

theorem check_iff (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (r : Root) (d : Draw) (c : Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (scalar : E)
    (stage : AkitaStageOne.Checkpoint) : check remaining key row session r d c s t scalar stage = true ↔
      ∃ input, AkitaStageTwoInput.read r d t scalar stage = some input ∧ remaining key row session r d c s t scalar stage input = true := by
  cases h : AkitaStageTwoInput.read r d t scalar stage <;> simp [check,h]

def verify (remaining : RemainingVerifier) : CompressedVerifiedFile.VerifyOpening :=
  AkitaStageOneVerifier.verify (check remaining)

theorem accepted (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    verify remaining key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r)
        (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (stage : AkitaStageOne.Checkpoint)
        (input : AkitaStageTwoInput.Checkpoint),
        AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧
        AkitaSuccessor.read c = some s ∧ AkitaRingSwitch.read row s = some t ∧ AkitaStageOne.read row t = some stage ∧
        AkitaStageTwoInput.read r d t (publicClaim r s t) stage = some input ∧
        remaining key row session r d c s t (publicClaim r s t) stage input = true := by
  rw [verify,AkitaStageOneVerifier.accepted]
  apply and_congr_right
  intro _
  constructor
  · rintro ⟨r,d,c,s,t,stage,parsed,drawn,tail,dc,ds,dt,st,pass⟩
    obtain ⟨input,inp,ok⟩ := (check_iff ..).mp pass
    exact ⟨r,d,c,s,t,stage,input,parsed,drawn,tail,dc,ds,dt,st,inp,ok⟩
  · rintro ⟨r,d,c,s,t,stage,input,parsed,drawn,tail,dc,ds,dt,st,inp,ok⟩
    exact ⟨r,d,c,s,t,stage,parsed,drawn,tail,dc,ds,dt,st,(check_iff ..).mpr ⟨input,inp,ok⟩⟩

theorem evaluations (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) (ok : verify remaining key row session req proof = true)
    (table : Fin 3 → ℕ → E)
    (extract : ∀ r d c s t stage input, AkitaRootVerifier.read row req proof = some r →
      AkitaReplayedRoot.draw row session r = some d → decode r d = some c → AkitaSuccessor.read c = some s →
      AkitaRingSwitch.read row s = some t → AkitaStageOne.read row t = some stage →
      AkitaStageTwoInput.read r d t (publicClaim r s t) stage = some input →
      remaining key row session r d c s t (publicClaim r s t) stage input = true →
      ∃ words, AkitaPackedOpening.Partials r words table ∧ AkitaPackedOpening.Equation r d.weights words ∧
        AkitaPackedOpening.Outside r d.weights table) :
    ∀ i, (req i).value = Compression.Lib.mle (req i).point (table i) := by
  apply AkitaStageOneVerifier.evaluations _ key row session req proof ok table
  intro r d c s t stage parsed drawn dc ds dt st pass
  obtain ⟨input,inp,done⟩ := (check_iff ..).mp pass
  exact extract r d c s t stage input parsed drawn dc ds dt st inp done

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoInputVerifier
