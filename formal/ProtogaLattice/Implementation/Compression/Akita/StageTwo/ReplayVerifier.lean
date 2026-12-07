import ProtogaLattice.Implementation.Compression.Akita.StageTwo.InputVerifier
import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Replay

/-!
# Standard opening verifier through the late Stage 2 witness evaluation

The continuation checks the cubic output against the physical relation and
continues from the absorbed witness evaluation, as in Akita d50f700 `fold/mod.rs`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoReplayVerifier

open CompressedArgument CompressedTranscript AkitaRootVerifier
open AkitaRootSponge AkitaFoldChallengeVerifier AkitaRingSwitchVerifier

abbrev RemainingVerifier := Key → (ℕ × ℕ) → Bytes → (r : Root) → Draw → Decoded r →
  AkitaSuccessor.Checkpoint → AkitaRingSwitch.Checkpoint → E → AkitaStageOne.Checkpoint →
  AkitaStageTwoInput.Checkpoint → AkitaStageTwoReplay.Checkpoint → Bool

def check (remaining : RemainingVerifier) : AkitaStageTwoInputVerifier.RemainingVerifier :=
  fun key row session r d c s t scalar stage input => (AkitaStageTwoReplay.read row input).any fun output =>
    remaining key row session r d c s t scalar stage input output

theorem check_iff (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (r : Root) (d : Draw) (c : Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (scalar : E) (stage : AkitaStageOne.Checkpoint) (input : AkitaStageTwoInput.Checkpoint) :
    check remaining key row session r d c s t scalar stage input = true ↔ ∃ output,
      AkitaStageTwoReplay.read row input = some output ∧ remaining key row session r d c s t scalar stage input output = true := by
  cases h : AkitaStageTwoReplay.read row input <;> simp [check,h]

def verify (remaining : RemainingVerifier) : CompressedVerifiedFile.VerifyOpening :=
  AkitaStageTwoInputVerifier.verify (check remaining)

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
        ∃ output, AkitaStageTwoReplay.read row input = some output ∧
          remaining key row session r d c s t (publicClaim r s t) stage input output = true := by
  simp only [verify,AkitaStageTwoInputVerifier.accepted,check_iff]

theorem evaluations (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) (ok : verify remaining key row session req proof = true)
    (table : Fin 3 → ℕ → E)
    (extract : ∀ r d c s t stage input output, AkitaRootVerifier.read row req proof = some r →
      AkitaReplayedRoot.draw row session r = some d → decode r d = some c → AkitaSuccessor.read c = some s →
      AkitaRingSwitch.read row s = some t → AkitaStageOne.read row t = some stage →
      AkitaStageTwoInput.read r d t (publicClaim r s t) stage = some input → AkitaStageTwoReplay.read row input = some output →
      remaining key row session r d c s t (publicClaim r s t) stage input output = true →
      ∃ words, AkitaPackedOpening.Partials r words table ∧ AkitaPackedOpening.Equation r d.weights words ∧
        AkitaPackedOpening.Outside r d.weights table) :
    ∀ i, (req i).value = Compression.Lib.mle (req i).point (table i) := by
  apply AkitaStageTwoInputVerifier.evaluations _ key row session req proof ok table
  intro r d c s t stage input parsed drawn dc ds dt st inp pass
  obtain ⟨output,done,ok⟩ := (check_iff ..).mp pass
  exact extract r d c s t stage input output parsed drawn dc ds dt st inp done ok

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoReplayVerifier
