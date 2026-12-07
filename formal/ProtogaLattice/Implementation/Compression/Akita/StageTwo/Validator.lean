import ProtogaLattice.Implementation.Compression.Akita.StageTwo.ReplayVerifier
import ProtogaLattice.Proofs.Compression.Akita.StageTwo.Soundness

/-!
# Checking the replayed cubic endpoint

Akita d50f700 `fold/mod.rs::verify_fold` resolves the setup contribution before
`validate_stage2_replay` checks the terminal equation. A successful resolver supplies
the combined linear weight and the weighted binary selector from the remaining verification.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoValidator

open CompressedArgument CompressedTranscript AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier
open AkitaRingSwitchVerifier AkitaStageTwoSoundness Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Resolve := Key → (ℕ × ℕ) → Bytes → (r : Root) → Draw → Decoded r →
  AkitaSuccessor.Checkpoint → AkitaRingSwitch.Checkpoint → E → AkitaStageOne.Checkpoint →
  AkitaStageTwoInput.Checkpoint → AkitaStageTwoReplay.Checkpoint → Option (E × E)

def acceptsWeights (one : AkitaStageOne.Checkpoint) (mix : AkitaStageTwoInput.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (weights : E × E) : Bool :=
  two.outputClaim == AkitaStageTwoRelation.output mix.batch.challenge (eqEval one.point two.point)
    weights.1 weights.2 two.witness

theorem acceptsWeights_iff (one : AkitaStageOne.Checkpoint) (mix : AkitaStageTwoInput.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (weights : E × E) :
    acceptsWeights one mix two weights = true ↔ Validated one mix two weights.1 weights.2 := by
  exact beq_iff_eq

def check (resolve : Resolve) : AkitaStageTwoReplayVerifier.RemainingVerifier :=
  fun key row session r d c s t scalar one mix two =>
    (resolve key row session r d c s t scalar one mix two).any (acceptsWeights one mix two)

def verify (resolve : Resolve) : CompressedVerifiedFile.VerifyOpening :=
  AkitaStageTwoReplayVerifier.verify (check resolve)

theorem accepted (resolve : Resolve) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    verify resolve key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r)
        (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (one : AkitaStageOne.Checkpoint)
        (mix : AkitaStageTwoInput.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) (weights : E × E),
        AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧ AkitaSuccessor.read c = some s ∧
        AkitaRingSwitch.read row s = some t ∧ AkitaStageOne.read row t = some one ∧
        AkitaStageTwoInput.read r d t (publicClaim r s t) one = some mix ∧
        AkitaStageTwoReplay.read row mix = some two ∧
        resolve key row session r d c s t (publicClaim r s t) one mix two = some weights ∧
        Validated one mix two weights.1 weights.2 := by
  rw [verify,AkitaStageTwoReplayVerifier.accepted]
  apply and_congr_right
  intro _
  constructor
  · rintro ⟨r,d,c,s,t,one,mix,hr,hd,hn,hc,hs,ht,h1,hm,two,h2,done⟩
    cases h : resolve key row session r d c s t (publicClaim r s t) one mix two with
    | none => simp [check,h] at done
    | some w => exact ⟨r,d,c,s,t,one,mix,two,w,hr,hd,hn,hc,hs,ht,h1,hm,h2,h,(acceptsWeights_iff ..).mp
        (by simpa [check,h] using done)⟩
  · rintro ⟨r,d,c,s,t,one,mix,two,w,hr,hd,hn,hc,hs,ht,h1,hm,h2,hw,ok⟩
    exact ⟨r,d,c,s,t,one,mix,hr,hd,hn,hc,hs,ht,h1,hm,two,h2,by simpa [check,hw] using (acceptsWeights_iff ..).mpr ok⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoValidator
