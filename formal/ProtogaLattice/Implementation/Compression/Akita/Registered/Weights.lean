import ProtogaLattice.Implementation.Compression.Akita.Setup.Page
import ProtogaLattice.Implementation.Compression.Akita.Cubic.CompressionLinear
import ProtogaLattice.Implementation.Compression.Akita.StageTwo.PackingLayout

/-!
# Registered compression and packing weights at Akita's root endpoint

Akita d50f700, `akita-verifier/src/stages/stage2.rs::expected_output_claim`.
The three coefficient-packing groups contribute to the linear weight. The
negative-binary selector multiplies the separate binary term.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRegisteredWeights

open CompressedArgument CompressedTranscript AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier
attribute [local instance] Circuit.fact_nonSquare_v1

def packing (row : ℕ × ℕ) (r : Root) (d : Draw) (c : Decoded r) (s : AkitaSuccessor.Checkpoint)
    (t : AkitaRingSwitch.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) : Option E :=
  (AkitaStageTwoPacking.registeredLayout row).map fun groups =>
    AkitaStageTwoPacking.rootWeight r groups d c s t two

/-- The continuation checks the remaining proof and supplies its relation-matrix
evaluation. The compression maps read the public setup matrix. -/
def linear (matrix : Array (Fin Params.v1Modulus)) (relation : AkitaBinaryWeight.ResolveLinear) : AkitaBinaryWeight.ResolveLinear :=
  fun key row session r d c s t scalar one mix two => do
    let pack ← packing row r d c s t two
    let compression ← AkitaCompressionLinear.weight row matrix s.alpha t.tau1 two.point
    let other ← relation key row session r d c s t scalar one mix two
    return other + pack + compression

def verify (matrix : Array (Fin Params.v1Modulus)) (relation : AkitaBinaryWeight.ResolveLinear) : CompressedVerifiedFile.VerifyOpening :=
  AkitaBinaryWeight.verify (linear matrix relation)

theorem endpoint (matrix : Array (Fin Params.v1Modulus)) (relation : AkitaBinaryWeight.ResolveLinear) (key : Key)
    (row : ℕ × ℕ) (session : Bytes) (r : Root) (d : Draw) (c : Decoded r)
    (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (scalar : E)
    (one : AkitaStageOne.Checkpoint) (mix : AkitaStageTwoInput.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) :
    AkitaStageTwoValidator.check (AkitaBinaryWeight.resolve (linear matrix relation)) key row session r d c s t scalar one mix two = true ↔
      ∃ pack compression other binary, packing row r d c s t two = some pack ∧
        AkitaCompressionLinear.weight row matrix s.alpha t.tau1 two.point = some compression ∧
        relation key row session r d c s t scalar one mix two = some other ∧
        AkitaBinaryWeight.weight row mix.binary.challenge one.point two.point = some binary ∧
        AkitaStageTwoSoundness.Validated one mix two (other+pack+compression) binary := by
  rw [AkitaBinaryWeight.checked_endpoint]
  cases hp : packing row r d c s t two <;>
    cases hc : AkitaCompressionLinear.weight row matrix s.alpha t.tau1 two.point <;>
    cases hr : relation key row session r d c s t scalar one mix two <;> simp [linear,hp,hc,hr]

def fixed (relation : AkitaBinaryWeight.ResolveLinear) : CompressedVerifiedFile.VerifyOpening :=
  fun key row session req proof => (AkitaSetupPage.deployed 4096).any fun matrix =>
    verify matrix relation key row session req proof

theorem accepted (relation : AkitaBinaryWeight.ResolveLinear) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    fixed relation key row session req proof = true ↔ ∃ matrix, AkitaSetupPage.deployed 4096 = some matrix ∧
    (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r)
      (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (one : AkitaStageOne.Checkpoint)
      (mix : AkitaStageTwoInput.Checkpoint),
      AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
      r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧ AkitaSuccessor.read c = some s ∧
      AkitaRingSwitch.read row s = some t ∧ AkitaStageOne.read row t = some one ∧
      AkitaStageTwoInput.read r d t (AkitaRingSwitchVerifier.publicClaim r s t) one = some mix ∧
      ∃ two, AkitaStageTwoReplay.read row mix = some two ∧ ∃ pack compression other binary,
        packing row r d c s t two = some pack ∧ AkitaCompressionLinear.weight row matrix s.alpha t.tau1 two.point = some compression ∧
        relation key row session r d c s t (AkitaRingSwitchVerifier.publicClaim r s t) one mix two = some other ∧
        AkitaBinaryWeight.weight row mix.binary.challenge one.point two.point = some binary ∧
        AkitaStageTwoSoundness.Validated one mix two (other+pack+compression) binary := by
  cases generated : AkitaSetupPage.deployed 4096 with
  | none => simp [fixed,generated]
  | some matrix =>
    simp only [fixed,generated,Option.any_some,Option.some.injEq,exists_eq_left']
    unfold verify AkitaBinaryWeight.verify AkitaStageTwoValidator.verify
    rw [AkitaStageTwoReplayVerifier.accepted]
    simp_rw [endpoint]

end ProtogaLattice.Exec.IVC.Lane.AkitaRegisteredWeights
