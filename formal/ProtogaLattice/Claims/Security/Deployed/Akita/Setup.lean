import ProtogaLattice.Proofs.Compression.Akita.Setup.PrefixBinding

/-! # Registered setup and matrix binding -/

namespace ProtogaLattice.Claims.Deployed

universe v

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec ProtogaLattice.Exec.IVC

open ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.IVC.Lane
  ProtogaLattice.Exec.Circuit

open ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.Lane.CompressSetup

attribute [local instance] fact_nonSquare_v1

variable {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

open CompressedArgument CompressedVerifiedFile CompressedTranscript

variable {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
  (four : S.lookups = 4)
  (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars = tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
  (two : (S.vf (CompressedPrefix.Statement.steps ∘ st)).columnVars = 2)
  (key : Key) (verifyOpening : VerifyOpening)

open AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier in
/-- On the registered coefficient-packing route, the fixed setup and replay determine the
packing, compression-linear and binary weights. The continuation checks the remaining proof
and returns the relation-matrix evaluation used at the cubic endpoint. -/
theorem kind15_akita_registered_weights (relation : AkitaBinaryWeight.ResolveLinear) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    AkitaRegisteredWeights.fixed relation key row session req proof = true ↔ ∃ matrix, AkitaSetupPage.deployed 4096 = some matrix ∧
    (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r)
      (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (one : AkitaStageOne.Checkpoint)
      (mix : AkitaStageTwoInput.Checkpoint),
      AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
      r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧ AkitaSuccessor.read c = some s ∧
      AkitaRingSwitch.read row s = some t ∧ AkitaStageOne.read row t = some one ∧
      AkitaStageTwoInput.read r d t (AkitaRingSwitchVerifier.publicClaim r s t) one = some mix ∧
      ∃ two, AkitaStageTwoReplay.read row mix = some two ∧ ∃ pack compression other binary,
        AkitaRegisteredWeights.packing row r d c s t two = some pack ∧ AkitaCompressionLinear.weight row matrix s.alpha t.tau1 two.point = some compression ∧
        relation key row session r d c s t (AkitaRingSwitchVerifier.publicClaim r s t) one mix two = some other ∧
        AkitaBinaryWeight.weight row mix.binary.challenge one.point two.point = some binary ∧
        AkitaStageTwoSoundness.Validated one mix two (other+pack+compression) binary :=
  AkitaRegisteredWeights.accepted relation key row session req proof

open AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier in
/-- The ordinary root obtains its fourth weight from the replayed setup claim. The child
checks the witness and selected setup-prefix openings, and the query evaluator supplies
the singleton setup weight at the Stage 3 point. -/
theorem kind15_akita_ordinary_matrix (suffix : AkitaOrdinaryRoot.Suffix) (key : Key)
    (row : ℕ × ℕ) {r : Root} (c : Decoded r) (s : AkitaSuccessor.Checkpoint)
    (t : AkitaRingSwitch.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) (value : E) :
    AkitaOrdinaryRoot.matrix suffix key row c s t two = some value ↔ ∃ three w,
      AkitaStageThree.read key row two = some three ∧ suffix.queryWeight three.point = some w ∧
      three.outputClaim = three.prefixEval*w ∧ suffix.verifyChild three = true ∧
      AkitaRelationMatrix.weight row c s.alpha t.tau1 two.point three.setupClaim = some value :=
  AkitaOrdinaryRoot.matrix_iff suffix key row c s t two value

/-- For the selected slot and any two proposed tables, acceptance of a false setup
inner product entails a concrete quadratic round collision or a wrong terminal evaluation. -/
theorem kind15_akita_setup_product (table : AkitaStageThreeSoundness.Tables) (weight : List E → Option E)
    (key : Key) (row : ℕ × ℕ) (two : AkitaStageTwoReplay.Checkpoint) (c : AkitaStageThree.Checkpoint)
    (checked : AkitaStageThree.checked weight key row two = some c)
    (wrong : c.setupClaim ≠ cubeSum c.selected.slot.rounds fun i => table 0 i * table 1 i) :
    AkitaStageThreeSoundness.Repairs table c.selected.slot.rounds c.steps [] c.setupClaim ∨
      c.prefixEval ≠ mle c.point (table 0) ∨ weight c.point ≠ some (mle c.point (table 1)) :=
  AkitaStageThreeSoundness.checked_claim table weight key row two c checked wrong

/-- With both tables fixed before the uniform round draws and true terminal evaluations,
a false inner product passes the ordinary root setup sumcheck with probability at most 48/q². -/
theorem kind15_uniform_setup_product (table : AkitaStageThreeSoundness.Tables) (slot : AkitaStageThree.Slot)
    (claim : E) (wrong : claim ≠ cubeSum slot.rounds fun i => table 0 i * table 1 i)
    (s : Strategy (Option (List E × E))) :
    prob s (sumcheck 2 (combRound slot.rounds table productComb) slot.rounds [] claim)
      (AkitaStageThreeSoundness.Checks table slot.rounds) ≤ 48 / (Params.v1Modulus : ℝ)^2 :=
  AkitaStageThreeSoundness.registered_loss table slot claim wrong s

/-- The registered layout and transcript through Stage 2 determine the entire query table. A false product
survives the checked endpoint only if a quadratic discrepancy vanishes at an actual
challenge or the claimed setup prefix differs from the proposed prefix table. -/
theorem kind15_registered_setup_binding (prefixTable : ℕ → E) (key : Key) (row : ℕ × ℕ)
    (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint)
    (c : AkitaStageThree.Checkpoint) (g : AkitaSetupQuery.Geometry) (roles : List AkitaSetupQuery.Role)
    (plan : AkitaSetupQueryPlan.prepare row t.tau1 = some (g,roles))
    (checked : AkitaStageThree.checked (AkitaSetupQueryPlan.weight row s.alpha t.tau1 two.point) key row two = some c)
    (wrong : c.setupClaim ≠ cubeSum c.selected.slot.rounds fun i =>
      prefixTable i * AkitaSetupQuery.flatTable g roles s.alpha two.point i) :
    AkitaStageThreeSoundness.Repairs ![prefixTable,AkitaSetupQuery.flatTable g roles s.alpha two.point]
      c.selected.slot.rounds c.steps [] c.setupClaim ∨ c.prefixEval ≠ mle c.point prefixTable :=
  AkitaOrdinarySetup.setup_binding prefixTable key row s t two c g roles plan checked wrong

open AkitaSetupPrefixTable in
/-- On the seeded setup prefix, a wrong ordinary root product requires a concrete bad
round draw or a transmitted evaluation inconsistent with every sufficient SHAKE page budget. -/
theorem kind15_public_setup_binding (key : Key) (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (c : AkitaStageThree.Checkpoint)
    (g : AkitaSetupQuery.Geometry) (roles : List AkitaSetupQuery.Role)
    (plan : AkitaSetupQueryPlan.prepare row t.tau1 = some (g,roles))
    (verified : AkitaStageThree.checked (AkitaSetupQueryPlan.weight row s.alpha t.tau1 two.point) key row two = some c)
    (budget : ℕ) (pages : Pages c.selected.slot) (derived : derive c.selected.slot budget = some pages)
    (wrong : c.setupClaim ≠ cubeSum c.selected.slot.rounds fun i =>
      table pages i * AkitaSetupQuery.flatTable g roles s.alpha two.point i) :
    AkitaStageThreeSoundness.Repairs ![table pages,AkitaSetupQuery.flatTable g roles s.alpha two.point]
      c.selected.slot.rounds c.steps [] c.setupClaim ∨ ¬ publicValue c.selected.slot c.point c.prefixEval :=
  AkitaSetupPrefixBinding.checked key row s t two c g roles plan verified budget pages derived wrong

end ProtogaLattice.Claims.Deployed
