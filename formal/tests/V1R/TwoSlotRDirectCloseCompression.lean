import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompression
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseOutput
import ProtogaLattice.Proofs.Accumulation.Hash.CloseConsistencyV1
import tests.V1R.TwoSlotRDirectCloseTransfer
import tests.V1R.TwoSlotRDirectCloseTen
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the compression game of the direct close

Decision record: `paper/decisions/DR-045-direct-close-compression.md`. The game of
`Proofs.IVC.Scheme.TwoSlotRDirectCloseCompression` at the deployed instance of variant R, with
challenges in `F_q[u]/(u^2 − 2)` and the spot-check deciders `rSpot` of 134 positions a kind.

* `three_hundred_le`: 300 draws' sizes over `q^2` are at most `2^−119`.
* `RDirectCloseCompression`, `rDirectCloseCompression_of`: **the game at any number of
  children**, for the deployed and for the ideal step circuits and on every permutation.
* `V1RDirectCloseCompression`, `V1RDirectCloseCompressionTen`: at the deployed instance with 9
  and with 10 children.
* `V1RDirectCloseCompressionDeployed`: **the deployed circuits under two named hypotheses and a setup that is
  not constructed**:
  the open proposition of the direct close and Akita's opening knowledge for this game.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseCompression

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRTen

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- A draw of size at most 300 over the opening field of `q^2` elements has density at most
`2^−119`. -/
theorem three_hundred_le : ((300 : ℕ) : ℝ) / Fintype.card (Fq2 Q 2) ≤ 1 / 2 ^ 119 := by
  rw [Fq2.card, div_le_div_iff₀ (by norm_num [Params.v1Modulus]) (by positivity)]
  norm_num [Params.v1Modulus]

/-- **The compression game of the direct close of variant R** at `children` children. At a
parameter list, a seed and five tags, take any circuits, block, side gadgets, lane layouts and
lane words, and variant R over them: the deployed step circuits at the side gadgets
`rSideGadgets` and the ideal ones at `rIdealSides`.

* **The field and the positions.** The challenges are in `F_q[u]/(u^2 − 2)`, of `q^2` elements,
  and each kind's decider opens 134 positions.
* For every permutation `O` and every setup `S` of the game on `O` whose bundled sum-check has
  degree at most 300, whose batches have at most 300 for rounds, degree and members together,
  and whose register has at most 298 lanes and named values together:
  * **The draws fit** with error at most `2^−119`.
  * **Knowledge with ideal openings.** A prover with `queries` queries in the state-restoration
    experiment makes the verifier accept two tables whose clear claim the clear final verifier
    `DirectCloseAccepts` rejects on `O` with probability at most `queries / 2^119`.
  * **Knowledge with Akita's openings.** Under DR-028's `OpeningKnowledge` for this game and
    the event `CloseForged`, with the error `εAkita`, each prover wins with probability at most
    `queries / 2^119 + εAkita`.
  * **Composition with ideal openings.** For every property `Fails` of a clear claim, the
    verifier accepts two tables whose clear claim fails with probability at most
    `queries / 2^119` more than the probability that the clear verifier accepts that claim on
    `O` and it fails.
  * **Composition with Akita's openings.** Under `OpeningKnowledge` for the event
    `AcceptsFailing Fails`, and a bound `δ` on the probability that the clear verifier accepts
    a failing clear claim of the game's tables, each prover wins with probability at most
    `queries / 2^119 + δ + εAkita`.
  * **The ideal final verifier.** With certificates within the bound that verify on `O` and
    open the export digests, the ideal final verifier `DirectCloseIdealAccepts` accepts each
    clear claim that the clear one accepts.
  * **Completeness at the level of the claims.** For a claim that the clear verifier accepts on
    `O` whose accumulators' messages are systematic, the honest transcript holds the claim, has
    the five parts that the argument shows at every challenge, and no challenge is bad.

`εAkita` has no number, and it is a term of its own: it is not a share of the permutations of
any bound of variant R. No setup is constructed here: the register's binding to the two tables
(`DirectCloseCompression.binds`) and the bundled sum-check's rounds are fields of the setup. -/
def RDirectCloseCompression (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    let R := rScheme children hK params seed circuits B T Ms lays words
    Fintype.card (Fq2 Q 2) = Q ^ 2 ∧
    (∀ kind, (rSpot params kind).queries = 134) ∧
    ∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
      (S : R.DirectCloseCompression (rSpot params) O (Fq2 Q 2)),
      S.bundleDegree ≤ 300 →
      (∀ V β g, (S.batches V β g).n + (S.batches V β g).d + (S.batches V β g).members ≤ 300) →
      S.lanes + S.values + 2 ≤ 300 →
      S.Fits (1 / 2 ^ 119) ∧
      (∀ (st : Strategy (Option (Option (R.CloseTranscript (rSpot params) (Fq2 Q 2)))))
        (queries : ℕ),
        prob st (restore S.game queries [])
          (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
            R.DirectCloseAccepts (rSpot params) O t.claim) ≤ queries * (1 / 2 ^ 119)) ∧
      (∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
        OpeningKnowledge S.game winsOf (CloseForged O) queries εAkita →
          ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita) ∧
      (∀ (Fails : R.DirectCloseClaim (rSpot params) → Prop)
        (st : Strategy (Option (Option (R.CloseTranscript (rSpot params) (Fq2 Q 2)))))
        (queries : ℕ),
        prob st (restore S.game queries []) (DirectCloseCompression.AcceptsFailing Fails) ≤
          queries * (1 / 2 ^ 119) +
            prob st (restore S.game queries [])
              (DirectCloseCompression.ClearAcceptsFailing O Fails)) ∧
      (∀ (Fails : R.DirectCloseClaim (rSpot params) → Prop) (Real : Type) (winsOf : Real → ℝ)
        (queries : ℕ) (εAkita δ : ℝ),
        OpeningKnowledge S.game winsOf (DirectCloseCompression.AcceptsFailing Fails) queries
            εAkita →
          (∀ st, prob st (restore S.game queries [])
            (DirectCloseCompression.ClearAcceptsFailing O Fails) ≤ δ) →
          ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + δ + εAkita) ∧
      (∀ (t : R.CloseTranscript (rSpot params) (Fq2 Q 2)) (bound : CircuitKind → ℕ)
        (certs : ∀ kind, List (R.Cert kind)),
        R.DirectCloseAccepts (rSpot params) O t.claim →
        (∀ p, t.claim.proof = some p →
          (∀ kind, (certs kind).length ≤ bound kind) ∧
            (∀ kind, ∀ C ∈ certs kind, R.Verified O kind C) ∧
            ∀ kind, chainDigest (R.expHash kind) ((certs kind).map R.stmt) =
              p.running.2.exp.get kind) →
        R.DirectCloseIdealAccepts (rSpot params) O bound (t.claim, certs)) ∧
      ∀ (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps (rSpot params)))
        (coeffs : CircuitKind → Fin (2 ^ 21) → RField) (steps : ℕ) (z0 zn : R.types.State),
        R.DirectCloseAccepts (rSpot params) O ⟨steps, z0, zn, some p⟩ →
        (∀ kind a W, p.close.acc kind = some (a, W) →
          W.msg = sysMessage S.generator (coeffs kind)) →
        ∀ (point : Fin 21 → Fq2 Q 2) (batch : Fq2 Q 2),
          (honest O p coeffs steps z0 zn point batch).claim = ⟨steps, z0, zn, some p⟩ ∧
          LaneChecked (honest O p coeffs steps z0 zn point batch) ∧
          PathsOpen O (honest O p coeffs steps z0 zn point batch) ∧
          Bundled (honest O p coeffs steps z0 zn point batch) ∧
          JointClaimed S.generator O (honest O p coeffs steps z0 zn point batch) ∧
          JointAccepted S.generator O (honest O p coeffs steps z0 zn point batch) ∧
          S.pointBad (honestOpening p coeffs steps z0 zn) = ∅ ∧
          S.batchBad (honestOpening p coeffs steps z0 zn) point (honestBody O p) = ∅

theorem rDirectCloseCompression_of (children : ℕ) (hK : children + 1 < 2 ^ 32)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RDirectCloseCompression children hK params seed T := by
  intro circuits B Ms lays words R
  refine ⟨Fq2.card _ _, fun _ => rfl, fun O S bundle fresh main => ?_⟩
  have fits : S.Fits (1 / 2 ^ 119) :=
    DirectCloseCompression.Fits.of_sizes S three_hundred_le (by norm_num)
      (by change 134 + 134 + 2 ≤ 300; norm_num) bundle fresh main
  refine ⟨fits, fun st queries => S.sound fits st queries,
    fun Real winsOf queries εAkita akita real =>
      S.real_sound fits winsOf queries εAkita akita real,
    fun Fails st queries => S.composed fits Fails st queries,
    fun Fails Real winsOf queries εAkita δ akita clear real =>
      S.composed_real fits Fails winsOf queries εAkita akita clear real,
    fun t bound certs accepts exports =>
      (R.directCloseIdealAccepts_iff O bound certs t.claim).mpr ⟨accepts, exports⟩,
    fun p coeffs steps z0 zn accepts systematic point batch => ?_⟩
  obtain ⟨lanes, paths, bundled, claimed, accepted⟩ :=
    honest_checks (E := Fq2 Q 2) S.evaluates accepts systematic point batch
  obtain ⟨pointGood, batchGood⟩ := S.honest_off_bad accepts systematic point
  exact ⟨honest_claim O p coeffs steps z0 zn point batch, lanes, paths, bundled, claimed,
    accepted, pointGood, batchGood⟩

/-- **The compression game of the direct close of variant R with 9 children.** -/
def V1RDirectCloseCompression : Prop :=
  AtDeployed (RDirectCloseCompression 9 nine_children)

theorem v1RDirectCloseCompression : V1RDirectCloseCompression := fun _ _ =>
  rDirectCloseCompression_of 9 nine_children _ _ _

/-- **The compression game of the direct close of variant R with 10 children.** -/
def V1RDirectCloseCompressionTen : Prop :=
  AtDeployed (RDirectCloseCompression 10 ten_children)

theorem v1RDirectCloseCompressionTen : V1RDirectCloseCompressionTen := fun _ _ =>
  rDirectCloseCompression_of 10 ten_children _ _ _

open ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame in
/-- **The deployed step circuits with the compressed direct close, under two named hypotheses
and a setup that is not constructed.** The second conclusion is for a setup `S` of the game,
whose field `binds` no theorem proves at the deployed layout, so the setup is a third
hypothesis. At the deployed v1 instance with nine children, a block that fits from row
120,278, an encoding of clear claims, a bound on the steps, two machine profiles and an error
`εTransfer`, assume

* the open proposition `OpenSecurity.two_slot_direct_close_transfer` at the deployed instance
  with the error `εTransfer`, and
* for a seed and a setup `S` of the game on Poseidon2 with sizes of at most 300, Akita's
  opening knowledge `OpeningKnowledge` for `S.game` and the event `CloseForged`, with the error
  `εAkita`.

Then

* `V1RDirectCloseDeployedKnowledgeSoundStatement` holds at `εTransfer`: every machine that
  outputs a clear claim has an extractor that returns a valid run or a collision of a fixed
  sponge, except with probability `εTransfer` over the seed and the tapes, on the claims that
  the clear final verifier accepts on Poseidon2; and
* each prover with Akita's openings makes the game's verifier accept a statement that has no
  clear claim accepted on Poseidon2 with probability at most `queries / 2^119 + εAkita`, over
  the verifier's coins at that seed.

The two conclusions are about two experiments, and no theorem joins them in one inequality: the
first is over a sampled seed and two machines' tapes, and the second is over the game's coins at
a fixed seed. `εTransfer`, `queries / 2^119` and `εAkita` stay three terms. Neither hypothesis
is proved for an error below one, and no setup `S` is constructed. The game is the one whose
positions are the sponge's over the whole message; `V1RDirectCloseCoin` of
`tests/V1R/TwoSlotRDirectCloseCoin.lean` is the game with drawn positions. -/
def V1RDirectCloseCompressionDeployed : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ (claim : ∀ seed, Encoding
        ((v1Scheme base circuits B lays words seed).DirectCloseClaim (v1Deciders base seed)))
      (depth : ℕ) (attackCost extractCost : MachineProfile) (εTransfer : ℚ),
      OpenSecurity.two_slot_direct_close_transfer
          (fun seed => v1Instance base circuits B lays words seed)
          (fun seed => v1Scheme base circuits B lays words seed)
          (fun seed => v1Deciders base seed)
          (fun seed kind => rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
            (rCertTags (rWords base seed)) lays words kind)
          base rStepCode (rStepCorrector RField) rStepError claim depth attackCost extractCost
          εTransfer →
      V1RDirectCloseDeployedKnowledgeSoundStatement base circuits B lays words claim depth
          attackCost extractCost εTransfer ∧
        ∀ (seed : List UInt8)
          (S : (v1Scheme base circuits B lays words seed).DirectCloseCompression
            (v1Deciders base seed) (Duplex.poseidonZ Q) (Fq2 Q 2)),
          S.bundleDegree ≤ 300 →
          (∀ V β g,
            (S.batches V β g).n + (S.batches V β g).d + (S.batches V β g).members ≤ 300) →
          S.lanes + S.values + 2 ≤ 300 →
          ∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
            OpeningKnowledge S.game winsOf (CloseForged (Duplex.poseidonZ Q)) queries εAkita →
              ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita

theorem v1RDirectCloseCompressionDeployed : V1RDirectCloseCompressionDeployed := by
  intro base circuits B lays words hR claim depth attackCost extractCost εTransfer transfer
  refine ⟨((v1RDirectCloseTransferGives base circuits B lays words hR claim depth attackCost
    extractCost εTransfer).mp transfer).2.2, fun seed S bundle fresh main => ?_⟩
  exact ((v1RDirectCloseCompression base seed circuits B _ lays words).2.2
    (Duplex.poseidonZ Q) S bundle fresh main).2.2.1

end ProtogaLattice.Tests.TwoSlotRDirectCloseCompression

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompression.three_hundred_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompression.rDirectCloseCompression_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompression.v1RDirectCloseCompression
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompression.v1RDirectCloseCompressionTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompression.v1RDirectCloseCompressionDeployed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.directCloseAccepts_of_checks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.bundlePart_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.bundlePart_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.argument_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.argument_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.card_kindPointBad_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.pointBad_density
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.card_kindBatchBad_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.batchBad_density
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.game_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.game_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.sound_forged
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.real_sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.honest_claim
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.honest_checks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.honest_off_bad
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.argument_of_no_accumulator
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.bad_of_no_accumulator
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.no_accumulator
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.honest_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.prob_or_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.composed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.composed_real
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.Fits.of_sizes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.CloseOutside.card
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.oneStep_elements
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.beforeRefresh_elements
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.pastRefresh_elements
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.closeOutput_bytes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.closeOutput_cases
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.closeTable_cells
