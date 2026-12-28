import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompact
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompactOutput
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompactComposed
import ProtogaLattice.Implementation.Folding.Merged.Computation.Verifier
import ProtogaLattice.Proofs.Accumulation.Hash.BundleRounds
import tests.V1R.TwoSlotRDirectCloseCompression

/-!
# Variant R at its sizes: the compact compression game of the direct close

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9. The game of
`Proofs.IVC.Scheme.TwoSlotRDirectCloseCompact` at the deployed instance of variant R, with
challenges in `F_q[u]/(u^2 − 2)` and the spot-check deciders `rSpot` of 134 positions a kind.

* `rCompactField`: **the field part of the setup at the deployed instance**: the generator `2`
  of the code's points, the two coordinates of `F_{q^4}` over `F_{q^2}`, and `2 ≠ 0`.
* `rCompactBundle`: **each kind's bundled sum has true rounds at the deployed instance**, of
  degree one more than the longest term of the kind's CCS (`DirectCloseCompact.bundle_rounds`
  and `bundle_start`).
* `RDirectCloseCompact`, `rDirectCloseCompact_of`: **the game at any number of children**, for
  the deployed and for the ideal step circuits and on every permutation.
* `V1RDirectCloseCompact`, `V1RDirectCloseCompactTen`: at the deployed instance with 9 and with
  10 children.
* `V1RDirectCloseCompactDeployed`: **the deployed circuits under two named hypotheses and a setup that is
  not constructed**: the
  open proposition of the direct close and Akita's opening knowledge for this game.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseCompact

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
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRDirectCloseCompression

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The field part of the compact game's setup at the deployed instance.** For variant R at
any number of children:

* the element `2` of the base field generates the points of each kind's code
  (`DirectCloseCompact.evaluates` at the generator `2`);
* the two coordinates of `F_{q^4}` over `F_{q^2}` on the basis `1, v` vanish together only at
  zero (`DirectCloseCompact.coord_faithful` at `coords = 2`);
* `2 ≠ 0` in `F_{q^2}` (`DirectCloseCompact.two`). -/
theorem rCompactField (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (Ms : CircuitKind → SideGadget)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) :
    (∀ kind, EvaluatesOn (algebraMap (ZMod Q) RField 2)
      ((rScheme children hK params seed circuits B T Ms lays words).steps kind).step.code) ∧
    (∀ x : RField, (∀ i : Fin 2, (Fq4.towerBasis (q := Q) (r := 2)).coord i x = 0) → x = 0) ∧
    (2 : Fq2 Q 2) ≠ 0 := by
  refine ⟨fun kind => evaluatesOn_extend (K := RField) (2 : ZMod Q) _ rStepPoints_injective,
    fun x zero => ?_, two_ne_zero_fq2⟩
  exact (Fq4.towerBasis (q := Q) (r := 2)).ext_elem_iff.mpr fun i => by
    rw [map_zero, Finsupp.zero_apply]
    exact zero i

/-- **Each kind's bundled sum has true rounds at the deployed instance.** For variant R at any
number of children, each kind, bundling point, public input and message: there are a sum over
the cube `{0,1}^26` and round polynomials over `F_{q^4}` that are its true rounds
(`DirectCloseCompact.bundle_rounds`), of degree at most one more than the longest term of the
kind's CCS, and before any challenge the sum is the kind's bundled sum on the message
(`DirectCloseCompact.bundle_start`). -/
theorem rCompactBundle (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (Ms : CircuitKind → SideGadget)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    (τ : Fin (6 + 20) → RField) (x : Fin (4 + 4) → RField) (w : Fin (2 ^ 21) → RField) :
    ∃ (truth : List RField → RField) (round : List RField → Polynomial RField),
      Lib.RoundTruth
        (((rSteps children hK params seed circuits B T Ms lays words).cs kind).longest + 1)
        (6 + 20) truth round ∧
      truth [] = ((rScheme children hK params seed circuits B T Ms lays words).steps
        kind).step.system.bundle τ x w := by
  obtain ⟨truth, round, rounds, start, -⟩ :=
    ((rSteps children hK params seed circuits B T Ms lays words).cs kind).bundle_roundTruth
      (K := RField) τ x w
  exact ⟨truth, round, rounds, start⟩

/-- **The compact compression game of the direct close of variant R** at `children` children.
At a parameter list, a seed and five tags, take any circuits, block, side gadgets, lane layouts
and lane words, and variant R over them: the deployed step circuits at the side gadgets
`rSideGadgets` and the ideal ones at `rIdealSides`.

* **The field and the positions.** The challenges are in `F_q[u]/(u^2 − 2)`, of `q^2` elements,
  and each kind's decider opens 134 positions.
* For every type `Shown` of clear values, every permutation `O` and every setup `S` of the
  compact game on `O` with at most 150 coordinates, whose one batch has at most 300 for rounds,
  degree and members together at every view, and whose register has at most 298 lanes and named
  values together:
  * **The draws fit** with error at most `2^−119`.
  * **Knowledge with ideal openings.** A prover with `queries` queries in the state-restoration
    experiment makes the verifier accept two tables whose clear claim the clear final verifier
    `DirectCloseAccepts` rejects on `O` with probability at most `queries / 2^119`.
  * **Knowledge with Akita's openings.** Under DR-028's `OpeningKnowledge` for this game and
    the event `CloseForged`, with the error `εAkita`, each prover wins with probability at most
    `queries / 2^119 + εAkita`.
  * **Composition with ideal openings** and **with Akita's openings**, as in
    `RDirectCloseCompression`.
  * **The ideal final verifier.** With certificates within the bound that verify on `O` and
    open the export digests, the ideal final verifier `DirectCloseIdealAccepts` accepts each
    clear claim that the clear one accepts.
  * **Completeness at the level of the claims.** For a claim that the clear verifier accepts on
    `O` whose accumulators' messages are systematic, and messages of the setup that hold the
    honest two tables, the transcript holds the claim, has the five parts that the argument
    shows at every challenge, and no challenge before the sum-check is bad.

`εAkita` has no number, and it is a term of its own. No setup is constructed here: the
register's binding to the two tables (`DirectCloseCompact.binds`), the bundled sum's rounds and
the batch are fields of the setup. `rCompactField` gives the setup's field part. -/
def RDirectCloseCompact (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    let R := rScheme children hK params seed circuits B T Ms lays words
    Fintype.card (Fq2 Q 2) = Q ^ 2 ∧
    (∀ kind, (rSpot params kind).queries = 134) ∧
    ∀ (Shown : Type) (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
      (S : R.DirectCloseCompact (rSpot params) Shown O (Fq2 Q 2)),
      S.coords ≤ 150 →
      (∀ V, (S.batch V).n + S.degree + (S.batch V).members ≤ 300) →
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
        ∀ (f : S.First) (m : S.Main), S.opening f = honestOpening p coeffs steps z0 zn →
          S.body f m = honestBody O p →
          ∀ (point : Fin 21 → Fq2 Q 2) (batch : Fq2 Q 2),
            (S.transcript f point m batch).claim = ⟨steps, z0, zn, some p⟩ ∧
            (LaneChecked (S.transcript f point m batch) ∧
              PathsOpen O (S.transcript f point m batch) ∧
              Bundled (S.transcript f point m batch) ∧
              JointClaimed S.generator O (S.transcript f point m batch) ∧
              JointAccepted S.generator O (S.transcript f point m batch)) ∧
            pointExceptions (E := Fq2 Q 2) S.generator (S.opening f) = ∅ ∧
            batchExceptions S.generator O (S.opening f) point (S.body f m) = ∅ ∧
            S.mixBad (S.transcript f point m batch) = ∅

theorem rDirectCloseCompact_of (children : ℕ) (hK : children + 1 < 2 ^ 32)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RDirectCloseCompact children hK params seed T := by
  intro circuits B Ms lays words R
  refine ⟨Fq2.card _ _, fun _ => rfl, fun Shown O S coords shared main => ?_⟩
  have fits : S.Fits (1 / 2 ^ 119) :=
    DirectCloseCompact.Fits.of_sizes S three_hundred_le (by norm_num)
      (by change 134 + 134 + 2 ≤ 300; norm_num) (by omega) shared main
  exact ⟨fits, fun st queries => S.sound fits st queries,
    fun Real winsOf queries εAkita akita real =>
      S.real_sound fits winsOf queries εAkita akita real,
    fun Fails st queries => S.composed fits Fails st queries,
    fun Fails Real winsOf queries εAkita δ akita clear real =>
      S.composed_real fits Fails winsOf queries εAkita akita clear real,
    fun t bound certs accepts exports =>
      (R.directCloseIdealAccepts_iff O bound certs t.claim).mpr ⟨accepts, exports⟩,
    fun p coeffs steps z0 zn accepts systematic f m first body point batch =>
      S.honest_complete accepts systematic first body point batch⟩

/-- **The compact compression game of the direct close of variant R with 9 children.** -/
def V1RDirectCloseCompact : Prop :=
  AtDeployed (RDirectCloseCompact 9 nine_children)

theorem v1RDirectCloseCompact : V1RDirectCloseCompact := fun _ _ =>
  rDirectCloseCompact_of 9 nine_children _ _ _

/-- **The compact compression game of the direct close of variant R with 10 children.** -/
def V1RDirectCloseCompactTen : Prop :=
  AtDeployed (RDirectCloseCompact 10 ten_children)

theorem v1RDirectCloseCompactTen : V1RDirectCloseCompactTen := fun _ _ =>
  rDirectCloseCompact_of 10 ten_children _ _ _

open ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame in
/-- **The deployed step circuits with the compact direct close, under two named hypotheses and
a setup that is not constructed.** The second conclusion is for a setup `S` of the compact
game, whose field `binds` no theorem proves at the deployed layout, so the setup is a third
hypothesis. At the deployed v1 instance with nine children, a block that fits from row
120,278, an encoding of clear claims, a bound on the steps, two machine profiles and an error
`εTransfer`, assume

* the open proposition `OpenSecurity.two_slot_direct_close_transfer` at the deployed instance
  with the error `εTransfer`, and
* for a seed and a setup `S` of the compact game on Poseidon2 with sizes of at most 300,
  Akita's opening knowledge `OpeningKnowledge` for `S.game` and the event `CloseForged`, with
  the error `εAkita`.

Then

* `V1RDirectCloseDeployedKnowledgeSoundStatement` holds at `εTransfer`; and
* each prover with Akita's openings makes the compact game's verifier accept a statement that
  has no clear claim accepted on Poseidon2 with probability at most
  `queries / 2^119 + εAkita`, over the verifier's coins at that seed.

The two conclusions are about two experiments, and no theorem joins them in one inequality:
the first is over a sampled seed and two machines' tapes, and the second is over the game's
coins at a fixed seed. `εTransfer`, `queries / 2^119` and `εAkita` stay three terms. Neither
hypothesis is proved for an error below one, and no setup `S` is constructed. The game is the
one whose positions are the sponge's over the whole message; `V1RDirectCloseCoin` of
`tests/V1R/TwoSlotRDirectCloseCoin.lean` is the game with drawn positions. -/
def V1RDirectCloseCompactDeployed : Prop :=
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
        ∀ (seed : List UInt8) (Shown : Type)
          (S : (v1Scheme base circuits B lays words seed).DirectCloseCompact
            (v1Deciders base seed) Shown (Duplex.poseidonZ Q) (Fq2 Q 2)),
          S.coords ≤ 150 →
          (∀ V, (S.batch V).n + S.degree + (S.batch V).members ≤ 300) →
          S.lanes + S.values + 2 ≤ 300 →
          ∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
            OpeningKnowledge S.game winsOf (CloseForged (Duplex.poseidonZ Q)) queries εAkita →
              ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita

theorem v1RDirectCloseCompactDeployed : V1RDirectCloseCompactDeployed := by
  intro base circuits B lays words hR claim depth attackCost extractCost εTransfer transfer
  refine ⟨((v1RDirectCloseTransferGives base circuits B lays words hR claim depth attackCost
    extractCost εTransfer).mp transfer).2.2, fun seed Shown S coords shared main => ?_⟩
  exact ((v1RDirectCloseCompact base seed circuits B _ lays words).2.2 Shown
    (Duplex.poseidonZ Q) S coords shared main).2.2.1

end ProtogaLattice.Tests.TwoSlotRDirectCloseCompact

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompact.rCompactField
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompact.rCompactBundle
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompact.rDirectCloseCompact_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompact.v1RDirectCloseCompact
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompact.v1RDirectCloseCompactTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompact.v1RDirectCloseCompactDeployed
#audit_axioms ProtogaLattice.Compression.Game.RoundCodec.derivedCoeffs_sum
#audit_axioms ProtogaLattice.Compression.Game.RoundCodec.derived_encodes
#audit_axioms ProtogaLattice.Compression.Game.RoundCodec.natDegree_X_mul_coeffPoly_le
#audit_axioms ProtogaLattice.Compression.Game.RoundCodec.quotientPoly_sum
#audit_axioms ProtogaLattice.Compression.Game.RoundCodec.quotientPoly_natDegree
#audit_axioms ProtogaLattice.Compression.Game.RoundCodec.quotient_encodes
#audit_axioms ProtogaLattice.Compression.Game.codedSumcheck_ends
#audit_axioms ProtogaLattice.Compression.Game.codedSumcheck_avoids
#audit_axioms ProtogaLattice.Compression.Game.codedSumcheck_densityLe
#audit_axioms ProtogaLattice.Compression.Game.roundTruth_pad
#audit_axioms ProtogaLattice.Compression.Game.padTruth_full
#audit_axioms ProtogaLattice.Compression.Game.padTruth_nil
#audit_axioms ProtogaLattice.Compression.Game.mapCoeffs_natDegree_le
#audit_axioms ProtogaLattice.Compression.Game.mapCoeffs_eval
#audit_axioms ProtogaLattice.Compression.Lib.RoundTruth.zero
#audit_axioms ProtogaLattice.Compression.Lib.RoundTruth.mono
#audit_axioms ProtogaLattice.Compression.Lib.RoundTruth.add
#audit_axioms ProtogaLattice.Compression.Lib.RoundTruth.const_mul
#audit_axioms ProtogaLattice.Compression.Lib.RoundTruth.sum
#audit_axioms ProtogaLattice.Compression.Lib.RoundTruth.restrict
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainGame_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.card_kindPointExceptions_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.pointExceptions_density
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.card_kindBatchExceptions_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.batchExceptions_density
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.roundTruth_of
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.side_truth
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.mix_sub
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.claimed_of_mix
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.argument_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.argument_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.game_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.game_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.sound_forged
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.real_sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.composed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.composed_real
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.honest_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.bad_of_no_accumulator
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.Fits.of_sizes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.CompactOutside.card
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compactOneStep_elements
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compactBeforeRefresh_elements
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compactPastRefresh_elements
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compactOutput_bytes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compactOutput_breakdown
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compactOutput_cases
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compactOutput_saving
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compactSlots
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.bundleComb_degree
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.bundle_rounds
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.cubeSum_onIndex
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.eval_bundleComb
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.bundle_start
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.bundle_final
#audit_axioms ProtogaLattice.Exec.FqCCS.totalDegree_list_sum_le
#audit_axioms ProtogaLattice.Exec.FqCCS.totalDegree_list_X_prod_le
#audit_axioms ProtogaLattice.Exec.FqCCS.termComb_degree
#audit_axioms ProtogaLattice.Exec.FqCCS.rowVal_toSystem
#audit_axioms ProtogaLattice.Exec.FqCCS.length_le_longest
#audit_axioms ProtogaLattice.Exec.FqCCS.bundle_roundTruth
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.composed_extraction
