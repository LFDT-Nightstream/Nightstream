import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenShared
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSharedOutput
import tests.V1R.TwoSlotRDirectCloseHidden
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the register with committed points and each `D` named once

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13.
`tests/V1R/TwoSlotRDirectCloseHidden.lean` has the register `rHidden` that keeps each
accumulator's points committed. Here is `hiddenShared` at variant R's sizes: the same batch,
weights, sums and checks, with a named message that holds the two coordinates of each
accumulator's `D` once.

* `rHiddenShared`: **the register at variant R's sizes**, on the setup `rPointSetup`.
* `rHiddenShared_checks`: its batch, weights, round encoding, forms, claimed values and ends
  are those of `rHidden`.
* `rHiddenShared_shape`: its messages, `441 + 48 a` elements.
* `rHiddenShared_blind`: the verifier's parts are the same at two views that differ in the
  points alone.
* `rHiddenShared_fits`, `rHiddenShared_restores`: its draws fit with error at most `2^−119`,
  and the step that the theorems past the game read.
* `RDirectCloseHiddenShared`, `rDirectCloseHiddenShared_of`: **the game**: knowledge with
  ideal openings and with Akita's, lossless encodings, and acceptance of a table that clears
  the register.
* `V1RDirectCloseHiddenShared`, `v1RDirectCloseHiddenShared`: the statement at the deployed
  parameters.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared

open Finset Equiv ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed
  ProtogaLattice.Tests.TwoSlotRDirectCloseHidden
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **The register with committed points and each `D` named once, at variant R's sizes**:
`hiddenShared` on `rPointSetup`, at a shape, for any weights `cube` of the cube lanes and
`ycube` of the towers' cubes. -/
noncomputable def rHiddenShared (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rPointSetup children hK params seed circuits B T Ms lays words tags s).Sided :=
  hiddenShared (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
    (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
    (Ds := rSpot tags) (hq := rSpot_queries tags)
    (rAccSizes children hK params seed circuits B T Ms lays words s)
    (rHiddenSizes children hK params seed circuits B T Ms lays words s) rTreeSizes
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    cube ycube

/-- **The register's checks are those of `rHidden`**: the same lanes, values, degree, batch,
weights, round encoding, forms, sums' claimed values and ends. The named message alone
differs. -/
theorem rHiddenShared_checks (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let D := rHidden children hK params seed circuits B T Ms lays words tags s cube ycube
    let D' := rHiddenShared children hK params seed circuits B T Ms lays words tags s cube ycube
    D'.lanes = D.lanes ∧ D'.values = D.values ∧ D'.degree = D.degree ∧ D'.claims = D.claims ∧
      D'.batch = D.batch ∧ D'.weights = D.weights ∧ D'.codec = D.codec ∧ D'.forms = D.forms ∧
      D'.claimed = D.claimed ∧ D'.sideEnd = D.sideEnd :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- **The register's messages are those that `sharedPointsShape` counts**: a round of the one
sum-check sends 4 elements for 33 rounds, and the named message is that of `rHidden` with two
values of each hosted kind's tower lane where `rHidden` has four. So the game's messages
outside the two tables, with `η` alone of each accumulator's instance, are `441 + 48 a`
elements of `ℤ_q`. -/
theorem rHiddenShared_shape (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let S := rPointSetup children hK params seed circuits B T Ms lays words tags s
    let D := rHiddenShared children hK params seed circuits B T Ms lays words tags s cube ycube
    let shape := sharedPointsShape s.hosted
    (∀ V α, (D.codec V α).Msg = (Fin shape.roundElements → Fq2 Q 2)) ∧
      (∀ V, (D.batch V).n = shape.sumRounds) ∧
      D.Named = (((Fin 3 → Fin 4 → Fq2 Q 2) × (Fin 2 → Fq2 Q 2) ×
          (Fin s.hosted → Fin 2 → Fin 4 → Fq2 Q 2)) ×
        ((Fin 3 → Fq2 Q 2) × (Fin s.hosted → Fin 2 → Fq2 Q 2)) ×
        ((Fin 2 → Fin 4 → Fq2 Q 2) × (Fin s.hosted → Fin 3 → Fin 4 → Fq2 Q 2))) ∧
      shape.named = (3 * 4 + 2 + s.hosted * (2 * 4)) + (3 + s.hosted * 2) +
        (2 * 4 + s.hosted * (3 * 4)) ∧
      S.wVars = shape.mainRounds ∧ shape.accumulators = s.hosted ∧ shape.accShown = 4 ∧
      shape.elements = 441 + 48 * s.hosted :=
  ⟨fun _ _ => rfl, fun _ => rfl, rfl, by
    change 14 + 8 * s.hosted + 3 + 2 * s.hosted + 2 * 4 + 3 * 4 * s.hosted = _
    ring, rfl, rfl, rfl, (sharedPointsShape_elements s.hosted).1⟩

/-- **The verifier's parts of the register read no point.** Two views with the same statement,
depths, positions, challenges and `η`s, whatever their `α`s and `τ`s, have the same batch,
weights, forms, named values, claimed values and ends. -/
theorem rHiddenShared_blind (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2)
    (V V' : (𝐑).CompactView (rSpot tags) (Slots ℕ) (Fq2 Q 2)) (same : V.hide = V'.hide) :
    let D := rHiddenShared children hK params seed circuits B T Ms lays words tags s cube ycube
    D.batch V = D.batch V' ∧ D.weights V = D.weights V' ∧ D.forms V = D.forms V' ∧
      D.named V = D.named V' ∧ D.claimed V = D.claimed V' ∧ D.sideEnd V = D.sideEnd V' := by
  obtain ⟨batch, weights, forms, -, claimed, ends⟩ :=
    rHidden_blind children hK params seed circuits B T Ms lays words tags s cube ycube V V' same
  exact ⟨batch, weights, forms, rfl, claimed, ends⟩

/-- **The register's draws fit** with error at most `2^−119`: they have the sizes of
`rHidden`'s. -/
theorem rHiddenShared_fits (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rHiddenShared children hK params seed circuits B T Ms lays words params s cube ycube).Fits
      (1 / 2 ^ 119) :=
  DirectCloseCoin.Sided.renamed_fits (covered := fun _ msg => sharedNamed_covered msg)
    (rHidden_fits children hK params seed circuits B T Ms lays words s cube ycube)

/-- **The register's encodings lose nothing.** -/
theorem rHiddenShared_lossless (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rHiddenShared children hK params seed circuits B T Ms lays words tags s cube
      ycube).Lossless :=
  hiddenShared_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s.le

/-- **The composition on one oracle for this register.** Let `I` be a run, on any oracle `O'`,
of the state-restoration experiment of the register's game with the list of queries, with
`queries` restorations and legal positions. Any event `Fails` of the run has probability at
most `queries / 2^119` plus the probability of `Fails` together with: an accepted transcript
has the relaxed predicate on Poseidon2 at its drawn elements, is spot-checked, and declares
the word under each root on the run's queries. It is `rHidden_restores` for this register. -/
theorem rHiddenShared_restores (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) {Y : Type}
    {O' : RoK.PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4}
    (res : Y → Option (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))))
    {I : Interaction (RoK.PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) Y}
    {queries : ℕ}
    (run : Interaction.Restores O' res
      (rHiddenShared children hK params seed circuits B T Ms lays words params s cube
        ycube).withLog.game
      (rHiddenShared children hK params seed circuits B T Ms lays words params s cube
        ycube).LogLegal
      [] queries [] I)
    (Fails : List (RoK.PermQuery (RoK.Block (ZMod Q) 12 4) × RoK.Block (ZMod Q) 12 4) → Y →
      Prop) :
    Interaction.prob O' I Fails ≤ queries * (1 / 2 ^ 119) +
      Interaction.prob O' I fun tr y => (∀ b, res y = some b →
        (∀ t, b = some t →
          (𝐑).DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
              t.close.claim ∧ SpotChecked t) ∧
        ∀ t, b = some t → WordAnchored tr t) ∧ Fails tr y :=
  DirectCloseCoin.Sided.restores_le_add_on _ (fun _ _ opened => opened)
    (rHiddenShared_fits children hK params seed circuits B T Ms lays words s cube ycube)
    (fun _ => ZMod.val_injective Q)
    (fun _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x) res run Fails

/-- **The game past the first refresh with the points committed and each `D` named once**, at
`children` children. At a parameter list, a seed and five tags, take any circuits, block, side
gadgets, lane layouts and lane words, a shape of the register, and any weights `cube` of the
three cube lanes and `ycube` of the towers' cubes. The setup is `rPointSetup` and the register
is `rHiddenShared`.

* **Degree 4**: the one sum-check has degree 4 and a round's message is 4 elements of `E`.
* **The draws fit** with error `2^−119`, which is not negative.
* **Knowledge, with ideal openings.** Every strategy of the prover in the state-restoration
  experiment with `queries` restorations makes the verifier accept two tables that lack the
  relaxed predicate on Poseidon2 at the drawn elements, or the spot check against the declared
  word, with probability at most `queries / 2^119`. The event and the bound are those of
  `RDirectCloseHidden`.
* **The number.** With at most `2^64` restorations the bound is at most `2^−55`.
* **With Akita's openings.** Under DR-028's `OpeningKnowledge` for this game and that event,
  with the error `εAkita`, each prover wins with probability at most
  `queries / 2^119 + εAkita`.
* **The encodings lose nothing** (`Sided.Lossless`).
* **The run accepts a table that clears the register**, as `RDirectCloseHidden` states it.

Knowledge holds for every `cube` and `ycube`. That some weights and some table clear the
register for an honest run is not shown here. `εAkita` has no number. The count is for
interactive coins. -/
def RDirectCloseHiddenShared (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rPointSetup children hK params seed circuits B T Ms lays words params s
    let D := rHiddenShared children hK params seed circuits B T Ms lays words params s cube
      ycube
    (D.degree = 4 ∧ ∀ V α, (D.codec V α).Msg = (Fin 4 → Fq2 Q 2)) ∧
    (D.Fits (1 / 2 ^ 119) ∧ (0 : ℝ) ≤ 1 / 2 ^ 119) ∧
    (∀ (st : Strategy (Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2)))))
      (queries : ℕ),
      prob st (restore D.game queries [])
        (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
          R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists t.close.claim ∧
            SpotChecked t) ≤ queries * (1 / 2 ^ 119)) ∧
    (∀ queries : ℕ, queries ≤ 2 ^ 64 → (queries : ℝ) * (1 / 2 ^ 119) ≤ 1 / 2 ^ 55) ∧
    (∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
      OpeningKnowledge D.game winsOf
          (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
            R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
                t.close.claim ∧
              SpotChecked t) queries εAkita →
        ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita) ∧
    D.Lossless ∧
    ∀ (f : S.First) (Good : R.CloseTranscript (rSpot params) (Fq2 Q 2) → Prop),
      (∀ kind a w c, (S.opening f).first kind = some (a, w, c) →
        (R.steps kind).step.system.bundle a.claim.τ a.claim.x w = a.claim.η ∧
          ∑ n, c n * powerWeight (algebraMap (ZMod Q) RField 2) a.claim.α n = a.claim.μ) →
      (∀ (x : SpotCoins (rSpot params)) (point : Fin 21 → Fq2 Q 2), ∃ m : S.Main, ∀ batch,
        D.Clears (R.placesAt (rSpot params) x.lists) f point m batch ∧
          Good (S.transcript f point m batch)) →
      prob (ensuring fun res => ∃ t, res = some t ∧ Good t.close) D.game
        (fun res => ∃ t, res = some t ∧ Good t.close) = 1

theorem rDirectCloseHiddenShared_of (T : V1Tags) :
    RDirectCloseHiddenShared children hK params seed T := by
  intro circuits B Ms lays words s cube ycube R S D
  have hval : ∀ kind, Function.Injective (R.steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits := rHiddenShared_fits children hK params seed circuits B T Ms lays words s cube ycube
  have lossless : D.Lossless :=
    rHiddenShared_lossless children hK params seed circuits B T Ms lays words params s cube ycube
  refine ⟨⟨rfl, fun _ _ => rfl⟩, ⟨fits, by positivity⟩,
    fun st queries => D.sound (fun _ _ opened => opened) fits hval hlt st queries,
    fun queries few => ?_,
    fun Real winsOf queries εAkita akita real =>
      OpeningKnowledge.transfer akita
        (fun st => D.sound (fun _ _ opened => opened) fits hval hlt st queries) real,
    lossless, fun f Good claims honest => D.game_complete_prob lossless f Good fun x point => ?_⟩
  · have cast : (queries : ℝ) ≤ 2 ^ 64 := by exact_mod_cast few
    calc (queries : ℝ) * (1 / 2 ^ 119) ≤ 2 ^ 64 * (1 / 2 ^ 119) :=
          mul_le_mul_of_nonneg_right cast (by positivity)
      _ = 1 / 2 ^ 55 := by norm_num
  · obtain ⟨m, each⟩ := honest x point
    refine ⟨m, fun batch => ?_⟩
    have cleared : (rHidden children hK params seed circuits B T Ms lays words params s cube
        ycube).Clears (R.placesAt (rSpot params) x.lists) f point m batch := (each batch).1
    have starts : (rHidden children hK params seed circuits B T Ms lays words params s cube
        ycube).Starts (R.placesAt (rSpot params) x.lists) f point m batch :=
      hiddenRegister_starts _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ cleared claims
    exact ⟨(each batch).1, starts, (each batch).2⟩

end Scheme

/-- **The game past the first refresh with the points committed and each `D` named once, with
9 children**: `RDirectCloseHiddenShared` at the deployed words and tags. -/
def V1RDirectCloseHiddenShared : Prop :=
  AtDeployed (RDirectCloseHiddenShared 9 nine_children)

theorem v1RDirectCloseHiddenShared : V1RDirectCloseHiddenShared := fun _ _ =>
  rDirectCloseHiddenShared_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseHiddenSharedTen : Prop :=
  AtDeployed (RDirectCloseHiddenShared 10 ten_children)

theorem v1RDirectCloseHiddenSharedTen : V1RDirectCloseHiddenSharedTen := fun _ _ =>
  rDirectCloseHiddenShared_of 10 ten_children _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared.rHiddenShared_checks
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared.rHiddenShared_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared.rHiddenShared_blind
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared.rHiddenShared_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared.rHiddenShared_lossless
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared.rHiddenShared_restores
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared.rDirectCloseHiddenShared_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared.v1RDirectCloseHiddenShared
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared.v1RDirectCloseHiddenSharedTen
