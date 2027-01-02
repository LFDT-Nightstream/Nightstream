import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenMerged
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSplitOutput
import tests.V1R.TwoSlotRDirectCloseHiddenShared
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the register with committed points, each `µ` named with
its word, and three elements in the rounds past the sums' rounds

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13.
`tests/V1R/TwoSlotRDirectCloseHiddenShared.lean` has the register `rHiddenShared`. Here is
`hiddenSplit` at variant R's sizes: the same batch, sums and checks, with a named message that
holds the two coordinates of each word's value less its `µ`'s, and a one sum-check whose 7
rounds past the sums' 26 send three elements after one element that the prover names.

* `rHiddenSplit`: **the register at variant R's sizes**, on the setup `rPointSetup`.
* `rHiddenSplit_checks`: its batch, round encoding of the first rounds, sums' claimed values
  and ends are those of `rHidden`.
* `rHiddenSplit_shape`: its messages, `429 + 44 a` elements.
* `rHiddenSplit_blind`: the verifier's parts are the same at two views that differ in the
  points alone.
* `rHiddenSplit_fits`, `rHiddenSplit_restores`: its draws fit with error at most `2^−119`,
  and the step that the theorems past the game read.
* `RDirectCloseHiddenSplit`, `rDirectCloseHiddenSplit_of`: **the game**: knowledge with ideal
  openings and with Akita's, lossless encodings, and acceptance of a table that clears the
  register.
* `V1RDirectCloseHiddenSplit`, `v1RDirectCloseHiddenSplit`: the statement at the deployed
  parameters.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared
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

/-- **The register with committed points, each `D` named once, each `µ` named with its word
and three elements in the later rounds, at variant R's sizes**: `hiddenSplit` on
`rPointSetup`, at a shape, for any weights `cube` of the cube lanes and `ycube` of the towers'
cubes. -/
noncomputable def rHiddenSplit (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rPointSetup children hK params seed circuits B T Ms lays words tags s).Split :=
  hiddenSplit (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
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
    cube ycube s.le

/-- **The register's checks are those of `rHidden`**: the same lanes, values, degree, batch,
round encoding of the sums' rounds, sums' claimed values and ends. The weights and forms of
the lanes of each word and its `µ`, the named message and the encoding of the later rounds
differ. -/
theorem rHiddenSplit_checks (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let D := rHidden children hK params seed circuits B T Ms lays words tags s cube ycube
    let D' := (rHiddenSplit children hK params seed circuits B T Ms lays words tags s cube
      ycube).base
    D'.lanes = D.lanes ∧ D'.values = D.values ∧ D'.degree = D.degree ∧ D'.claims = D.claims ∧
      D'.batch = D.batch ∧ D'.codec = D.codec ∧ D'.claimed = D.claimed ∧
      D'.sideEnd = D.sideEnd ∧
      (∀ V c e i x, D'.weights V c e i x = ∑ e', muMat c e e' * D.weights V c e' i x) ∧
      ∀ V at' c e x, D'.forms V at' c e x = ∑ e', muMat c e e' * D.forms V at' c e' x :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ _ _ _ _ => rfl, fun _ _ _ _ _ => rfl⟩

/-- **The register's messages are those that `splitPointsShape` counts.** A round of the one
sum-check sends 4 elements in each of the 26 rounds of the sums and 3 elements in each of the
7 later rounds, with one element of the opening field between them (the message `recv` of
`splitSumcheck`). The named message is that of `rHiddenShared` with, for each hosted kind,
two lanes of four values and the two coordinates of the word's value less `µ`'s, where
`rHiddenShared` has three lanes of four. So the game's messages outside the two tables, with
`η` alone of each accumulator's instance, are `429 + 44 a` elements of `ℤ_q`. -/
theorem rHiddenSplit_shape (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let S := rPointSetup children hK params seed circuits B T Ms lays words tags s
    let D := rHiddenSplit children hK params seed circuits B T Ms lays words tags s cube ycube
    let shape := splitPointsShape s.hosted
    (∀ V α, (D.base.codec V α).Msg = (Fin shape.headElements → Fq2 Q 2)) ∧
      (∀ V α hint, (D.tail V α hint).Msg = (Fin shape.tailElements → Fq2 Q 2)) ∧
      (∀ V, (D.base.batch V).n = shape.headRounds + shape.tailRounds) ∧
      6 + 20 = shape.headRounds ∧
      D.base.Named = (((Fin 3 → Fin 4 → Fq2 Q 2) × (Fin 2 → Fq2 Q 2) ×
          (Fin s.hosted → Fin 2 → Fin 4 → Fq2 Q 2)) ×
        ((Fin 3 → Fq2 Q 2) × (Fin s.hosted → Fin 2 → Fq2 Q 2)) ×
        ((Fin 2 → Fin 4 → Fq2 Q 2) × (Fin s.hosted → Fin 2 → Fin 4 → Fq2 Q 2) ×
          (Fin s.hosted → Fin 2 → Fq2 Q 2))) ∧
      shape.named = (3 * 4 + 2 + s.hosted * (2 * 4)) + (3 + s.hosted * 2) +
        (2 * 4 + s.hosted * (2 * 4) + s.hosted * 2) ∧
      S.wVars = shape.mainRounds ∧ shape.accumulators = s.hosted ∧ shape.accShown = 4 ∧
      shape.elements = 429 + 44 * s.hosted :=
  ⟨fun _ _ => rfl, fun _ _ _ => rfl, fun _ => rfl, rfl, rfl, by
    change 14 + 8 * s.hosted + 3 + 2 * s.hosted + 2 * 4 + (2 * 4 + 2) * s.hosted = _
    ring, rfl, rfl, rfl, (splitPointsShape_elements s.hosted).1⟩

/-- **The verifier's parts of the register read no point.** Two views with the same statement,
depths, positions, challenges and `η`s, whatever their `α`s and `τ`s, have the same batch,
weights, forms, named values, claimed values and ends. -/
theorem rHiddenSplit_blind (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2)
    (V V' : (𝐑).CompactView (rSpot tags) (Slots ℕ) (Fq2 Q 2)) (same : V.hide = V'.hide) :
    let D := (rHiddenSplit children hK params seed circuits B T Ms lays words tags s cube
      ycube).base
    D.batch V = D.batch V' ∧ D.weights V = D.weights V' ∧ D.forms V = D.forms V' ∧
      D.named V = D.named V' ∧ D.claimed V = D.claimed V' ∧ D.sideEnd V = D.sideEnd V' := by
  obtain ⟨batch, weights, forms, -, claimed, ends⟩ :=
    rHidden_blind children hK params seed circuits B T Ms lays words tags s cube ycube V V' same
  refine ⟨batch, ?_, ?_, rfl, claimed, ends⟩
  · exact congrArg (fun (U : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → ℕ → ℕ → Fq2 Q 2) =>
      fun c e i x => ∑ e', muMat c e e' * U c e' i x) weights
  · exact congrArg (fun (U : List (Fq2 Q 2) → Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → ℕ →
      Fq2 Q 2) => fun at' c e x => ∑ e', muMat c e e' * U at' c e' x) forms

/-- **The register's draws fit** with error at most `2^−119`: they have the sizes of
`rHidden`'s. The named element between the phases is no draw, and each later round's draw has
the size of an earlier round's. -/
theorem rHiddenSplit_fits (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rHiddenSplit children hK params seed circuits B T Ms lays words params s cube
      ycube).base.Fits (1 / 2 ^ 119) :=
  have fits := rHiddenShared_fits children hK params seed circuits B T Ms lays words s cube ycube
  ⟨fits.shell, fits.mix, fits.shared, fits.main⟩

/-- **The register's encodings lose nothing.** -/
theorem rHiddenSplit_lossless (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rHiddenSplit children hK params seed circuits B T Ms lays words tags s cube
      ycube).Lossless :=
  hiddenSplit_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s.le

/-- **The composition on one oracle for this register.** Let `I` be a run, on any oracle `O'`,
of the state-restoration experiment of the register's game with the list of queries, with
`queries` restorations and legal positions. Any event `Fails` of the run has probability at
most `queries / 2^119` plus the probability of `Fails` together with: an accepted transcript
has the relaxed predicate on Poseidon2 at its drawn elements, is spot-checked, and declares
the word under each root on the run's queries. It is `rHidden_restores` for this register. -/
theorem rHiddenSplit_restores (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) {Y : Type}
    {O' : RoK.PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4}
    (res : Y → Option (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))))
    {I : Interaction (RoK.PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) Y}
    {queries : ℕ}
    (run : Interaction.Restores O' res
      (rHiddenSplit children hK params seed circuits B T Ms lays words params s cube
        ycube).withLog.game
      (rHiddenSplit children hK params seed circuits B T Ms lays words params s cube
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
  DirectCloseCoin.Split.restores_le_add_on _ (fun _ _ opened => opened)
    (rHiddenSplit_fits children hK params seed circuits B T Ms lays words s cube ycube)
    (fun _ => ZMod.val_injective Q)
    (fun _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x) res run Fails

/-- **The game past the first refresh with the points committed, each `D` named once, each
`µ` named with its word and three elements in the later rounds**, at `children` children. At a
parameter list, a seed and five tags, take any circuits, block, side gadgets, lane layouts and
lane words, a shape of the register, and any weights `cube` of the three cube lanes and
`ycube` of the towers' cubes. The setup is `rPointSetup` and the register is `rHiddenSplit`.

* **Degree 4**: the one sum-check has degree 4. A round's message is 4 elements of `E` in the
  26 rounds of the sums and 3 elements in the 7 later rounds.
* **The draws fit** with error `2^−119`, which is not negative.
* **Knowledge, with ideal openings.** Every strategy of the prover in the state-restoration
  experiment with `queries` restorations makes the verifier accept two tables that lack the
  relaxed predicate on Poseidon2 at the drawn elements, or the spot check against the declared
  word, with probability at most `queries / 2^119`. The event and the bound are those of
  `RDirectCloseHidden` and `RDirectCloseHiddenShared`.
* **The number.** With at most `2^64` restorations the bound is at most `2^−55`.
* **With Akita's openings.** Under DR-028's `OpeningKnowledge` for this game and that event,
  with the error `εAkita`, each prover wins with probability at most
  `queries / 2^119 + εAkita`.
* **The encodings lose nothing** (`Split.Lossless`).
* **The run accepts a table that clears the register**, as `RDirectCloseHidden` states it.

Knowledge holds for every `cube` and `ycube`. That some weights and some table clear the
register for an honest run is not shown here. `εAkita` has no number. The count is for
interactive coins. -/
def RDirectCloseHiddenSplit (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rPointSetup children hK params seed circuits B T Ms lays words params s
    let D := rHiddenSplit children hK params seed circuits B T Ms lays words params s cube
      ycube
    (D.base.degree = 4 ∧ (∀ V α, (D.base.codec V α).Msg = (Fin 4 → Fq2 Q 2)) ∧
      ∀ V α hint, (D.tail V α hint).Msg = (Fin 3 → Fq2 Q 2)) ∧
    (D.base.Fits (1 / 2 ^ 119) ∧ (0 : ℝ) ≤ 1 / 2 ^ 119) ∧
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
        D.base.Clears (R.placesAt (rSpot params) x.lists) f point m batch ∧
          Good (S.transcript f point m batch)) →
      prob (ensuring fun res => ∃ t, res = some t ∧ Good t.close) D.game
        (fun res => ∃ t, res = some t ∧ Good t.close) = 1

theorem rDirectCloseHiddenSplit_of (T : V1Tags) :
    RDirectCloseHiddenSplit children hK params seed T := by
  intro circuits B Ms lays words s cube ycube R S D
  have hval : ∀ kind, Function.Injective (R.steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits := rHiddenSplit_fits children hK params seed circuits B T Ms lays words s cube ycube
  have lossless : D.Lossless :=
    rHiddenSplit_lossless children hK params seed circuits B T Ms lays words params s cube ycube
  refine ⟨⟨rfl, fun _ _ => rfl, fun _ _ _ => rfl⟩, ⟨fits, by positivity⟩,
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
        ycube).Clears (R.placesAt (rSpot params) x.lists) f point m batch :=
      (hiddenMerged_clears _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s.le _ f point m
        batch).mp (each batch).1
    have starts : (rHidden children hK params seed circuits B T Ms lays words params s cube
        ycube).Starts (R.placesAt (rSpot params) x.lists) f point m batch :=
      hiddenRegister_starts _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ cleared claims
    exact ⟨(each batch).1, starts, (each batch).2⟩

end Scheme

/-- **The game past the first refresh with the points committed, each `µ` named with its word
and three elements in the later rounds, with 9 children**: `RDirectCloseHiddenSplit` at the
deployed words and tags. -/
def V1RDirectCloseHiddenSplit : Prop :=
  AtDeployed (RDirectCloseHiddenSplit 9 nine_children)

theorem v1RDirectCloseHiddenSplit : V1RDirectCloseHiddenSplit := fun _ _ =>
  rDirectCloseHiddenSplit_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseHiddenSplitTen : Prop :=
  AtDeployed (RDirectCloseHiddenSplit 10 ten_children)

theorem v1RDirectCloseHiddenSplitTen : V1RDirectCloseHiddenSplitTen := fun _ _ =>
  rDirectCloseHiddenSplit_of 10 ten_children _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit.rHiddenSplit_checks
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit.rHiddenSplit_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit.rHiddenSplit_blind
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit.rHiddenSplit_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit.rHiddenSplit_lossless
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit.rHiddenSplit_restores
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit.rDirectCloseHiddenSplit_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit.v1RDirectCloseHiddenSplit
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit.v1RDirectCloseHiddenSplitTen
