import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenComplete
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSidedLogged
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClosePastRefreshOutput
import tests.V1R.TwoSlotRDirectCloseAccCubed
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the register that keeps the accumulators' points committed

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 11.
`tests/V1R/TwoSlotRDirectCloseAccCubed.lean` has the register of degree 4 that shows each
accumulator's points `α` and `τ`. Here is `hiddenRegister` at variant R's sizes: the points are
cells of the packed table after the closing lane's input columns, and the verifier reads `η`
alone of an accumulator's instance.

* `rHiddenSizes`, `rTreeSizes`: the layout's sizes: the 408 point cells after the lane's 57,768
  input columns, and the eight trees of depth 13 from cell `148 · 2^21`, `2^19` cells.
* `rHidden_cells`: the cells that the register adds, 524,696, end at cell 310,902,784.
* `rPointSetup`, `rHidden`: **the setup and the register at variant R's sizes.**
* `rHidden_sizes`, `rHidden_shape`: its sizes and its messages, `441 + 52 a` elements.
* `rHidden_blind`: the verifier's parts of the register are the same at two views that differ
  in the points alone.
* `rHidden_fits`: its draws fit with error at most `2^−119`.
* `rHidden_restores`: **the step that the theorems past the game read**, for this register: a
  run with legal positions of its game with the list of queries ends, up to
  `queries / 2^119`, in a transcript with the relaxed predicate, the spot check and the
  anchored word, the event of `DirectCloseCoin.restores_le_add_on`.
* `RDirectCloseHidden`, `rDirectCloseHidden_of`: **the game past the first refresh with the
  points committed**: knowledge with ideal openings and with Akita's, lossless encodings, and
  acceptance of a table that clears the register.
* `V1RDirectCloseHidden`, `v1RDirectCloseHidden`: the statement at the deployed parameters.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseHidden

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
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The cells that the register adds to the main table at variant R's sizes.** The 408
cells of the two kinds' points are cells 57,768 to 58,175. The first table ends below cell
`148 · 2^21`, where the eight trees' `2^19` cells start, and the trees end at cell 310,902,784,
below `2^29`. The register adds 524,696 cells, 262,348 for each kind. -/
theorem rHidden_cells :
    57768 + 2 * pointBlock (6 + 20) 25 = 58176 ∧
      131 * 2 ^ 21 + firstWidth 21 2 ≤ 148 * 2 ^ 21 ∧
      148 * 2 ^ 21 + 4 * (8 * 2 ^ (max 13 13 + 1)) = 310902784 ∧ 310902784 ≤ 2 ^ 29 ∧
      2 * pointBlock (6 + 20) 25 + 4 * (8 * 2 ^ (max 13 13 + 1)) = 524696 ∧
      524696 = 2 * 262348 := by
  refine ⟨by norm_num [pointBlock], by norm_num [firstWidth], by norm_num, by norm_num,
    by norm_num [pointBlock], by norm_num⟩

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **The sizes of the layout with the points' cells at variant R's parameters**: the 408
cells of the two kinds' points follow the closing lane's 57,768 input columns, below the first
table at `131 · 2^21`, and the lane's 866,946 rows with the 348 added rows are below `2^33`. -/
theorem rHiddenSizes (s : AccShape) :
    HiddenSizes (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
      (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos 64 134
      (rAcc_arity_pos T) (rAcc_arity_two T) s.hosted 29 (131 * 2 ^ 21) (2 ^ 20) (2 ^ 21) 7 := by
  have hosted := s.le
  have width : closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134 = 57768 :=
    closeInputWidth_r 2 _ rfl rfl rfl
  refine ⟨?_, ?_, by norm_num, ?_, by norm_num, by norm_num, fun P => ?_, by norm_num, le_rfl,
    cap_lt, by change 4 ≤ 64; norm_num⟩
  · change closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134 +
      2 * pointBlock (6 + 20) 25 ≤ _
    rw [width]
    norm_num [pointBlock]
  · change closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134 +
      2 * pointBlock (6 + 20) 25 ≤ _
    rw [width]
    norm_num [pointBlock]
  · unfold firstWidth
    omega
  · rw [hiddenRows_length]
    change closeLaneHeight (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 134 + 11 +
      (2 * 134 + 2 * (4 + 36)) ≤ _
    rw [(closeLane_r_134 _ rfl rfl rfl).2.1]
    norm_num

/-- **The sizes of the points' trees at variant R's parameters**: a point of 26 coordinates
in two halves of 13, eight trees of `2^14` nodes of four cells each from cell `148 · 2^21`,
which are `2^19` cells inside the `2^29`. -/
theorem rTreeSizes : TreeSizes (6 + 20) 25 29 7 13 13 (148 * 2 ^ 21) :=
  ⟨rfl, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num⟩

/-- **The setup with the points' cells at variant R's sizes**, at a shape, on Poseidon2:
`pointSetup` with the generator `2`, 64 places and 134 openings a kind, and a main table of
`2^29` cells. -/
noncomputable def rPointSetup (s : AccShape) :
    (𝐑).DirectCloseCoin (rSpot tags) (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2)
      (AccPathsBound (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
        (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos (rSpot tags)) :=
  pointSetup (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
    (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
    (Ds := rSpot tags) (hq := rSpot_queries tags)
    (rAccSizes children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2

/-- **The register that keeps the points committed, at variant R's sizes**, for a run past
its first refresh: `hiddenRegister` on `rPointSetup`, at a shape, for any weights `cube` of the
cube lanes and `ycube` of the towers' cubes. -/
noncomputable def rHidden (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rPointSetup children hK params seed circuits B T Ms lays words tags s).Sided :=
  hiddenRegister (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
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

/-- **The register's sizes**: degree 4, twenty-one lanes of four named values, four side
claims over two coordinates, and at every view a batch of seventeen members with 33 rounds and
rows of degree at most 4. -/
theorem rHidden_sizes (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let S := rPointSetup children hK params seed circuits B T Ms lays words tags s
    let D := rHidden children hK params seed circuits B T Ms lays words tags s cube ycube
    D.degree = 4 ∧ D.lanes = 21 ∧ D.values = 4 ∧ D.claims = 4 ∧ S.coords = 2 ∧ S.wVars = 29 ∧
      ∀ V, (D.batch V).n = 33 ∧ (D.batch V).members = 17 ∧ (D.batch V).d = 4 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, fun _ => ⟨rfl, rfl, rfl⟩⟩

/-- **The register's messages are those that `hiddenPointsShape` counts**: a round of the one
sum-check sends 4 elements for 33 rounds, and the named message is the register's with shown
points, the two tie lanes' four values and each hosted kind's three leaf lanes' four. So the
game's messages outside the two tables, with `η` alone of each accumulator's instance, are
`441 + 52 a` elements of `ℤ_q`. -/
theorem rHidden_shape (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let S := rPointSetup children hK params seed circuits B T Ms lays words tags s
    let D := rHidden children hK params seed circuits B T Ms lays words tags s cube ycube
    let shape := hiddenPointsShape s.hosted
    (∀ V α, (D.codec V α).Msg = (Fin shape.roundElements → Fq2 Q 2)) ∧
      (∀ V, (D.batch V).n = shape.sumRounds) ∧
      D.Named = (((Fin 3 → Fin 4 → Fq2 Q 2) × (Fin 2 → Fq2 Q 2) ×
          (Fin s.hosted → Fin 2 → Fin 4 → Fq2 Q 2)) ×
        ((Fin 3 → Fq2 Q 2) × (Fin s.hosted → Fin 4 → Fq2 Q 2)) ×
        ((Fin 2 → Fin 4 → Fq2 Q 2) × (Fin s.hosted → Fin 3 → Fin 4 → Fq2 Q 2))) ∧
      shape.named = (3 * 4 + 2 + s.hosted * (2 * 4)) + (3 + s.hosted * 4) +
        (2 * 4 + s.hosted * (3 * 4)) ∧
      S.wVars = shape.mainRounds ∧ shape.accumulators = s.hosted ∧ shape.accShown = 4 ∧
      shape.elements = 441 + 52 * s.hosted :=
  ⟨fun _ _ => rfl, fun _ => rfl, rfl, by
    change 17 + 12 * s.hosted + 2 * 4 + 3 * 4 * s.hosted = _
    ring, rfl, rfl, rfl, (hiddenPointsShape_elements s.hosted).1⟩

/-- **The verifier's parts of the register read no point.** Two views with the same statement,
depths, positions, challenges and `η`s, whatever their `α`s and `τ`s, have the same batch,
weights, forms, named values, claimed values and ends. -/
theorem rHidden_blind (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2)
    (V V' : (𝐑).CompactView (rSpot tags) (Slots ℕ) (Fq2 Q 2)) (same : V.hide = V'.hide) :
    let D := rHidden children hK params seed circuits B T Ms lays words tags s cube ycube
    D.batch V = D.batch V' ∧ D.weights V = D.weights V' ∧ D.forms V = D.forms V' ∧
      D.named V = D.named V' ∧ D.claimed V = D.claimed V' ∧ D.sideEnd V = D.sideEnd V' :=
  hiddenRegister_blind _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ same

/-- **The register's draws fit** with error at most `2^−119`: the mixing draw has 8 coordinate
claims, a draw of the one sum-check 33 rounds, degree 4 and 17 members, and the main draw 21
lanes of 4 values. -/
theorem rHidden_fits (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rHidden children hK params seed circuits B T Ms lays words params s cube ycube).Fits
      (1 / 2 ^ 119) :=
  DirectCloseCoin.Sided.Fits.of_sizes _ three_hundred_le
    (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words params)
    (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num) (by change 4 * 2 ≤ 300; norm_num)
    (fun _ => by change 6 + 20 + 7 + 4 + 17 ≤ 300; norm_num)
    (by change 21 + 4 + 2 ≤ 300; norm_num)

/-- **The composition on one oracle for the register with the points committed.** Let `I` be
a run, on any oracle `O'`, of the state-restoration experiment of the register's game with the
list of queries, with `queries` restorations and legal positions. Any event `Fails` of the run
has probability at most `queries / 2^119` plus the probability of `Fails` together with: an
accepted transcript has the relaxed predicate on Poseidon2 at its drawn elements, is
spot-checked, and declares the word under each root on the run's queries. It is
`DirectCloseCoin.restores_le_add_on` with this register's game in place of the setup's. -/
theorem rHidden_restores (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) {Y : Type}
    {O' : RoK.PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4}
    (res : Y → Option (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))))
    {I : Interaction (RoK.PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) Y}
    {queries : ℕ}
    (run : Interaction.Restores O' res
      (rHidden children hK params seed circuits B T Ms lays words params s cube ycube).withLog.game
      (rHidden children hK params seed circuits B T Ms lays words params s cube ycube).LogLegal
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
    (rHidden_fits children hK params seed circuits B T Ms lays words s cube ycube)
    (fun _ => ZMod.val_injective Q)
    (fun _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x) res run Fails

/-- **The game past the first refresh with the accumulators' points committed**, at `children`
children. At a parameter list, a seed and five tags, take any circuits, block, side gadgets,
lane layouts and lane words, a shape of the register, and any weights `cube` of the three cube
lanes and `ycube` of the towers' cubes. The setup is `rPointSetup` and the register is
`rHidden`: nothing here is conditional on a setup.

* **Degree 4**: the one sum-check has degree 4 and a round's message is 4 elements of `E`.
* **The draws fit** with error `2^−119`, which is not negative.
* **Knowledge, with ideal openings.** Every strategy of the prover in the state-restoration
  experiment with `queries` restorations makes the verifier accept two tables that lack the
  relaxed predicate on Poseidon2 at the drawn elements, or the spot check against the declared
  word, with probability at most `queries / 2^119`. The event is word for word that of
  `RDirectCloseAccSetup` and `RDirectCloseAccCubed`, at the claim that names each accumulator's
  whole instance, its points among them.
* **The number.** With at most `2^64` restorations the bound is at most `2^−55`.
* **With Akita's openings.** Under DR-028's `OpeningKnowledge` for this game and that event,
  with the error `εAkita`, each prover wins with probability at most
  `queries / 2^119 + εAkita`.
* **The encodings lose nothing** (`Sided.Lossless`).
* **The run accepts a table that clears the register.** A prover with a first message whose
  accumulators' bundled claims hold and whose words extend to `µ` at `α`, and, at each draw, a
  main message whose table clears the register's batch at every batching challenge, is accepted
  with probability 1, and the accepted two tables have any property `Good` that those messages'
  two tables have.

Knowledge holds for every `cube` and `ycube`. That some weights and some table clear the
register for an honest run is not shown here: the batch has the cube members, the tower
members and the tie members of the points' trees, and a clearing table holds their cells.
`εAkita` has no number. The count is for interactive coins. The first message is fixed before
the coins are drawn, as in `RDirectCloseAccCubed`: the points are part of it and the verifier's
checks read none of them (`rHidden_blind`). -/
def RDirectCloseHidden (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rPointSetup children hK params seed circuits B T Ms lays words params s
    let D := rHidden children hK params seed circuits B T Ms lays words params s cube ycube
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

theorem rDirectCloseHidden_of (T : V1Tags) :
    RDirectCloseHidden children hK params seed T := by
  intro circuits B Ms lays words s cube ycube R S D
  have hval : ∀ kind, Function.Injective (R.steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits := rHidden_fits children hK params seed circuits B T Ms lays words s cube ycube
  have lossless : D.Lossless :=
    hiddenRegister_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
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
    exact ⟨m, fun batch => ⟨(each batch).1,
      hiddenRegister_starts _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
        (each batch).1 claims, (each batch).2⟩⟩

end Scheme

/-- **The game past the first refresh with the points committed, with 9 children**:
`RDirectCloseHidden` at the deployed words and tags. -/
def V1RDirectCloseHidden : Prop :=
  AtDeployed (RDirectCloseHidden 9 nine_children)

theorem v1RDirectCloseHidden : V1RDirectCloseHidden := fun _ _ =>
  rDirectCloseHidden_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseHiddenTen : Prop :=
  AtDeployed (RDirectCloseHidden 10 ten_children)

theorem v1RDirectCloseHiddenTen : V1RDirectCloseHiddenTen := fun _ _ =>
  rDirectCloseHidden_of 10 ten_children _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseHidden

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.rHidden_cells
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.rHiddenSizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.rTreeSizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.rHidden_sizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.rHidden_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.rHidden_blind
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.rHidden_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.rHidden_restores
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.rDirectCloseHidden_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.v1RDirectCloseHidden
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHidden.v1RDirectCloseHiddenTen
