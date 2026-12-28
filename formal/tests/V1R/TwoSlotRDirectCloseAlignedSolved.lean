import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSolvedMoved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseAlignedOutput
import tests.V1R.TwoSlotRDirectCloseAlignedShared
import tests.V1R.TwoSlotRDirectCloseHiddenSolved
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the register with every reduction of its message, on an
aligned map

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 16.
`tests/V1R/TwoSlotRDirectCloseHiddenSolved.lean` has `rHiddenSolved`, the register with
committed points whose message has every reduction of section 13, on the cell map of section
14. `tests/V1R/TwoSlotRDirectCloseAligned.lean` has the setup `rAlignedSetup`, whose cells
committed before the challenges are in aligned blocks. Here is one register with both:
`hiddenSolved` at the bases of an aligned map, on `rAlignedSetup` (`Solved.moved`).

* `rAlignedSolved`: **the register.**
* `rAlignedSolved_checks`: the values that its message leaves out, and its batch, weights and
  forms from those of `rAlignedShared`.
* `rAlignedSolved_shape`: **its messages are those that `solvedPointsShape` counts**,
  `429 + 36 a` elements, and its message of values is a type of `|E|^(25 + 16 a)` elements.
* `rAlignedSolved_wire`: the output outside Akita's part fits `alignedWireBytes` bytes.
* `rAlignedSolved_blind`: the verifier's parts are the same at two views that differ in the
  points alone.
* `rAlignedSolved_fits`, `rAlignedSolved_lossless`, `rAlignedSolved_restores`: its draws fit
  with error at most `2^−119`, its encodings lose nothing, and the step that the theorems past
  the game read.
* `RAlignedSolvedAt`, `rAlignedSolvedAt_of`: **the game on one map**: knowledge with ideal
  openings and with Akita's, with the event and the bound of `RDirectCloseHiddenSolved`,
  lossless encodings, and acceptance of a table that clears the register.
* `V1RDirectCloseAlignedSolved`, `v1RDirectCloseAlignedSolved`,
  `V1RDirectCloseAlignedSolvedTen`, `v1RDirectCloseAlignedSolvedTen`: the statement at the
  deployed parameters on each of the three maps.

That the game accepts the honest prover with no table among the hypotheses is in
`tests/V1R/TwoSlotRDirectCloseAlignedSolvedHonest.lean`. The two committed tables that the
game's main sum-check reads on each map, and the output as a function of a play's messages,
are in `tests/V1R/TwoSlotRDirectCloseAlignedGroups.lean` (section 18).
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSolved
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The output of the register outside Akita's part fits its bytes**, with `a` accumulators
and `tables` committed tables. The game's messages outside the tables, as the type
`SplitOutside` at the shape `solvedPointsShape a` that `rAlignedSolved_shape` ties to the
register's message types, number `q^(429 + 36 a)`. With the frame's items they number at most
`256 ^ alignedWireBytes`, which is `(429 + 36 a) · 8 + 21 + 16 · tables` bytes. -/
theorem rAlignedSolved_wire (a tables : ℕ) :
    Fintype.card (SplitOutside (ZMod Q) (Fq2 Q 2) (solvedPointsShape a)) =
        Q ^ (429 + 36 * a) ∧
      Fintype.card (AlignedWire (ZMod Q) (Fq2 Q 2) (solvedPointsShape a) tables) ≤
        256 ^ alignedWireBytes (solvedPointsShape a) tables ∧
      alignedWireBytes (solvedPointsShape a) tables =
        (429 + 36 * a) * 8 + (21 + 16 * tables) := by
  have field : Fintype.card (Fq2 Q 2) = Fintype.card (ZMod Q) ^ 2 :=
    (Fq2.card _ _).trans (congrArg (fun x => x ^ 2) card_v1Field.symm)
  refine ⟨?_, AlignedWire.card_le _ tables field (card_v1Field.trans_le (by decide)), ?_⟩
  · rw [SplitOutside.card _ field, card_v1Field, (solvedPointsShape_elements a).1]
  · rw [alignedWireBytes, (solvedPointsShape_elements a).1]
    omega

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T
set_option quotPrecheck false in
local notation "𝐖" => closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134

/-- **The register with every reduction of its message, on an aligned map**: `hiddenSolved` at
the map's bases on the moved setup, for any weights `cube` of the cube lanes and `ycube` of
the towers' cubes. -/
noncomputable def rAlignedSolved (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).Solved :=
  (hiddenSolved 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags)
    (hq := rSpot_queries tags)
    (rAlignedAccSizes children hK params seed circuits B T Ms lays words s bases)
    (rAlignedHiddenSizes children hK params seed circuits B T Ms lays words s bases)
    (rAlignedTreeSizes bases)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    cube ycube s.le).moved _ _

/-- **The register's checks are those of `rAlignedShared` with each `µ` named with its word.**
Its message leaves out the first two values of each lane of the leaf tables of `τ` and of each
lane of a word and its `µ` (`leafFree`), and no last two values, and the main sum-check takes
their combination at one of them. Its batch is that of `rAlignedShared`, the register of
section 15 on the same setup, and its weights and forms are that register's combined by
`muMat`, as those of `rHiddenSolved` are `rHiddenShared`'s. -/
theorem rAlignedSolved_checks (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let D := rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
      ycube
    let D₀ := rAlignedShared children hK params seed circuits B T Ms lays words tags s bases cube
      ycube
    D.free = leafFree ∧ D.pivot = (leafLane .light 2, Fin.castAdd 2 0) ∧
      (∀ (kind : CircuitKind) (e : Fin 2),
        leafFree (leafLane kind 0) (Fin.castAdd 2 e) = true) ∧
      (∀ (kind : CircuitKind) (e : Fin 2),
        leafFree (leafLane kind 2) (Fin.castAdd 2 e) = true) ∧
      (∀ (c : Fin (8 + (3 + 2) + (2 + (3 + 3)))) (e : Fin 2),
        leafFree c (Fin.natAdd 2 e) = false) ∧
      D.split.base.batch = D₀.batch ∧
      D.split.base.weights = (fun V c e i x => ∑ e', muMat c e e' * D₀.weights V c e' i x) ∧
      D.split.base.forms = fun V point c e x => ∑ e', muMat c e e' * D₀.forms V point c e' x :=
  ⟨rfl, rfl, leafFree_tau, leafFree_word, leafFree_last, rfl, rfl, rfl⟩

/-- **The register's messages are those that `solvedPointsShape` counts.** The rounds'
messages are 4 elements of `E` in the 26 rounds of the sums and 3 in the 7 later rounds, the
message of values is `SolvedNamed`, a type of `|E|^(25 + 16 a)` elements, and the main
sum-check has 29 rounds. So the game's messages outside the two tables, with `η` alone of each
accumulator's instance, are `429 + 36 a` elements of `ℤ_q`: those of `rHiddenSolved`. -/
theorem rAlignedSolved_shape (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let S := rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases
    let D := rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
      ycube
    let shape := solvedPointsShape s.hosted
    (∀ V α, (D.split.base.codec V α).Msg = (Fin shape.headElements → Fq2 Q 2)) ∧
      (∀ V α hint, (D.split.tail V α hint).Msg = (Fin shape.tailElements → Fq2 Q 2)) ∧
      (∀ V, (D.split.base.batch V).n = shape.headRounds + shape.tailRounds) ∧
      6 + 20 = shape.headRounds ∧
      D.Sent = SolvedNamed 2 s.hosted ∧
      D.Sent = (rHiddenSolved children hK params seed circuits B T Ms lays words tags s cube
        ycube).Sent ∧
      Fintype.card (SolvedNamed 2 s.hosted) = Fintype.card (Fq2 Q 2) ^ shape.named ∧
      shape.named = 25 + 16 * s.hosted ∧
      S.wVars = shape.mainRounds ∧ shape.accumulators = s.hosted ∧ shape.accShown = 4 ∧
      shape.elements = 429 + 36 * s.hosted :=
  ⟨fun _ _ => rfl, fun _ _ _ => rfl, fun _ => rfl, rfl, rfl, rfl,
    (solvedNamed_card s.hosted).trans (congrArg _ (solvedPointsShape_named s.hosted).symm),
    solvedPointsShape_named s.hosted, rfl, rfl, rfl, (solvedPointsShape_elements s.hosted).1⟩

/-- **The verifier's parts of the register read no point.** Two views with the same statement,
depths, positions, challenges and `η`s, whatever their `α`s and `τ`s, have the same batch,
weights, forms, sent values, claimed values and ends. -/
theorem rAlignedSolved_blind (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2)
    (V V' : (𝐑).CompactView (rSpot tags) (Slots ℕ) (Fq2 Q 2)) (same : V.hide = V'.hide) :
    let D := rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
      ycube
    D.split.base.batch V = D.split.base.batch V' ∧
      D.split.base.weights V = D.split.base.weights V' ∧
      D.split.base.forms V = D.split.base.forms V' ∧ D.sent V = D.sent V' ∧
      D.split.base.claimed V = D.split.base.claimed V' ∧
      D.split.base.sideEnd V = D.split.base.sideEnd V' := by
  obtain ⟨batch, weights, forms, -, claimed, ends⟩ :=
    hiddenRegister_blind 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags)
      (hq := rSpot_queries tags)
      (rAlignedAccSizes children hK params seed circuits B T Ms lays words s bases)
      (rAlignedHiddenSizes children hK params seed circuits B T Ms lays words s bases)
      (rAlignedTreeSizes bases)
      rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
      (fun _ => rfl)
      (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
      (algebraMap (ZMod Q) RField 2)
      (rCompactField children hK params seed T circuits B Ms lays words).1
      (rCompactField children hK params seed T circuits B Ms lays words).2.2
      (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
      cube ycube V V' same
  refine ⟨batch, ?_, ?_, rfl, claimed, ends⟩
  · exact congrArg (fun (U : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → ℕ → ℕ →
      Fq2 Q 2) => fun c e i x => ∑ e', muMat c e e' * U c e' i
        (swapCells (𝐖) (fbase + firstWidth 21 s.hosted) (2 * pointWidth (6 + 20) 25) x)) weights
  · exact congrArg (fun (U : List (Fq2 Q 2) → Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 →
      ℕ → Fq2 Q 2) => fun at' c e x => ∑ e', muMat c e e' * U at' c e'
        (swapCells (𝐖) (fbase + firstWidth 21 s.hosted) (2 * pointWidth (6 + 20) 25) x)) forms

/-- **The register's draws fit** with error at most `2^−119`: they have the sizes of
`rAlignedShared`'s, which are those of `rHidden`'s. -/
theorem rAlignedSolved_fits (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSolved children hK params seed circuits B T Ms lays words params s bases cube
      ycube).split.base.Fits (1 / 2 ^ 119) :=
  have fits := rAlignedShared_fits children hK params seed circuits B T Ms lays words s bases
    cube ycube
  ⟨fits.shell, fits.mix, fits.shared, fits.main⟩

/-- **The register's encodings lose nothing.** -/
theorem rAlignedSolved_lossless (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
      ycube).Lossless :=
  DirectCloseCoin.Solved.moved_lossless
    (hiddenSolved_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s.le)

/-- **The composition on one oracle for this register**: the statement of
`rHiddenSolved_restores` on an aligned map, with the same event and the same number. -/
theorem rAlignedSolved_restores (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) {Y : Type}
    {O' : RoK.PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4}
    (res : Y → Option (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))))
    {I : Interaction (RoK.PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) Y}
    {queries : ℕ}
    (run : Interaction.Restores O' res
      (rAlignedSolved children hK params seed circuits B T Ms lays words params s bases cube
        ycube).withLog.game
      (rAlignedSolved children hK params seed circuits B T Ms lays words params s bases cube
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
  DirectCloseCoin.Solved.restores_le_add_on _ (fun _ _ opened => opened)
    (rAlignedSolved_fits children hK params seed circuits B T Ms lays words s bases cube ycube)
    (fun _ => ZMod.val_injective Q)
    (fun _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x) res run Fails

/-- **The game of the register with every reduction of its message, on one aligned map**, at
`children` children: the map's bases `fbase` and `tbase` for the shapes that `hosts` allows.
At a parameter list, a seed and five tags, take any circuits, block, side gadgets, lane
layouts and lane words, a shape of the register that the map allows, and any weights `cube` of
the three cube lanes and `ycube` of the towers' cubes. The setup is `rAlignedSetup` and the
register is `rAlignedSolved`.

* **Degree 4**: the one sum-check has degree 4. A round's message is 4 elements of `E` in the
  26 rounds of the sums and 3 elements in the 7 later rounds.
* **The draws fit** with error `2^−119`, which is not negative.
* **Knowledge, with ideal openings.** Every strategy of the prover in the state-restoration
  experiment with `queries` restorations makes the verifier accept two tables that lack the
  relaxed predicate on Poseidon2 at the drawn elements, or the spot check against the declared
  word, with probability at most `queries / 2^119`. The event and the bound are those of
  `RDirectCloseHiddenSolved`.
* **The number.** With at most `2^64` restorations the bound is at most `2^−55`.
* **With Akita's openings.** Under DR-028's `OpeningKnowledge` for this game and that event,
  with the error `εAkita`, each prover wins with probability at most
  `queries / 2^119 + εAkita`.
* **The encodings lose nothing** (`Solved.Lossless`).
* **The run accepts a table that clears the register**, as `RDirectCloseHiddenSolved` states
  it.

Knowledge holds for every `cube` and `ycube`. `OpeningKnowledge` is a hypothesis about this
game and is not discharged, and `εAkita` has no number. The count is for interactive coins.
The game's main sum-check is over the two committed tables of the register
(`DirectCloseCoin.Groups`, `pairMainGame`): the main message's table is any table, and what it
holds at the first message's cells has no weight. The commitments and the opening argument are
not part of this statement. -/
def RAlignedSolvedAt (fbase tbase : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (children : ℕ)
    (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape) (host : hosts s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rAlignedSetup children hK params seed circuits B T Ms lays words params s
      (bases s host)
    let D := rAlignedSolved children hK params seed circuits B T Ms lays words params s
      (bases s host) cube ycube
    (D.split.base.degree = 4 ∧ (∀ V α, (D.split.base.codec V α).Msg = (Fin 4 → Fq2 Q 2)) ∧
      ∀ V α hint, (D.split.tail V α hint).Msg = (Fin 3 → Fq2 Q 2)) ∧
    (D.split.base.Fits (1 / 2 ^ 119) ∧ (0 : ℝ) ≤ 1 / 2 ^ 119) ∧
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
        D.split.base.Clears (R.placesAt (rSpot params) x.lists) f point m batch ∧
          Good (S.transcript f point m batch)) →
      prob (ensuring fun res => ∃ t, res = some t ∧ Good t.close) D.game
        (fun res => ∃ t, res = some t ∧ Good t.close) = 1

theorem rAlignedSolvedAt_of (fbase tbase : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (T : V1Tags) :
    RAlignedSolvedAt fbase tbase hosts bases children hK params seed T := by
  intro circuits B Ms lays words s host cube ycube R S D
  have hval : ∀ kind, Function.Injective (R.steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits := rAlignedSolved_fits children hK params seed circuits B T Ms lays words s
    (bases s host) cube ycube
  have lossless : D.Lossless :=
    rAlignedSolved_lossless children hK params seed circuits B T Ms lays words params s
      (bases s host) cube ycube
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
    have cleared := (hiddenSolved_clears _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s.le _ f
      point m batch).mp (DirectCloseCoin.Sided.moved_cleared (each batch).1)
    exact ⟨(each batch).1,
      hiddenRegister_starts _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ cleared
        claims,
      (each batch).2⟩

end Scheme

/-- **The game of the register with every reduction of its message on each aligned map, with 9
children**: `RAlignedSolvedAt` at the deployed words and tags,

* on the map with one aligned block of `2^26` cells from `160 · 2^21`, at every shape;
* on the map with two aligned blocks of `2^25` cells from `144 · 2^21`, at every shape;
* on the map with one aligned block of `2^25` cells from `144 · 2^21`, at a shape with one
  accumulator. -/
def V1RDirectCloseAlignedSolved : Prop :=
  AtDeployed (RAlignedSolvedAt (160 * 2 ^ 21) (192 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothBlockBases s) 9 nine_children) ∧
    AtDeployed (RAlignedSolvedAt (144 * 2 ^ 21) (176 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothTablesBases s) 9 nine_children) ∧
    AtDeployed (RAlignedSolvedAt (144 * 2 ^ 21) (160 * 2 ^ 21) (fun s => s.hosted ≤ 1)
      oneBlockBases 9 nine_children)

theorem v1RDirectCloseAlignedSolved : V1RDirectCloseAlignedSolved :=
  ⟨fun _ _ => rAlignedSolvedAt_of 9 nine_children _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedAt_of 9 nine_children _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedAt_of 9 nine_children _ _ _ _ _ _ _⟩

/-- **The same with 10 children.** -/
def V1RDirectCloseAlignedSolvedTen : Prop :=
  AtDeployed (RAlignedSolvedAt (160 * 2 ^ 21) (192 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothBlockBases s) 10 ten_children) ∧
    AtDeployed (RAlignedSolvedAt (144 * 2 ^ 21) (176 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothTablesBases s) 10 ten_children) ∧
    AtDeployed (RAlignedSolvedAt (144 * 2 ^ 21) (160 * 2 ^ 21) (fun s => s.hosted ≤ 1)
      oneBlockBases 10 ten_children)

theorem v1RDirectCloseAlignedSolvedTen : V1RDirectCloseAlignedSolvedTen :=
  ⟨fun _ _ => rAlignedSolvedAt_of 10 ten_children _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedAt_of 10 ten_children _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedAt_of 10 ten_children _ _ _ _ _ _ _⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved.rAlignedSolved_wire
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved.rAlignedSolved_checks
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved.rAlignedSolved_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved.rAlignedSolved_blind
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved.rAlignedSolved_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved.rAlignedSolved_lossless
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved.rAlignedSolved_restores
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved.rAlignedSolvedAt_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved.v1RDirectCloseAlignedSolved
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved.v1RDirectCloseAlignedSolvedTen
