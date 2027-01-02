import tests.V1R.TwoSlotRDirectCloseAligned
import tests.V1R.TwoSlotRDirectCloseHiddenShared
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the register with each `D` named once, on an aligned map

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 15.
`tests/V1R/TwoSlotRDirectCloseAligned.lean` has the register `rAligned`, which is `rHidden` on
a cell map whose cells committed before the challenges are in aligned blocks. Here is the
same for `rHiddenShared`, whose messages the byte count of the final proof reads.

* `rAlignedShared`: **the register**, on the setup `rAlignedSetup`.
* `rAlignedShared_shape`: its messages are those of `rHiddenShared`, `441 + 48 a` elements.
* `rAlignedShared_fits`, `rAlignedShared_lossless`, `rAlignedShared_sound`,
  `rAlignedShared_restores`: **knowledge with the bound of `rHiddenShared`.**

That the game of this register accepts the honest prover is not stated here: it is stated for
`rAligned` in `tests/V1R/TwoSlotRDirectCloseAlignedHonest.lean`.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared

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
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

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
/-- **The register with each `D` named once, on an aligned map**: `hiddenShared` at the map's
bases on the moved setup, for any weights `cube` of the cube lanes and `ycube` of the towers'
cubes. -/
noncomputable def rAlignedShared (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).Sided :=
  (hiddenShared 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags) (hq := rSpot_queries tags)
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
    cube ycube).moved _ _

/-- **The register's messages are those of `rHiddenShared`**: the same degree, lanes, values,
batch sizes, round messages and named message, so `441 + 48 a` elements of `ℤ_q` outside the
two tables. -/
theorem rAlignedShared_shape (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let S := rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases
    let D := rAlignedShared children hK params seed circuits B T Ms lays words tags s bases cube
      ycube
    D.degree = 4 ∧ D.lanes = 21 ∧ D.values = 4 ∧ D.claims = 4 ∧ S.coords = 2 ∧ S.wVars = 29 ∧
      (∀ V, (D.batch V).n = 33 ∧ (D.batch V).members = 17 ∧ (D.batch V).d = 4) ∧
      (∀ V α, (D.codec V α).Msg = (Fin 4 → Fq2 Q 2)) ∧
      D.Named = (rHiddenShared children hK params seed circuits B T Ms lays words tags s cube
        ycube).Named ∧
      (sharedPointsShape s.hosted).elements = 441 + 48 * s.hosted :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, fun _ => ⟨rfl, rfl, rfl⟩, fun _ _ => rfl, rfl,
    (sharedPointsShape_elements s.hosted).1⟩

/-- **The register's draws fit** with error at most `2^−119`, as those of `rHiddenShared`. -/
theorem rAlignedShared_fits (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedShared children hK params seed circuits B T Ms lays words params s bases cube
      ycube).Fits (1 / 2 ^ 119) :=
  DirectCloseCoin.Sided.moved_fits
    (DirectCloseCoin.Sided.renamed_fits (covered := fun _ msg => sharedNamed_covered msg)
      (DirectCloseCoin.Sided.Fits.of_sizes _ three_hundred_le
        (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words params)
        (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num)
        (by change 4 * 2 ≤ 300; norm_num)
        (fun _ => by change 6 + 20 + 7 + 4 + 17 ≤ 300; norm_num)
        (by change 21 + 4 + 2 ≤ 300; norm_num)))

/-- **The register's encodings lose nothing.** -/
theorem rAlignedShared_lossless (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedShared children hK params seed circuits B T Ms lays words tags s bases cube
      ycube).Lossless :=
  DirectCloseCoin.Sided.moved_lossless
    (hiddenShared_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s.le)

/-- **Knowledge of the register's game, with ideal openings.** Every strategy of the prover in
the state-restoration experiment with `queries` restorations makes the verifier accept two
tables that lack the relaxed predicate on Poseidon2 at the drawn elements, or the spot check
against the declared word, with probability at most `queries / 2^119`. The event and the
number are those of `RDirectCloseHiddenShared`. -/
theorem rAlignedShared_sound (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2)
    (st : Strategy (Option (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2)))))
    (queries : ℕ) :
    prob st (restore (rAlignedShared children hK params seed circuits B T Ms lays words params s
        bases cube ycube).game queries [])
      (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
        (𝐑).DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
            t.close.claim ∧ SpotChecked t) ≤ queries * (1 / 2 ^ 119) :=
  DirectCloseCoin.Sided.sound _ (fun _ _ opened => opened)
    (rAlignedShared_fits children hK params seed circuits B T Ms lays words s bases cube ycube)
    (fun _ => ZMod.val_injective Q)
    (fun _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x) st queries

/-- **The composition on one oracle for this register**: the statement of
`rHiddenShared_restores` on an aligned map, with the same event and the same number. -/
theorem rAlignedShared_restores (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) {Y : Type}
    {O' : RoK.PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4}
    (res : Y → Option (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))))
    {I : Interaction (RoK.PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) Y}
    {queries : ℕ}
    (run : Interaction.Restores O' res
      (rAlignedShared children hK params seed circuits B T Ms lays words params s bases cube
        ycube).withLog.game
      (rAlignedShared children hK params seed circuits B T Ms lays words params s bases cube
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
    (rAlignedShared_fits children hK params seed circuits B T Ms lays words s bases cube ycube)
    (fun _ => ZMod.val_injective Q)
    (fun _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x) res run Fails

end Scheme

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared.rAlignedShared_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared.rAlignedShared_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared.rAlignedShared_lossless
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared.rAlignedShared_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared.rAlignedShared_restores
