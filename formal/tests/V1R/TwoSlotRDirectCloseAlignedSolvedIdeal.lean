import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedIdeal
import tests.V1R.TwoSlotRDirectCloseIdealLane
import tests.V1R.TwoSlotRDirectCloseAlignedSolvedEvery
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the ideal closing lane for the register with every reduction of its
message, on an aligned map

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`tests/V1R/TwoSlotRDirectCloseAlignedSolvedEvery.lean` has the bound for every prover of the
game of `rAlignedSolved` in two experiments, because that register's closing lane hashes each
opened path on Poseidon2 by rows. Here the register is the same construction with the ideal
closing lane (`CloseMode.ideal`): the lane has no hash of an accumulator's tree, the register
binds the shape of each path (`PathsShapedAt`), and the final verifier checks each opened
path's hashes on the permutation in the clear (`PathsHashOn`). One register, one game and one
prover are in one experiment over a uniform permutation, as
`tests/V1R/TwoSlotRDirectCloseIdealLane.lean` has for the first register.

* `rHiddenSizesIdeal`, `rAlignedAccSizesIdeal`, `rAlignedHiddenSizesIdeal`: the layout's sizes
  at the ideal lane, in the aligned map's cells.
* `rAlignedSetupIdeal`, `rAlignedSharedIdeal`, `rAlignedSolvedIdeal`: **the setup and the
  register.** `rAlignedSolvedIdeal_fits`, `rAlignedSolvedIdeal_shape`: its draws at `2^−119`
  each, and its messages.
* `RAlignedSolvedIdealLaneKnowledgeFor`, `rAlignedSolvedIdealLaneKnowledge_of`: **knowledge
  soundness, or a collision of the fixed sponges, for every prover, over a uniform
  permutation.**
* `V1RDirectCloseAlignedSolvedIdealLane`, `V1RDirectCloseAlignedSolvedIdealLaneTen`: the bound
  at the ideal step circuits on each of the three maps, with 9 and 10 children.

The step circuits are the ideal ones, and the closing lane is the ideal one, whose final
verifier checks the opened paths' hashes in the clear and so is not the deployed verifier.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed
  ProtogaLattice.Tests.TwoSlotRDirectCloseHidden
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSolved
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐗" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T
set_option quotPrecheck false in
local notation "𝐖" => closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134

/-- **The sizes of the layout with the points' cells hold at the ideal lane**: the lane's
input columns are the deployed 57,768, and its 131,007 rows with the 348 added rows are below
`2^33`. -/
theorem rHiddenSizesIdeal (s : AccShape) :
    HiddenSizes (mode := .ideal) 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134 (rAcc_arity_pos T)
      (rAcc_arity_two T) s.hosted 29 (131 * 2 ^ 21) (2 ^ 20) (2 ^ 21) 7 := by
  have hosted := s.le
  have width : closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134 = 57768 :=
    closeInputWidth_r 2 _ rfl rfl rfl
  refine HiddenSizes.mk (mode := .ideal) ?_ ?_ (by norm_num) ?_ (by norm_num) (by norm_num)
    (fun P => ?_) (by norm_num) le_rfl cap_lt (by change 4 ≤ 64; norm_num)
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
    change closeLaneHeight (mode := .ideal) (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26 8
      25 16 134 + 11 + (2 * 134 + 2 * (4 + 36)) ≤ _
    rw [(closeLane_ideal_r_134 _ rfl rfl).2.1]
    norm_num

/-- **The layout's sizes at the ideal lane, at the bases of an aligned map.** -/
theorem rAlignedAccSizesIdeal (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) :
    AccSizes (mode := .ideal) 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134 (rAcc_arity_pos T)
      (rAcc_arity_two T) s.hosted 29 fbase (2 ^ 20) (2 ^ 21) 7 := by
  obtain ⟨inputs, positions, first, blocks, slots, rows, joint, places, depth, digest⟩ :=
    rAccSizesIdeal children hK params seed circuits B T Ms lays words s
  have group := bases.group
  have trees := bases.trees
  exact AccSizes.mk (mode := .ideal) inputs positions (by omega) blocks slots rows joint places
    depth digest

/-- **The sizes with the points' columns at the ideal lane, at the bases of an aligned
map.** -/
theorem rAlignedHiddenSizesIdeal (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) :
    HiddenSizes (mode := .ideal) 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134 (rAcc_arity_pos T)
      (rAcc_arity_two T) s.hosted 29 fbase (2 ^ 20) (2 ^ 21) 7 := by
  obtain ⟨inputs, apart, positions, first, blocks, slots, rows, joint, places, depth, digest⟩ :=
    rHiddenSizesIdeal children hK params seed circuits B T Ms lays words s
  have group := bases.group
  have trees := bases.trees
  exact HiddenSizes.mk (mode := .ideal) inputs (apart.trans bases.slots) positions (by omega)
    blocks slots rows joint places depth digest

/-- **The setup on an aligned map with the ideal closing lane**: `pointSetup` at
`CloseMode.ideal` with the first table from `fbase`, and the 408 cells of the points exchanged
with the 408 cells after the first table, as `rAlignedSetup`. What its register binds of the
paths is their shape. The permutation in its type is read by no field. -/
noncomputable def rAlignedSetupIdeal (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) :
    (𝐑).DirectCloseCoin (rSpot tags) (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2)
      fun pl T => PathsShapedAt pl T :=
  (pointSetup (mode := .ideal) 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags)
    (hq := rSpot_queries tags)
    (rAlignedAccSizesIdeal children hK params seed circuits B T Ms lays words s bases)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2).moved
    (swapPerm (𝐖) (fbase + firstWidth 21 s.hosted) (2 * pointWidth (6 + 20) 25)
      (rAligned_apart T s bases))
    (swapPerm_within (rAligned_apart T s bases) (rAligned_inside s bases))

/-- **The register with each `D` named once, on an aligned map with the ideal lane**:
`hiddenShared` at `CloseMode.ideal`, as `rAlignedShared`. -/
noncomputable def rAlignedSharedIdeal (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSetupIdeal children hK params seed circuits B T Ms lays words tags s bases).Sided :=
  (hiddenShared (mode := .ideal) 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags)
    (hq := rSpot_queries tags)
    (rAlignedAccSizesIdeal children hK params seed circuits B T Ms lays words s bases)
    (rAlignedHiddenSizesIdeal children hK params seed circuits B T Ms lays words s bases)
    (rAlignedTreeSizes bases)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    cube ycube).moved _ _

/-- **The register with every reduction of its message, on an aligned map with the ideal
lane**: `hiddenSolved` at `CloseMode.ideal` at the map's bases on the moved setup, as
`rAlignedSolved`, for any weights `cube` of the cube lanes and `ycube` of the towers'
cubes. -/
noncomputable def rAlignedSolvedIdeal (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSetupIdeal children hK params seed circuits B T Ms lays words tags s
      bases).Solved :=
  (hiddenSolved (mode := .ideal) 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags)
    (hq := rSpot_queries tags)
    (rAlignedAccSizesIdeal children hK params seed circuits B T Ms lays words s bases)
    (rAlignedHiddenSizesIdeal children hK params seed circuits B T Ms lays words s bases)
    (rAlignedTreeSizes bases)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    cube ycube s.le).moved _ _

/-- **The register's draws fit** with error at most `2^−119`: they have the sizes of
`rAlignedSolved`'s. -/
theorem rAlignedSolvedIdeal_fits (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words params s bases cube
      ycube).split.base.Fits (1 / 2 ^ 119) :=
  have fits : (rAlignedSharedIdeal children hK params seed circuits B T Ms lays words params s
      bases cube ycube).Fits (1 / 2 ^ 119) :=
    DirectCloseCoin.Sided.moved_fits
      (DirectCloseCoin.Sided.renamed_fits (covered := fun _ msg => sharedNamed_covered msg)
        (DirectCloseCoin.Sided.Fits.of_sizes _ three_hundred_le
          (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words params)
          (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num)
          (by change 4 * 2 ≤ 300; norm_num)
          (fun _ => by change 6 + 20 + 7 + 4 + 17 ≤ 300; norm_num)
          (by change 21 + 4 + 2 ≤ 300; norm_num)))
  ⟨fits.shell, fits.mix, fits.shared, fits.main⟩

/-- **The register's messages are those of `rAlignedSolved`**: the one sum-check of degree 4
with four elements of `E` a round in the 26 rounds of the sums and three in the 7 later
rounds, on a main table of `2^29` cells. -/
theorem rAlignedSolvedIdeal_shape (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let S := rAlignedSetupIdeal children hK params seed circuits B T Ms lays words tags s bases
    let D := rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words tags s bases
      cube ycube
    S.wVars = 29 ∧ D.split.base.degree = 4 ∧
      (∀ V α, (D.split.base.codec V α).Msg = (Fin 4 → Fq2 Q 2)) ∧
      (∀ V α hint, (D.split.tail V α hint).Msg = (Fin 3 → Fq2 Q 2)) ∧
      ∀ V, (D.split.base.batch V).n = 33 :=
  ⟨rfl, rfl, fun _ _ => rfl, fun _ _ _ => rfl, fun _ => rfl⟩

/-- **Knowledge soundness, or a collision of the fixed sponges, past the first refresh for
every prover of the game of the reduced register with the ideal lane, over a uniform
permutation, with no term left.** For variant R at its sizes with 134 positions a kind, the
layouts `L`, a shape, the bases of an aligned map, any weights, and the register
`rAlignedSolvedIdeal`: take any state-restoration prover of the register's game, with any
output type and any map from outputs to ideal claims, with at most `m` queries of the
permutation, forwards and backwards, and at most `n` restorations, `m + 2 · (n + 1) ≤ 2^64`,
and a bound of at most `2^49` exported certificates a kind. Let `I` be the lift of the prover
padded to `n` restorations (`DirectCloseCoin.Solved.lift`).

* Over a uniform permutation `σ` and the game's coins, the probability that the game accepts
  `I`, each opened path of the accepted transcript hashes on `σ`, the certificates are within
  the bound, verify on `σ` and open the export digests, and the extractor, on the queries of
  `I` and the ideal verifier's calls, returns neither the witnesses of a run on the schedule
  from `z_0` to `z_n` nor a collision of one of the instance's sponges
  (`IdealLaneExtractionFails`), is at most `n / 2^119` plus `rCoinError`.
* For every property `P` of the prover's output, the probability that the ideal final
  verifier accepts the prover itself with valid certificates (`IdealLaneCertified`) on an
  output with `P` is at most that number plus the probability that the extractor succeeds on
  the queries of `I` (`CoinExtracted`) on an output with `P`.
* The number is below `2^−53`.

The extractor succeeds when it returns a run on the schedule or a collision of a fixed sponge,
so what is below `2^−53` is the failure of knowledge soundness or a collision of the fixed
sponges, as in `RDirectCloseIdealLaneKnowledgeFor` for the first register. -/
def RAlignedSolvedIdealLaneKnowledgeFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let D := rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words params s
    bases cube ycube
  ∀ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
    (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      D.game α) (m n : ℕ),
    prover.Asks m → prover.AtMost n → m + 2 * (n + 1) ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
          ((D.lift (prover.padTo n)).erase [])
          (R.IdealLaneExtractionFails (rSpot params) L rStepCode (rStepCorrector RField) bound
            Prod.snd (claimOf ∘ Prod.fst)) ≤
        n * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) ∧
      (∀ P : α → Prop,
        share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ) (prover.erase [])
            (fun σ _ y => R.IdealLaneCertified (rSpot params) bound Prod.snd
              (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
          n * (1 / 2 ^ 119) +
            ((rCoinError (bound .light) (bound .refresh)
              (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) +
            share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
              ((D.lift (prover.padTo n)).erase [])
              (fun σ tr y => R.CoinExtracted (rSpot params) L rStepCode (rStepCorrector RField)
                bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧ P y.1)) ∧
      (n : ℝ) * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) <
        1 / 2 ^ 53

set_option maxRecDepth 100000 in
theorem rAlignedSolvedIdealLaneKnowledge_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    RAlignedSolvedIdealLaneKnowledgeFor L s bases cube ycube := by
  intro α claimOf prover m n asks atMost hn bound hb
  let D := rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words params s
    bases cube ycube
  have hval : ∀ kind, Function.Injective ((𝐑).steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, ((𝐑).steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have har : ∀ kind, ((𝐑).steps kind).acc.digest ≤ 12 := fun _ => by
    change 4 ≤ 12
    norm_num
  have hary : ∀ kind, 0 < ((𝐑).steps kind).acc.arity := fun _ => by
    change 0 < 3
    norm_num
  have rounds := Restorer.rounds_padTo atMost
  have hcalls : rCoinCalls 134 (bound .light) (bound .refresh) ≤
      rCoinCalls 134 (2 ^ 49) (2 ^ 49) := rCoinCalls_mono (hb .light) (hb .refresh)
  have ideal := fun (A : OracleComp (PermQuery (RoK.Block (ZMod Q) 12 4))
      (RoK.Block (ZMod Q) 12 4) ((𝐑).DirectCloseCoinIdealClaim (rSpot params)))
      (hA : A.QueryBound (m + 2 * (n + 1))) =>
    (rCoin_sound children hK params seed circuits B T Ms lays words params L sound ranged A hA
      hn bound hb).1
  have fits := rAlignedSolvedIdeal_fits children hK params seed circuits B T Ms lays words s
    bases cube ycube
  have extraction := D.composed_extraction_ideal (lay := L) (C₀ := rStepCode)
    (ec := rStepCorrector RField) bound ideal
    (fun _ _ _ shaped hashed => pathsOpenAt_iff.mpr ⟨shaped, hashed⟩) fits hval hlt har hary
    claimOf (Restorer.asks_padTo asks n) rounds
  have certified (P : α → Prop) := D.composed_certified_ideal (lay := L) (C₀ := rStepCode)
    (ec := rStepCorrector RField) bound ideal
    (fun _ _ _ shaped hashed => pathsOpenAt_iff.mpr ⟨shaped, hashed⟩) fits hval hlt har hary
    claimOf P (Restorer.asks_padTo asks n) rounds
  simp only [Restorer.erase_padTo] at certified
  have small : rCoinError (bound .light) (bound .refresh)
      (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54 :=
    lt_of_le_of_lt (rCoinError_mono (hb .light) (hb .refresh) (Nat.add_le_add hn hcalls))
      rCoinError_values.1
  have smallR : ((rCoinError (bound .light) (bound .refresh)
      (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) <
      1 / 2 ^ 54 := by
    have cast := (Rat.cast_lt (K := ℝ)).mpr small
    push_cast at cast
    exact cast
  have restorations : (n : ℝ) ≤ 2 ^ 63 := by
    have : n ≤ 2 ^ 63 := by omega
    exact_mod_cast this
  refine ⟨extraction, certified, ?_⟩
  have scaled : (n : ℝ) * (1 / 2 ^ 119) ≤ 2 ^ 63 * (1 / 2 ^ 119) :=
    mul_le_mul_of_nonneg_right restorations (by positivity)
  have value : (2 : ℝ) ^ 63 * (1 / 2 ^ 119) + 1 / 2 ^ 54 < 1 / 2 ^ 53 := by norm_num
  linarith

/-- **The prover of the game of `rAlignedSolvedIdeal` can ensure an accepted transcript of a
claim that the clear final verifier accepts on a function `O` and that fits the shape on `O`**
(`AccClaimFitsOn`), when the cubes end inside the table (`AlignedRoom`). The transcript's
clear claim is the claim with the honest openings on `O` at the drawn elements, and its paths
hash on every function on which the honest paths on `O` open (`AccOpensOn`). The weights are
`rAlignedCube` and `rAlignedTowerCube`. No table is assumed. -/
theorem rAlignedSolvedIdeal_ensures (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase)
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p) (accepts : (𝐑).DirectCloseAccepts (rSpot tags) O claim)
    (fits : AccClaimFitsOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted O claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words tbase) :
    CanEnsure
      (rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words tags s bases
        (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
        (rAlignedTowerCube children hK params seed circuits B T Ms lays words tbase)).game
      fun res => ∃ t, res = some t ∧
        t.close.claim = routedClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
          (coinClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos O t.coins.lists claim) ∧
        ∀ O', AccOpensOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos O O' p.close →
          PathsHashOn O' t.close := by
  let _ : CloseMode (rVerifierStep T).acc := .ideal
  exact (hiddenSolved_moved_complete_on 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAlignedAccSizesIdeal children hK params seed circuits B T Ms lays words s bases)
    (rAlignedHiddenSizesIdeal children hK params seed circuits B T Ms lays words s bases)
    (rAlignedTreeSizes bases)
    (rAlignedMap children hK params seed circuits B T Ms lays words s bases room)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    s.le rAccNodes_injective
    (fun P => by
      rw [hiddenWidth_eq]
      change closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134 + _ +
        closeLaneWidth (mode := .ideal) (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26 8 25
          16 134 ≤ _
      rw [closeInputWidth_r 2 _ rfl rfl rfl, (closeLane_ideal_r_134 _ rfl rfl).1]
      norm_num [pointBlock])
    (fun V => by
      change List.length (_ ++ _) ≤ _
      rw [List.length_append, hiddenRows_length]
      refine (Nat.add_le_add_left (accRows_length 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134
        (rSpot tags) (rSpot_queries tags) _ _ _ V) _).trans ?_
      change closeLaneHeight (mode := .ideal) (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26
        8 25 16 134 + 11 + (2 * 134 + 2 * (4 + 36)) ≤ _
      rw [(closeLane_ideal_r_134 _ rfl rfl).2.1]
      norm_num [rAccLaneRows])
    (by norm_num)
    (by
      have slots := bases.slots
      norm_num at slots ⊢
      omega)
    (rSharedTerms children hK params seed T circuits B Ms lays words) _ _
    O trivial claim proof accepts fits).mono
    fun _ ⟨t, e, claimed, _, _, _, _, hashed⟩ => ⟨t, e, claimed, hashed⟩

/-- **The honest prover of one permutation is accepted on every permutation on which its
paths open.** Take a permutation `τ`, a claim that the clear final verifier accepts on `τ` and
that fits the shape on `τ` (`AccClaimFitsOn`), on an aligned map whose cubes end inside the
table (`AlignedRoom`), and certificates within the bound whose statements open the export
digests of the claim's last running instance. Some prover of the game of
`rAlignedSolvedIdeal` with its positions as data asks no query and has 72 restorations on
every path. On every permutation `σ` such that the honest paths on `τ` of the claim's
accumulators open on `σ` (`AccOpensOn`) and the compiled verifier accepts the certificates on
`σ`, queried forwards and backwards, with probability 1 the game accepts the prover on a
transcript whose paths hash on `σ`, with valid certificates on `σ` (`IdealLaneCertified`) for
the ideal claim `rHonestClaimOf` of its output, whose clear claim is the claim with the honest
openings on `τ` at the drawn elements. The prover is built with `τ` and does not depend on
`σ`. -/
theorem rAlignedSolvedIdeal_honest_prover_on (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (τ : Perm (RoK.Block (ZMod Q) 12 4))
    (claim : (𝐑).DirectCloseClaim (rSpot params))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot params))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot params) τ claim)
    (fits : AccClaimFitsOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted τ claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words tbase)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List ((𝐑).Cert kind))
    (short : ∀ kind, (E kind).length ≤ bound kind)
    (opens : ∀ kind, chainDigest ((𝐑).expHash kind) ((E kind).map (𝐑).stmt) =
      p.running.2.exp.get kind) :
    ∃ prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words params s bases
          (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
          (rAlignedTowerCube children hK params seed circuits B T Ms lays words tbase)).game
        (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))),
      prover.Rounds 72 ∧ prover.Asks 0 ∧ ∀ σ : Perm (RoK.Block (ZMod Q) 12 4),
        AccOpensOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos τ σ p.close →
        (∀ kind, ∀ C ∈ E kind, (𝐑).Verified σ kind C) →
        prob (PermQuery.answer σ) (prover.erase [])
          (fun _ y => (𝐑).IdealLaneCertified (rSpot params) bound Prod.snd
              (rHonestClaimOf children hK params seed circuits B T Ms lays words claim E ∘
                Prod.fst) σ y ∧
            ∃ t, y.1 = some t ∧ t.close.claim = routedClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
              (coinClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos τ t.coins.lists claim)) = 1 := by
  obtain ⟨prover, rounds, asks, sure⟩ :=
    (rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words params s bases
      (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
      (rAlignedTowerCube children hK params seed circuits B T Ms lays words
        tbase)).honest_prover_within (rounds := 33) (fun _ => le_rfl) _
      (rAlignedSolvedIdeal_ensures children hK params seed circuits B T Ms lays words params s
        bases τ claim proof accepts fits room)
  refine ⟨prover, rounds, asks, fun σ opened verified =>
    le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  rw [← sure (PermQuery.answer σ)]
  refine Interaction.prob_mono _ _ ?_
  rintro _ ⟨a, result⟩ ⟨named, t, rfl, routed, hashed⟩
  refine ⟨⟨⟨t, named, rfl, fun p' held => ?_⟩, fun t' same => ?_⟩, t, rfl, routed⟩
  · obtain ⟨p'', same, running, -⟩ := routedCoinClaim_proof_on children hK params seed circuits
      B T Ms lays words τ t.coins.lists claim proof
    obtain rfl : p'' = p' := Option.some.inj (same.symm.trans (routed ▸ held))
    exact ⟨short, verified, fun kind => (opens kind).trans (by rw [running])⟩
  · obtain rfl : t = t' := Option.some.inj (Option.some.inj (named.symm.trans same))
    exact hashed σ opened

/-- **An honest state-restoration prover of the game of `rAlignedSolvedIdeal`, on every
permutation.** Take a permutation `σ`, a claim that the clear final verifier accepts on `σ`
and that fits the shape on `σ` (`AccClaimFitsOn`), on an aligned map whose cubes end inside
the table, and certificates within the bound that the compiled verifier accepts on `σ` and
whose statements open the export digests of the claim's last running instance. Some prover of
the register's game with its positions as data asks no query and has 72 restorations on every
path, and on `σ` queried forwards and backwards, with probability 1, the game accepts it on a
transcript whose paths hash on `σ`, with valid certificates on `σ` (`IdealLaneCertified`) for
the ideal claim `rHonestClaimOf` of its output. The game is the same at every `σ`. The prover
is built with `σ`. -/
theorem rAlignedSolvedIdeal_honest_prover (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (σ : Perm (RoK.Block (ZMod Q) 12 4))
    (claim : (𝐑).DirectCloseClaim (rSpot params))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot params))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot params) σ claim)
    (fits : AccClaimFitsOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted σ claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words tbase)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List ((𝐑).Cert kind))
    (short : ∀ kind, (E kind).length ≤ bound kind)
    (verified : ∀ kind, ∀ C ∈ E kind, (𝐑).Verified σ kind C)
    (opens : ∀ kind, chainDigest ((𝐑).expHash kind) ((E kind).map (𝐑).stmt) =
      p.running.2.exp.get kind) :
    ∃ prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words params s bases
          (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
          (rAlignedTowerCube children hK params seed circuits B T Ms lays words tbase)).game
        (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))),
      prover.Rounds 72 ∧ prover.Asks 0 ∧
        prob (PermQuery.answer σ) (prover.erase [])
          (fun _ y => (𝐑).IdealLaneCertified (rSpot params) bound Prod.snd
              (rHonestClaimOf children hK params seed circuits B T Ms lays words claim E ∘
                Prod.fst) σ y ∧
            ∃ t, y.1 = some t ∧ t.close.claim = routedClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
              (coinClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos σ t.coins.lists claim)) = 1 := by
  obtain ⟨prover, rounds, asks, sure⟩ := rAlignedSolvedIdeal_honest_prover_on children hK params
    seed circuits B T Ms lays words s bases σ claim proof accepts fits room bound E short opens
  exact ⟨prover, rounds, asks, sure σ
    (accOpensOn_self 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (rCompiled_accLeaves _ _) σ p.close
      (fits p proof).2.2) verified⟩

end Scheme

/-- The statement of `V1RDirectCloseAlignedSolvedIdealLane` on one map, at a parameter list, a
seed and any five tags: the map's bases `fbase` and `tbase` for the shapes that `hosts`
allows, at `children` children with the ideal layouts of those children. -/
def RAlignedSolvedIdealLaneAt (fbase tbase : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (children : ℕ)
    (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape) (host : hosts s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2), 120278 + B.rows.length ≤ 2 ^ 26 →
    RAlignedSolvedIdealLaneKnowledgeFor
      (rIdealLayout children hK params seed circuits B T lays words) s (bases s host) cube ycube

theorem rAlignedSolvedIdealLaneAt_nine (fbase tbase : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    RAlignedSolvedIdealLaneAt fbase tbase hosts bases 9 nine_children params seed T :=
  fun circuits B lays words s host cube ycube _ =>
    rAlignedSolvedIdealLaneKnowledge_of 9 nine_children params seed circuits B T _ lays words _
      (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
        (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
      (rIdealStep_ranged 9 nine_children params seed circuits B T lays words) s (bases s host)
      cube ycube

theorem rAlignedSolvedIdealLaneAt_ten (fbase tbase : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    RAlignedSolvedIdealLaneAt fbase tbase hosts bases 10 ten_children params seed T :=
  fun circuits B lays words s host cube ycube _ =>
    rAlignedSolvedIdealLaneKnowledge_of 10 ten_children params seed circuits B T _ lays words _
      (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
        (TwoSlotRIdealTen.rIdeal_refresh_ten params seed circuits B T).2 (by norm_num)
        (by omega) kind)
      (rIdealStep_ranged 10 ten_children params seed circuits B T lays words) s (bases s host)
      cube ycube

/-- **Knowledge soundness, or a collision of the fixed sponges, of the game of the reduced
register with the ideal lane, past the first refresh, for every prover, over a uniform
permutation, with 9 children: the extractor returns neither with probability at most
`n / 2^119 + rCoinError`, below `2^−53`.** At the deployed words and tags, the ideal step
circuits of `V1RDirectCloseSound`, the register `rAlignedSolvedIdeal` at those circuits' side
gadgets with any weights, and a block whose rows from row 120,278 end within `2^26`:
`RAlignedSolvedIdealLaneKnowledgeFor` at the ideal layouts,

* on the map with one aligned block of `2^26` cells from `160 · 2^21`, at every shape;
* on the map with two aligned blocks of `2^25` cells from `144 · 2^21`, at every shape;
* on the map with one aligned block of `2^25` cells from `144 · 2^21`, at a shape with one
  accumulator.

For any state-restoration prover of the register's game with at most `m` queries and `n`
restorations, `m + 2 · (n + 1) ≤ 2^64`: over a uniform permutation, the probability that the
ideal final verifier accepts the lift of the prover with valid certificates and the extractor
returns neither a run on the schedule from `z_0` to `z_n` nor a collision of one of the
instance's sponges is at most `n / 2^119 + rCoinError`, which is below `2^−53`. No term is
left. For every property of the prover's output, the prover is accepted on an output with it
at most that number more often than the extractor succeeds on the lift on an output with it.

A collision is of the fixed Poseidon2 sponge of the instance, which the step circuits compute
by rows, and is an outcome of the extractor that this bound does not exclude. The step
circuits are the ideal ones, and the closing lane is the ideal one, whose final verifier
checks the opened paths' hashes in the clear and so is not the deployed verifier. The
commitments and the opening argument of the two tables are not part of this statement. -/
def V1RDirectCloseAlignedSolvedIdealLane : Prop :=
  AtDeployed (RAlignedSolvedIdealLaneAt (160 * 2 ^ 21) (192 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothBlockBases s) 9 nine_children) ∧
    AtDeployed (RAlignedSolvedIdealLaneAt (144 * 2 ^ 21) (176 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothTablesBases s) 9 nine_children) ∧
    AtDeployed (RAlignedSolvedIdealLaneAt (144 * 2 ^ 21) (160 * 2 ^ 21) (fun s => s.hosted ≤ 1)
      oneBlockBases 9 nine_children)

theorem v1RDirectCloseAlignedSolvedIdealLane : V1RDirectCloseAlignedSolvedIdealLane :=
  ⟨fun _ _ => rAlignedSolvedIdealLaneAt_nine _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedIdealLaneAt_nine _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedIdealLaneAt_nine _ _ _ _ _ _ _⟩

/-- **The same with 10 children**, on the same three maps. -/
def V1RDirectCloseAlignedSolvedIdealLaneTen : Prop :=
  AtDeployed (RAlignedSolvedIdealLaneAt (160 * 2 ^ 21) (192 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothBlockBases s) 10 ten_children) ∧
    AtDeployed (RAlignedSolvedIdealLaneAt (144 * 2 ^ 21) (176 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothTablesBases s) 10 ten_children) ∧
    AtDeployed (RAlignedSolvedIdealLaneAt (144 * 2 ^ 21) (160 * 2 ^ 21) (fun s => s.hosted ≤ 1)
      oneBlockBases 10 ten_children)

theorem v1RDirectCloseAlignedSolvedIdealLaneTen : V1RDirectCloseAlignedSolvedIdealLaneTen :=
  ⟨fun _ _ => rAlignedSolvedIdealLaneAt_ten _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedIdealLaneAt_ten _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedIdealLaneAt_ten _ _ _ _ _ _ _⟩

/-! ## The honest prover at the bound's own game and instance, on every permutation -/

section Honest

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The game of `rAlignedSolvedIdeal` accepts an honest state-restoration prover with valid
certificates, on every permutation**, at the ideal step circuits' side gadgets, for the run
`ωs` on the schedule from `z0`, a shape, an aligned map and a bound on the exported
certificates. The weights are `rAlignedCube` and `rAlignedTowerCube`. For every permutation
`σ` there are an output type, a map from outputs to ideal claims, a prover of the register's
game with its positions as data, and a number `m` of queries such that the prover has 72
restorations on every path, asks at most `m` queries, `m + 2 · 73 ≤ 2^64`, and with
probability 1 over the coins, on `σ` queried forwards and backwards,

* the game accepts the prover on a transcript whose paths hash on `σ`, with valid certificates
  on `σ` (`IdealLaneCertified`) at the bound;
* the ideal claim of its output is of the run: its step count is the run's length, from `z0`
  to the run's last state, and its certificates are the honest prover's `rDirectExportsAt` on
  `σ` and the lattice layouts `lat`;
* that claim has a final proof, which holds an accumulator of the light kind when the run
  has at least 66 steps and one of the refresh kind when it has more than 4,290.

The game does not depend on `σ`. The prover does: it is built with the hashes on `σ`. -/
def AlignedIdealLaneHonestCertified
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness)
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (bound : CircuitKind → ℕ) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words
  let D := rAlignedSolvedIdeal children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words params s bases
    (rAlignedCube children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words tbase)
    (rAlignedTowerCube children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words tbase)
  ∀ σ : Perm (RoK.Block (ZMod Q) 12 4),
    ∃ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
      (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        D.game α) (m : ℕ),
      prover.Rounds 72 ∧ prover.Asks m ∧ m + 2 * 73 ≤ 2 ^ 64 ∧
        prob (PermQuery.answer σ) (prover.erase [])
          (fun _ y => R.IdealLaneCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
              σ y ∧
            (claimOf y.1).1.steps = ωs.length ∧ (claimOf y.1).1.z0 = z0 ∧
            (claimOf y.1).1.zn = ωs.foldl R.scheme.step z0 ∧
            (claimOf y.1).2 = rDirectExportsAt children hK params seed circuits B T lays words
              σ lat z0 ωs ∧
            ∃ p, (claimOf y.1).1.proof = some p ∧
              (66 ≤ ωs.length → p.close.acc .light ≠ none) ∧
              (4290 < ωs.length → p.close.acc .refresh ≠ none)) = 1

/-- **The honest prover of a run past its first refresh is accepted by the game of
`rAlignedSolvedIdeal` on every permutation, at the ideal side gadgets**: at any number of
children whose honest bound fits its digits, on the span layouts after the ideal refresh
circuit's `rows` rows and `fin` columns, when that circuit holds the rest block, for every
block that fits the light circuit with its spans, every run on the schedule of `1 ≤ n < q`
steps, every shape that hosts the run's accumulators, every aligned map whose cubes end
inside the table and every bound that is at least each kind's number of refresh folds. -/
theorem rAlignedSolvedIdeal_honest_ideal
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh) = fin)
    (rest : RRestFits rows fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.State)
    (ω : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290)
    (room : AlignedRoom children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tbase)
    (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) :
    AlignedIdealLaneHonestCertified children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words lat z0 (ω :: ωs) s bases bound := by
  unfold AlignedIdealLaneHonestCertified
  intro R _ σ
  obtain ⟨p, held, accepts, fitsClaim, within, verified, opens, light, refresh⟩ :=
    rDirectIdeal_honest_claim children hK params seed circuits B T words fitsK hrows hend rest
      spans fits lat z0 ω ωs valid short s hosted early bound hbound σ
  let claim : R.DirectCloseClaim (rSpot params) := ⟨(ω :: ωs).length, z0,
    (ω :: ωs).foldl R.scheme.step z0, rProveDirectIdealAt children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words params σ lat z0 (ω :: ωs)⟩
  obtain ⟨prover, rounds, asks, sure⟩ := rAlignedSolvedIdeal_honest_prover children hK params
    seed circuits B T (rIdealSides children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words s bases σ claim held accepts fitsClaim room
    bound
    (rDirectExportsAt children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words σ lat z0 (ω :: ωs))
    within verified opens
  refine ⟨_, rHonestClaimOf children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words claim
      (rDirectExportsAt children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words σ lat z0 (ω :: ωs)),
    prover, 0, rounds, asks, by norm_num, le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  rw [← sure]
  refine Interaction.prob_mono _ _ ?_
  rintro _ ⟨a, result⟩ ⟨certified, t, rfl, routed⟩
  obtain ⟨p', same, -, present⟩ := routedCoinClaim_proof_on children hK params seed circuits B T
    (rIdealSides children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words σ t.coins.lists claim held
  have named : (rHonestClaimOf children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words claim
      (rDirectExportsAt children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words σ lat z0 (ω :: ωs))
      (some t)).1 = _ := routed
  refine ⟨certified, ?_, ?_, ?_, rfl, p', ?_, fun long => present _ (light long),
    fun long => present _ (refresh long)⟩
  · exact congrArg (·.steps) named
  · exact congrArg (·.z0) named
  · exact congrArg (·.zn) named
  · exact (congrArg (·.proof) named).trans same

end Honest

/-- The statement of `V1RDirectCloseAlignedSolvedIdealLaneHonest` on one map, at a
parameter list, a seed and any five tags: the map's bases `fbase` and `tbase` for the shapes
that `hosts` allows, and the bound `rowBound` on the block's rows whose seventh form is
written. -/
def V1RAlignedSolvedIdealLaneHonestAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ rowBound →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ (s : AccShape) (host : hosts s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        RAlignedSolvedIdealLaneKnowledgeFor
            (rIdealLayout 9 nine_children params seed circuits B T (rIdealLays spans) words)
            s (bases s host)
            (rAlignedCube 9 nine_children params seed circuits B T
              (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words tbase)
            (rAlignedTowerCube 9 nine_children params seed circuits B T
              (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words tbase) ∧
          AlignedIdealLaneHonestCertified 9 nine_children params seed circuits B T
            (rIdealLays spans) words lat z0 (ω :: ωs) s (bases s host) bound

theorem v1RAlignedSolvedIdealLaneHonestAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (fitsMap : tbase + 2 ^ 19 + (103974891 + 69 * rowBound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedSolvedIdealLaneHonestAt fbase tbase rowBound hosts bases params seed T :=
  fun circuits B spans words fits block lat z0 ω ωs valid short s host hosted early bound
      hbound =>
    ⟨rAlignedSolvedIdealLaneAt_nine fbase tbase hosts bases params seed T circuits B _ words s
        host _ _ fits.1,
      rAlignedSolvedIdeal_honest_ideal 9 nine_children params seed circuits B T words
        Params.TwoSlot.fits_nine (rIdeal_refresh params seed circuits B T).2
        (rIdeal_refresh params seed circuits B T).1 rIdealRestFits spans fits lat z0 ω ωs valid
        short s (bases s host) hosted early
        (rAlignedRoom_ideal 9 nine_children params seed circuits B T _ words tbase rowBound
          314301 block (rIdeal_refresh params seed circuits B T).2 (by omega))
        bound hbound⟩

/-- **Knowledge soundness or a collision for every prover, and an honest prover that the game
accepts on every permutation, at one game and one instance, with 9 children, on each aligned
map.** At the deployed words and tags, the ideal step circuits of `V1RDirectCloseSound`, the
register `rAlignedSolvedIdeal` at those circuits' side gadgets with the weights `rAlignedCube`
and `rAlignedTowerCube`, a block that fits the light circuit with its spans from row 120,278
and column 126,071, a run on the schedule of `1 ≤ n < q` steps, a shape of the register that
the map allows and that hosts the run's accumulators, and a bound that is at least each kind's
number of refresh folds:

* `RAlignedSolvedIdealLaneKnowledgeFor` holds at the ideal layouts on those span layouts: the
  bound for every state-restoration prover of the register's game, over a uniform permutation;
* `AlignedIdealLaneHonestCertified`: for every permutation `σ`, some prover of that same
  game, with 72 restorations and `m + 2 · 73 ≤ 2^64` for its `m` queries, is accepted with
  valid certificates (`IdealLaneCertified`) with probability 1 on `σ`, for the claim of the
  run, whose final proof holds the accumulators of a run past its first refresh.

This holds on the map with one aligned block of `2^26` cells from `160 · 2^21` at every shape,
for a block with at most 430,703 rows whose seventh form is written; on the map with two
aligned blocks of `2^25` cells from `144 · 2^21` at every shape, for at most 916,999 such
rows; and on the map with one aligned block of `2^25` cells from `144 · 2^21` at a shape with
one accumulator, for at most 1,403,295 such rows. The row bounds are those of the deployed
circuits' maps.

The honest prover is one prover for each permutation, with that permutation's hashes as data,
and it asks no query. One prover that computes those hashes by queries and is accepted over
the uniform permutation is not built for this register;
`tests/V1R/TwoSlotRDirectCloseIdealLaneWitness.lean` has it for the first register. -/
def V1RDirectCloseAlignedSolvedIdealLaneHonest : Prop :=
  AtDeployed (V1RAlignedSolvedIdealLaneHonestAt (160 * 2 ^ 21) (192 * 2 ^ 21) 430703
      (fun _ => True) fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedSolvedIdealLaneHonestAt (144 * 2 ^ 21) (176 * 2 ^ 21) 916999
      (fun _ => True) fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedSolvedIdealLaneHonestAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1403295
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedSolvedIdealLaneHonest :
    V1RDirectCloseAlignedSolvedIdealLaneHonest :=
  ⟨fun _ _ => v1RAlignedSolvedIdealLaneHonestAt _ _ _ _ _ aligned_bounds.1 _ _ _,
    fun _ _ => v1RAlignedSolvedIdealLaneHonestAt _ _ _ _ _ aligned_bounds.2.2.2.2.1 _ _ _,
    fun _ _ => v1RAlignedSolvedIdealLaneHonestAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.2.2.1 _
      _ _⟩

/-- The statement of `V1RDirectCloseAlignedSolvedIdealLaneHonestTen` on one map, at a
parameter list, a seed and any five tags: the map's bases `fbase` and `tbase` for the shapes
that `hosts` allows, and the bound `rowBound` on the block's rows whose seventh form is
written. -/
def V1RAlignedSolvedIdealLaneHonestTenAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ rowBound →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ (s : AccShape) (host : hosts s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        RAlignedSolvedIdealLaneKnowledgeFor
            (rIdealLayout 10 ten_children params seed circuits B T (rIdealLaysTen spans) words)
            s (bases s host)
            (rAlignedCube 10 ten_children params seed circuits B T
              (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words tbase)
            (rAlignedTowerCube 10 ten_children params seed circuits B T
              (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words tbase) ∧
          AlignedIdealLaneHonestCertified 10 ten_children params seed circuits B T
            (rIdealLaysTen spans) words lat z0 (ω :: ωs) s (bases s host) bound

theorem v1RAlignedSolvedIdealLaneHonestTenAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (fitsMap : tbase + 2 ^ 19 + (105257739 + 69 * rowBound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedSolvedIdealLaneHonestTenAt fbase tbase rowBound hosts bases params seed T :=
  fun circuits B spans words fits block lat z0 ω ωs valid short s host hosted early bound
      hbound =>
    ⟨rAlignedSolvedIdealLaneAt_ten fbase tbase hosts bases params seed T circuits B _ words s
        host _ _ fits.1,
      rAlignedSolvedIdeal_honest_ideal 10 ten_children params seed circuits B T words
        Params.TwoSlot.fits_ten (rIdeal_refresh_ten params seed circuits B T).2
        (rIdeal_refresh_ten params seed circuits B T).1 rIdealRestFits_ten spans fits lat z0 ω
        ωs valid short s (bases s host) hosted early
        (rAlignedRoom_ideal 10 ten_children params seed circuits B T _ words tbase rowBound
          332893 block (rIdeal_refresh_ten params seed circuits B T).2 (by omega))
        bound hbound⟩

/-- **The same with 10 children**, for a block with at most 412,111, 898,407 and 1,384,703
rows whose seventh form is written. -/
def V1RDirectCloseAlignedSolvedIdealLaneHonestTen : Prop :=
  AtDeployed (V1RAlignedSolvedIdealLaneHonestTenAt (160 * 2 ^ 21) (192 * 2 ^ 21) 412111
      (fun _ => True) fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedSolvedIdealLaneHonestTenAt (144 * 2 ^ 21) (176 * 2 ^ 21) 898407
      (fun _ => True) fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedSolvedIdealLaneHonestTenAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1384703
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedSolvedIdealLaneHonestTen :
    V1RDirectCloseAlignedSolvedIdealLaneHonestTen :=
  ⟨fun _ _ => v1RAlignedSolvedIdealLaneHonestTenAt _ _ _ _ _ aligned_bounds.2.2.1 _ _ _,
    fun _ _ => v1RAlignedSolvedIdealLaneHonestTenAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.1 _ _
      _,
    fun _ _ => v1RAlignedSolvedIdealLaneHonestTenAt _ _ _ _ _
      aligned_bounds.2.2.2.2.2.2.2.2.2.2.1 _ _ _⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rHiddenSizesIdeal
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedAccSizesIdeal
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedHiddenSizesIdeal
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedSolvedIdeal_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedSolvedIdeal_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedSolvedIdealLaneKnowledge_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedSolvedIdeal_ensures
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedSolvedIdeal_honest_prover_on
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedSolvedIdeal_honest_prover
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedSolvedIdealLaneAt_nine
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedSolvedIdealLaneAt_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.v1RDirectCloseAlignedSolvedIdealLane
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.v1RDirectCloseAlignedSolvedIdealLaneTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.rAlignedSolvedIdeal_honest_ideal
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.v1RAlignedSolvedIdealLaneHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.v1RDirectCloseAlignedSolvedIdealLaneHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.v1RAlignedSolvedIdealLaneHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal.v1RDirectCloseAlignedSolvedIdealLaneHonestTen
