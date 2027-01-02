import tests.V1R.TwoSlotRDirectCloseAlignedSolvedIdeal
import tests.V1R.TwoSlotRDirectCloseAlignedFreeEvery
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the ideal closing lane for the game on any first table of the
aligned blocks

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

`tests/V1R/TwoSlotRDirectCloseAlignedSolvedIdeal.lean` has knowledge soundness, or a
collision of the fixed sponges, for every prover of the game of `rAlignedSolvedIdeal`, whose
first committed table has its structured form. Here the same statements are for the game on
any first table of the map's aligned blocks: `Solved.freeGame` of `rAlignedSolvedIdeal` on
the first message with a table `rAlignedFreeIdeal`, which is the game of the register
`rAlignedFreeSolvedIdeal` (`rAlignedFreeIdeal_game`).

* `rAlignedMarkedIdeal`, `rAlignedFreeIdeal`, `rAlignedPublicIdeal`, `rAlignedFreeSetupIdeal`,
  `rAlignedFreeSolvedIdeal`: **the first message with a table, the setup and the register, at
  the ideal lane.** `rAlignedFreeSolvedIdeal_fits`: its draws at `2^−119` each.
* `RAlignedFreeIdealLaneKnowledgeFor`, `rAlignedFreeIdealLaneKnowledge_of`: **knowledge
  soundness, or a collision of the fixed sponges, for every prover, over a uniform
  permutation.**
* `V1RDirectCloseAlignedFreeIdealLane`, `V1RDirectCloseAlignedFreeIdealLaneTen`: the bound at
  the ideal step circuits on each of the three maps, with 9 and 10 children.
* `rAlignedFreeSolvedIdeal_ensures`, `rAlignedFreeSolvedIdeal_honest_prover_on`,
  `rAlignedFreeSolvedIdeal_honest_prover`, `AlignedFreeIdealLaneHonestCertified`,
  `V1RDirectCloseAlignedFreeIdealLaneHonest`, `V1RDirectCloseAlignedFreeIdealLaneHonestTen`:
  **an honest prover of that game on every permutation**, with 72 restorations.

The step circuits are the ideal ones, and the closing lane is the ideal one, whose final
verifier checks the opened paths' hashes in the clear and so is not the deployed verifier.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal
  ProtogaLattice.Compression.Lib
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

/-- **The first message with a table at the ideal lane, on the bases of an aligned map**:
`pointFree` at `CloseMode.ideal` with the points' cells exchanged with the cells after the
first table, as `rAlignedMarked`. -/
noncomputable def rAlignedMarkedIdeal (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words tags s bases cube
      ycube).groups.Free :=
  (pointFree (mode := .ideal) 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags)
    (hq := rSpot_queries tags)
    (rAlignedAccSizesIdeal children hK params seed circuits B T Ms lays words s bases)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2 s.le).moved
    (swapPerm (𝐖) (fbase + firstWidth 21 s.hosted) (2 * pointWidth (6 + 20) 25)
      (rAligned_apart T s bases))
    (swapPerm_within (rAligned_apart T s bases) (rAligned_inside s bases))

/-- **A cell that is read is one of the `firstWidth + 408` cells from `fbase`.** -/
theorem rAlignedMarkedIdeal_early (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2)
    (f : (rAlignedMarkedIdeal children hK params seed circuits B T Ms lays words tags s bases cube
      ycube).First) {x : ℕ}
    (read : (rAlignedMarkedIdeal children hK params seed circuits B T Ms lays words tags s bases cube
      ycube).cells f x = true) :
    fbase ≤ x ∧ x < fbase + firstWidth 21 s.hosted + 408 := by
  let _ : CloseMode (rVerifierStep T).acc := .ideal
  have early : (rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words tags s bases cube
      ycube).groups.early x = true :=
    pointFree_cells_early (mode := .ideal) 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags)
    (hq := rSpot_queries tags)
    (rAlignedAccSizesIdeal children hK params seed circuits B T Ms lays words s bases)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2 s.le f read
  have before : 𝐖 + 2 * pointWidth (6 + 20) 25 ≤ fbase :=
    (pointBlock_eq (6 + 20) 25) ▸
      (rAlignedHiddenSizesIdeal children hK params seed circuits B T Ms lays words s bases).apart
  exact of_decide_eq_true ((earlyCell_swapped before x).symm.trans early)

/-- **The first message with a table on an aligned map, at the ideal lane.** The committed
table is the message's table on the map's aligned blocks, the cells from `fbase` to `tbase`,
and no cell outside them. -/
noncomputable def rAlignedFreeIdeal (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host) cube ycube).groups.Free :=
  (rAlignedMarkedIdeal children hK params seed circuits B T Ms lays words tags s
    (alignedMap_bases μ s host) cube ycube).within
    (fun x => decide (μ.fbase ≤ x ∧ x < μ.tbase)) fun f x read => by
      have inside := rAlignedMarkedIdeal_early children hK params seed circuits B T Ms lays words tags s
        (alignedMap_bases μ s host) cube ycube f read
      have group := (alignedMap_bases μ s host).group
      exact decide_eq_true ⟨inside.1, by omega⟩

/-- **The cells of `rAlignedFreeIdeal` with no weight, as a function of the view.** -/
noncomputable def rAlignedPublicIdeal (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedFreeIdeal children hK params seed circuits B T Ms lays words tags μ s host cube
      ycube).Public :=
  ((pointPublic (mode := .ideal) 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags)
    (hq := rSpot_queries tags)
    (rAlignedAccSizesIdeal children hK params seed circuits B T Ms lays words s
      (alignedMap_bases μ s host))
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2 s.le).moved
    (swapPerm (𝐖) (μ.fbase + firstWidth 21 s.hosted) (2 * pointWidth (6 + 20) 25)
      (rAligned_apart T s (alignedMap_bases μ s host)))
    (swapPerm_within (rAligned_apart T s (alignedMap_bases μ s host))
      (rAligned_inside s (alignedMap_bases μ s host)))).within _ _

/-- **The setup whose table is the two committed tables of the game on any first table, at
the ideal lane.** -/
noncomputable def rAlignedFreeSetupIdeal (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :=
  (rAlignedFreeIdeal children hK params seed circuits B T Ms lays words tags μ s host cube ycube).setup
    (rAlignedPublicIdeal children hK params seed circuits B T Ms lays words tags μ s host cube ycube)

/-- **The register on any first table of the aligned blocks, at the ideal lane.** -/
noncomputable def rAlignedFreeSolvedIdeal (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedFreeSetupIdeal children hK params seed circuits B T Ms lays words tags μ s host cube
      ycube).Solved :=
  (rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words tags s
    (alignedMap_bases μ s host) cube ycube).freed
    (rAlignedFreeIdeal children hK params seed circuits B T Ms lays words tags μ s host cube ycube)
    (rAlignedPublicIdeal children hK params seed circuits B T Ms lays words tags μ s host cube ycube)

/-- **The game on any first table of the aligned blocks at the ideal lane is the register's
game**, as a tree. -/
theorem rAlignedFreeIdeal_game (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words tags s
        (alignedMap_bases μ s host) cube ycube).freeGame
        (rAlignedFreeIdeal children hK params seed circuits B T Ms lays words tags μ s host cube ycube) =
      (rAlignedFreeSolvedIdeal children hK params seed circuits B T Ms lays words tags μ s host cube
        ycube).game :=
  DirectCloseCoin.Solved.freeGame_eq _ _ _

/-- **The register's draws fit** with error at most `2^−119`: they have the sizes of
`rAlignedSolvedIdeal`'s. -/
theorem rAlignedFreeSolvedIdeal_fits (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedFreeSolvedIdeal children hK params seed circuits B T Ms lays words params μ s host cube
      ycube).split.base.Fits (1 / 2 ^ 119) :=
  DirectCloseCoin.Sided.freed_fits
    (rAlignedSolvedIdeal_fits children hK params seed circuits B T Ms lays words s
      (alignedMap_bases μ s host) cube ycube)

/-- **Knowledge soundness, or a collision of the fixed sponges, past the first refresh for
every prover of the game of the reduced register with the ideal lane, over a uniform
permutation, with no term left.** For variant R at its sizes with 134 positions a kind, the
layouts `L`, a shape, an aligned map, any weights, and the register
`rAlignedFreeSolvedIdeal`: take any state-restoration prover of the register's game, with any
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
def RAlignedFreeIdealLaneKnowledgeFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let D := rAlignedFreeSolvedIdeal children hK params seed circuits B T Ms lays words params μ s
    host cube ycube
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
theorem rAlignedFreeIdealLaneKnowledge_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    RAlignedFreeIdealLaneKnowledgeFor L μ s host cube ycube := by
  intro α claimOf prover m n asks atMost hn bound hb
  let D := rAlignedFreeSolvedIdeal children hK params seed circuits B T Ms lays words params μ s
    host cube ycube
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
  have fits := rAlignedFreeSolvedIdeal_fits children hK params seed circuits B T Ms lays words μ s
    host cube ycube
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

/-- **The prover of the game of `rAlignedFreeSolvedIdeal` can ensure an accepted transcript of a
claim that the clear final verifier accepts on a function `O` and that fits the shape on `O`**
(`AccClaimFitsOn`), when the cubes end inside the table (`AlignedRoom`). The transcript's
clear claim is the claim with the honest openings on `O` at the drawn elements, and its paths
hash on every function on which the honest paths on `O` open (`AccOpensOn`). The weights are
`rAlignedCube` and `rAlignedTowerCube`. The first message is `rFreeFirst` with zero at the cells that are not
read. No table is assumed. -/
theorem rAlignedFreeSolvedIdeal_ensures (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p) (accepts : (𝐑).DirectCloseAccepts (rSpot tags) O claim)
    (fits : AccClaimFitsOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted O claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words μ.tbase) :
    CanEnsure
      (rAlignedFreeSolvedIdeal children hK params seed circuits B T Ms lays words tags μ s host
        (rAlignedCube children hK params seed circuits B T Ms lays words μ.tbase)
        (rAlignedTowerCube children hK params seed circuits B T Ms lays words μ.tbase)).game
      fun res => ∃ t, res = some t ∧
        t.close.claim = routedClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
          (coinClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos O t.coins.lists claim) ∧
        ∀ O', AccOpensOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos O O' p.close →
          PathsHashOn O' t.close := by
  let _ : CloseMode (rVerifierStep T).acc := .ideal
  rw [← rAlignedFreeIdeal_game]
  refine (congrArg (fun g => Game.CanEnsure g _)
    (DirectCloseCoin.Solved.freeGame_first _ _)).mpr ?_
  refine ⟨some (rFreeFirst children hK params seed circuits B T Ms lays words tags s μ.fbase claim p
    fun _ => 0), ?_⟩
  exact (hiddenSolved_free_moved_complete_on 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAlignedAccSizesIdeal children hK params seed circuits B T Ms lays words s (alignedMap_bases μ s host))
    (rAlignedHiddenSizesIdeal children hK params seed circuits B T Ms lays words s (alignedMap_bases μ s host))
    (rAlignedTreeSizes (alignedMap_bases μ s host))
    (rAlignedMap children hK params seed circuits B T Ms lays words s (alignedMap_bases μ s host) room)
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
      have slots := (alignedMap_bases μ s host).slots
      norm_num at slots ⊢
      omega)
    (rSharedTerms children hK params seed T circuits B Ms lays words) _ _
    O trivial claim proof accepts fits _ _ _
    (fun x marked => ite_eq_left marked)).mono
    fun _ ⟨t, e, claimed, _, _, _, _, hashed⟩ => ⟨t, e, claimed, hashed⟩

/-- **The honest prover of one permutation is accepted on every permutation on which its
paths open.** Take a permutation `τ`, a claim that the clear final verifier accepts on `τ` and
that fits the shape on `τ` (`AccClaimFitsOn`), on an aligned map whose cubes end inside the
table (`AlignedRoom`), and certificates within the bound whose statements open the export
digests of the claim's last running instance. Some prover of the game of
`rAlignedFreeSolvedIdeal` with its positions as data asks no query and has 72 restorations on
every path. On every permutation `σ` such that the honest paths on `τ` of the claim's
accumulators open on `σ` (`AccOpensOn`) and the compiled verifier accepts the certificates on
`σ`, queried forwards and backwards, with probability 1 the game accepts the prover on a
transcript whose paths hash on `σ`, with valid certificates on `σ` (`IdealLaneCertified`) for
the ideal claim `rHonestClaimOf` of its output, whose clear claim is the claim with the honest
openings on `τ` at the drawn elements. The prover is built with `τ` and does not depend on
`σ`. -/
theorem rAlignedFreeSolvedIdeal_honest_prover_on (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (τ : Perm (RoK.Block (ZMod Q) 12 4))
    (claim : (𝐑).DirectCloseClaim (rSpot params))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot params))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot params) τ claim)
    (fits : AccClaimFitsOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted τ claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words μ.tbase)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List ((𝐑).Cert kind))
    (short : ∀ kind, (E kind).length ≤ bound kind)
    (opens : ∀ kind, chainDigest ((𝐑).expHash kind) ((E kind).map (𝐑).stmt) =
      p.running.2.exp.get kind) :
    ∃ prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAlignedFreeSolvedIdeal children hK params seed circuits B T Ms lays words params μ s host
          (rAlignedCube children hK params seed circuits B T Ms lays words μ.tbase)
          (rAlignedTowerCube children hK params seed circuits B T Ms lays words μ.tbase)).game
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
    (rAlignedFreeSolvedIdeal children hK params seed circuits B T Ms lays words params μ s host
      (rAlignedCube children hK params seed circuits B T Ms lays words μ.tbase)
      (rAlignedTowerCube children hK params seed circuits B T Ms lays words
        μ.tbase)).honest_prover_within (rounds := 33) (fun _ => le_rfl) _
      (rAlignedFreeSolvedIdeal_ensures children hK params seed circuits B T Ms lays words params μ s
        host τ claim proof accepts fits room)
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

/-- **An honest state-restoration prover of the game of `rAlignedFreeSolvedIdeal`, on every
permutation.** Take a permutation `σ`, a claim that the clear final verifier accepts on `σ`
and that fits the shape on `σ` (`AccClaimFitsOn`), on an aligned map whose cubes end inside
the table, and certificates within the bound that the compiled verifier accepts on `σ` and
whose statements open the export digests of the claim's last running instance. Some prover of
the register's game with its positions as data asks no query and has 72 restorations on every
path, and on `σ` queried forwards and backwards, with probability 1, the game accepts it on a
transcript whose paths hash on `σ`, with valid certificates on `σ` (`IdealLaneCertified`) for
the ideal claim `rHonestClaimOf` of its output. The game is the same at every `σ`. The prover
is built with `σ`. -/
theorem rAlignedFreeSolvedIdeal_honest_prover (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (σ : Perm (RoK.Block (ZMod Q) 12 4))
    (claim : (𝐑).DirectCloseClaim (rSpot params))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot params))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot params) σ claim)
    (fits : AccClaimFitsOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted σ claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words μ.tbase)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List ((𝐑).Cert kind))
    (short : ∀ kind, (E kind).length ≤ bound kind)
    (verified : ∀ kind, ∀ C ∈ E kind, (𝐑).Verified σ kind C)
    (opens : ∀ kind, chainDigest ((𝐑).expHash kind) ((E kind).map (𝐑).stmt) =
      p.running.2.exp.get kind) :
    ∃ prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAlignedFreeSolvedIdeal children hK params seed circuits B T Ms lays words params μ s host
          (rAlignedCube children hK params seed circuits B T Ms lays words μ.tbase)
          (rAlignedTowerCube children hK params seed circuits B T Ms lays words μ.tbase)).game
        (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))),
      prover.Rounds 72 ∧ prover.Asks 0 ∧
        prob (PermQuery.answer σ) (prover.erase [])
          (fun _ y => (𝐑).IdealLaneCertified (rSpot params) bound Prod.snd
              (rHonestClaimOf children hK params seed circuits B T Ms lays words claim E ∘
                Prod.fst) σ y ∧
            ∃ t, y.1 = some t ∧ t.close.claim = routedClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
              (coinClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos σ t.coins.lists claim)) = 1 := by
  obtain ⟨prover, rounds, asks, sure⟩ := rAlignedFreeSolvedIdeal_honest_prover_on children hK params
    seed circuits B T Ms lays words μ s host σ claim proof accepts fits room bound E short opens
  exact ⟨prover, rounds, asks, sure σ
    (accOpensOn_self 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (rCompiled_accLeaves _ _) σ p.close
      (fits p proof).2.2) verified⟩

end Scheme

/-- The statement of `V1RDirectCloseAlignedFreeIdealLane` on one map, at a parameter list, a
seed and any five tags, for the shapes that the map hosts, at `children` children with the
ideal layouts of those children. -/
def RAlignedFreeIdealLaneAt (μ : AlignedMap) (children : ℕ) (hK : children + 1 < 2 ^ 32)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape) (host : Hosts μ s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2), 120278 + B.rows.length ≤ 2 ^ 26 →
    RAlignedFreeIdealLaneKnowledgeFor
      (rIdealLayout children hK params seed circuits B T lays words) μ s host cube ycube

theorem rAlignedFreeIdealLaneAt_nine (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : RAlignedFreeIdealLaneAt μ 9 nine_children params seed T :=
  fun circuits B lays words s host cube ycube _ =>
    rAlignedFreeIdealLaneKnowledge_of 9 nine_children params seed circuits B T _ lays words _
      (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
        (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
      (rIdealStep_ranged 9 nine_children params seed circuits B T lays words) μ s host cube ycube

theorem rAlignedFreeIdealLaneAt_ten (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : RAlignedFreeIdealLaneAt μ 10 ten_children params seed T :=
  fun circuits B lays words s host cube ycube _ =>
    rAlignedFreeIdealLaneKnowledge_of 10 ten_children params seed circuits B T _ lays words _
      (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
        (TwoSlotRIdealTen.rIdeal_refresh_ten params seed circuits B T).2 (by norm_num) (by omega) kind)
      (rIdealStep_ranged 10 ten_children params seed circuits B T lays words) μ s host cube ycube

/-- **Knowledge soundness, or a collision of the fixed sponges, of the game of the reduced
register with the ideal lane, past the first refresh, for every prover, over a uniform
permutation, with 9 children: the extractor returns neither with probability at most
`n / 2^119 + rCoinError`, below `2^−53`.** At the deployed words and tags, the ideal step
circuits of `V1RDirectCloseSound`, the register `rAlignedFreeSolvedIdeal` at those circuits' side
gadgets with any weights, and a block whose rows from row 120,278 end within `2^26`:
`RAlignedFreeIdealLaneKnowledgeFor` at the ideal layouts, on each of the three maps, at every
shape that the map hosts. The register's game is `Solved.freeGame` of `rAlignedSolvedIdeal`
on `rAlignedFreeIdeal`: its first committed table is any table of the map's aligned blocks.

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
def V1RDirectCloseAlignedFreeIdealLane : Prop :=
  ∀ μ : AlignedMap, AtDeployed (RAlignedFreeIdealLaneAt μ 9 nine_children)

theorem v1RDirectCloseAlignedFreeIdealLane : V1RDirectCloseAlignedFreeIdealLane :=
  fun μ _ _ => rAlignedFreeIdealLaneAt_nine μ _ _ _

/-- **The same with 10 children**, on the same three maps. -/
def V1RDirectCloseAlignedFreeIdealLaneTen : Prop :=
  ∀ μ : AlignedMap, AtDeployed (RAlignedFreeIdealLaneAt μ 10 ten_children)

theorem v1RDirectCloseAlignedFreeIdealLaneTen : V1RDirectCloseAlignedFreeIdealLaneTen :=
  fun μ _ _ => rAlignedFreeIdealLaneAt_ten μ _ _ _

/-! ## The honest prover at the bound's own game and instance, on every permutation -/

section Honest

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The game of `rAlignedFreeSolvedIdeal` accepts an honest state-restoration prover with valid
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
def AlignedFreeIdealLaneHonestCertified
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness)
    (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (bound : CircuitKind → ℕ) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words
  let D := rAlignedFreeSolvedIdeal children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words params μ s host
    (rAlignedCube children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words μ.tbase)
    (rAlignedTowerCube children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words μ.tbase)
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
`rAlignedFreeSolvedIdeal` on every permutation, at the ideal side gadgets**: at any number of
children whose honest bound fits its digits, on the span layouts after the ideal refresh
circuit's `rows` rows and `fin` columns, when that circuit holds the rest block, for every
block that fits the light circuit with its spans, every run on the schedule of `1 ≤ n < q`
steps, every shape that hosts the run's accumulators, every aligned map whose cubes end
inside the table and every bound that is at least each kind's number of refresh folds. -/
theorem rAlignedFreeSolvedIdeal_honest_ideal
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
    (short : (ω :: ωs).length < Q) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290)
    (room : AlignedRoom children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words μ.tbase)
    (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) :
    AlignedFreeIdealLaneHonestCertified children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words lat z0 (ω :: ωs) μ s host bound := by
  unfold AlignedFreeIdealLaneHonestCertified
  intro R _ σ
  obtain ⟨p, held, accepts, fitsClaim, within, verified, opens, light, refresh⟩ :=
    rDirectIdeal_honest_claim children hK params seed circuits B T words fitsK hrows hend rest
      spans fits lat z0 ω ωs valid short s hosted early bound hbound σ
  let claim : R.DirectCloseClaim (rSpot params) := ⟨(ω :: ωs).length, z0,
    (ω :: ωs).foldl R.scheme.step z0, rProveDirectIdealAt children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words params σ lat z0 (ω :: ωs)⟩
  obtain ⟨prover, rounds, asks, sure⟩ := rAlignedFreeSolvedIdeal_honest_prover children hK params
    seed circuits B T (rIdealSides children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words μ s host σ claim held accepts fitsClaim room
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

/-- The statement of `V1RDirectCloseAlignedFreeIdealLaneHonest` on one map, at a
parameter list, a seed and any five tags, for a block within the map's bound `nineRows`. -/
def V1RAlignedFreeIdealLaneHonestAt (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ nineRows μ →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ (s : AccShape) (host : Hosts μ s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        RAlignedFreeIdealLaneKnowledgeFor
            (rIdealLayout 9 nine_children params seed circuits B T (rIdealLays spans) words) μ s host
            (rAlignedCube 9 nine_children params seed circuits B T
              (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words μ.tbase)
            (rAlignedTowerCube 9 nine_children params seed circuits B T
              (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words μ.tbase) ∧
          AlignedFreeIdealLaneHonestCertified 9 nine_children params seed circuits B T
            (rIdealLays spans) words lat z0 (ω :: ωs) μ s host bound

theorem v1RAlignedFreeIdealLaneHonestAt (μ : AlignedMap) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedFreeIdealLaneHonestAt μ params seed T :=
  fun circuits B spans words fits block lat z0 ω ωs valid short s host hosted early bound
      hbound =>
    ⟨rAlignedFreeIdealLaneAt_nine μ params seed T circuits B _ words s host _ _ fits.1,
      rAlignedFreeSolvedIdeal_honest_ideal 9 nine_children params seed circuits B T words
        Params.TwoSlot.fits_nine (rIdeal_refresh params seed circuits B T).2 (rIdeal_refresh params seed circuits B T).1
        rIdealRestFits spans fits lat z0 ω ωs valid short μ s host hosted early
        (rAlignedRoom_ideal 9 nine_children params seed circuits B T _ words μ.tbase (nineRows μ)
          314301 block (rIdeal_refresh params seed circuits B T).2 (by
            have room := (alignedRows_fit μ).1
            omega))
        bound hbound⟩

/-- **Knowledge soundness or a collision for every prover, and an honest prover that the game
accepts on every permutation, at one game and one instance, with 9 children, on each aligned
map, for the game on any first table.** At the deployed words and tags, the ideal step
circuits of `V1RDirectCloseSound`, the register `rAlignedFreeSolvedIdeal` at those circuits'
side gadgets with the weights `rAlignedCube` and `rAlignedTowerCube`, a block that fits the
light circuit with its spans from row 120,278 and column 126,071 and has at most `nineRows`
rows whose seventh form is written, a run on the schedule of `1 ≤ n < q` steps, a shape that
the map hosts and that hosts the run's accumulators, and a bound that is at least each kind's
number of refresh folds:

* `RAlignedFreeIdealLaneKnowledgeFor` holds at the ideal layouts on those span layouts: the
  bound for every state-restoration prover of the register's game, over a uniform permutation;
* `AlignedFreeIdealLaneHonestCertified`: for every permutation `σ`, some prover of that same
  game, with 72 restorations and `m + 2 · 73 ≤ 2^64` for its `m` queries, is accepted with
  valid certificates (`IdealLaneCertified`) with probability 1 on `σ`, for the claim of the
  run, whose final proof holds the accumulators of a run past its first refresh.

The honest prover is one prover for each permutation, with that permutation's hashes as data,
and it asks no query. -/
def V1RDirectCloseAlignedFreeIdealLaneHonest : Prop :=
  ∀ μ : AlignedMap, AtDeployed (V1RAlignedFreeIdealLaneHonestAt μ)

theorem v1RDirectCloseAlignedFreeIdealLaneHonest :
    V1RDirectCloseAlignedFreeIdealLaneHonest :=
  fun μ _ _ => v1RAlignedFreeIdealLaneHonestAt μ _ _ _

/-- The statement of `V1RDirectCloseAlignedFreeIdealLaneHonestTen` on one map, at a
parameter list, a seed and any five tags, for a block within the map's bound `tenRows`. -/
def V1RAlignedFreeIdealLaneHonestTenAt (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ tenRows μ →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ (s : AccShape) (host : Hosts μ s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        RAlignedFreeIdealLaneKnowledgeFor
            (rIdealLayout 10 ten_children params seed circuits B T (rIdealLaysTen spans) words) μ s host
            (rAlignedCube 10 ten_children params seed circuits B T
              (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words μ.tbase)
            (rAlignedTowerCube 10 ten_children params seed circuits B T
              (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words μ.tbase) ∧
          AlignedFreeIdealLaneHonestCertified 10 ten_children params seed circuits B T
            (rIdealLaysTen spans) words lat z0 (ω :: ωs) μ s host bound

theorem v1RAlignedFreeIdealLaneHonestTenAt (μ : AlignedMap) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedFreeIdealLaneHonestTenAt μ params seed T :=
  fun circuits B spans words fits block lat z0 ω ωs valid short s host hosted early bound
      hbound =>
    ⟨rAlignedFreeIdealLaneAt_ten μ params seed T circuits B _ words s host _ _ fits.1,
      rAlignedFreeSolvedIdeal_honest_ideal 10 ten_children params seed circuits B T words
        Params.TwoSlot.fits_ten (rIdeal_refresh_ten params seed circuits B T).2 (rIdeal_refresh_ten params seed circuits B T).1
        rIdealRestFits_ten spans fits lat z0 ω ωs valid short μ s host hosted early
        (rAlignedRoom_ideal 10 ten_children params seed circuits B T _ words μ.tbase (tenRows μ)
          332893 block (rIdeal_refresh_ten params seed circuits B T).2 (by
            have room := (alignedRows_fit μ).2.1
            omega))
        bound hbound⟩

/-- **The same with 10 children**, for a block within the map's bound `tenRows`. -/
def V1RDirectCloseAlignedFreeIdealLaneHonestTen : Prop :=
  ∀ μ : AlignedMap, AtDeployed (V1RAlignedFreeIdealLaneHonestTenAt μ)

theorem v1RDirectCloseAlignedFreeIdealLaneHonestTen :
    V1RDirectCloseAlignedFreeIdealLaneHonestTen :=
  fun μ _ _ => v1RAlignedFreeIdealLaneHonestTenAt μ _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.rAlignedMarkedIdeal_early
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.rAlignedFreeIdeal_game
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.rAlignedFreeSolvedIdeal_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.rAlignedFreeIdealLaneKnowledge_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.rAlignedFreeSolvedIdeal_ensures
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.rAlignedFreeSolvedIdeal_honest_prover_on
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.rAlignedFreeSolvedIdeal_honest_prover
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.rAlignedFreeIdealLaneAt_nine
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.rAlignedFreeIdealLaneAt_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.v1RDirectCloseAlignedFreeIdealLane
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.v1RDirectCloseAlignedFreeIdealLaneTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.rAlignedFreeSolvedIdeal_honest_ideal
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.v1RAlignedFreeIdealLaneHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.v1RDirectCloseAlignedFreeIdealLaneHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.v1RAlignedFreeIdealLaneHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeIdeal.v1RDirectCloseAlignedFreeIdealLaneHonestTen
