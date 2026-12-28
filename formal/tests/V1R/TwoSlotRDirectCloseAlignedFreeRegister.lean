import tests.V1R.TwoSlotRDirectCloseAlignedFree
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.PointPublic
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the game on any first table of the aligned blocks is the
game of a register

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

`rAlignedFree` is the first message with a table on an aligned map, and
`Solved.freeGame` of `rAlignedSolved` on it is the game that section 21 counts. Here that
game is the game of a register `Solved` (`rAlignedFreeSolved`), on the setup whose table is
the two committed tables (`rAlignedFreeSetup`). Every theorem about a register `Solved`
applies to it.

* `rAlignedPublic`: the cells with no weight as a function of the view: the cells from
  `fbase` that the setup takes from the first message, less those of the hosted kinds whose
  accumulator the view holds.
* `rAlignedFreeSetup`, `rAlignedFreeSolved`: **the setup and the register.**
* `rAlignedFree_game`: **the game on any first table of the blocks is the register's game.**
* `rAlignedFreeSolved_group`, `rAlignedFreeSolved_table_free`: **the table committed with
  its first message is the message's table on the blocks, and every table of the blocks is
  one.**
* `rAlignedFreeSolved_fits`: its draws fit `2^−119`.
* `rAlignedFreeSolved_blind`: its verifier's parts read no point.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree
  ProtogaLattice.Compression.Lib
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
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T
set_option quotPrecheck false in
local notation "𝐖" => closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134

local notation "𝐄" => Fq2 Q 2

/-- **The cells of `rAlignedFree` with no weight, as a function of the view.** -/
noncomputable def rAlignedPublic (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).Public :=
  ((pointPublic 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags) (hq := rSpot_queries tags)
    (rAlignedAccSizes children hK params seed circuits B T Ms lays words s (alignedMap_bases μ s host))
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

/-- **The setup whose table is the two committed tables of the game on any first table**: its
first message is a `TableFirst`. -/
noncomputable def rAlignedFreeSetup (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :=
  (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).setup
    (rAlignedPublic children hK params seed circuits B T Ms lays words tags μ s host cube ycube)

/-- **The register on any first table of the aligned blocks.** -/
noncomputable def rAlignedFreeSolved (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (rAlignedFreeSetup children hK params seed circuits B T Ms lays words tags μ s host cube ycube).Solved :=
  (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freed
    (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube)
    (rAlignedPublic children hK params seed circuits B T Ms lays words tags μ s host cube ycube)

/-- **The game on any first table of the aligned blocks is the register's game**, as a
tree. -/
theorem rAlignedFree_game (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freeGame
        (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube) =
      (rAlignedFreeSolved children hK params seed circuits B T Ms lays words tags μ s host cube ycube).game :=
  DirectCloseCoin.Solved.freeGame_eq _ _ _

/-- **The table committed with the register's first message is the message's table on the
map's blocks**, and zero outside them. -/
theorem rAlignedFreeSolved_group (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : TableFirst (𝐑).types.State 2 25) :
    (rAlignedFreeSolved children hK params seed circuits B T Ms lays words tags μ s host cube ycube).groups.group f =
      (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table f :=
  rfl

/-- **Every table of the map's aligned blocks is the table committed with a first message of
the register**, with any statement, any kinds present with any `η`s, and any declared
words. -/
theorem rAlignedFreeSolved_table_free (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (steps : ℕ) (z0 zn : (𝐑).types.State) (present : CircuitKind → Option (Fq4 Q 2))
    (word : CircuitKind → (Fin 25 → Bool) → Fq4 Q 2) (W : ℕ → ZMod Q) :
    ∃ f : TableFirst (𝐑).types.State 2 25,
      f.steps = steps ∧ f.z0 = z0 ∧ f.zn = zn ∧ f.present = present ∧ f.word = word ∧
      ∀ x, μ.fbase ≤ x → x < μ.tbase →
        (rAlignedFreeSolved children hK params seed circuits B T Ms lays words tags μ s host cube ycube).groups.group f x =
          algebraMap (ZMod Q) 𝐄 (W x) := by
  obtain ⟨f, steps, z0, zn, present, word, cells, -⟩ :=
    rAlignedFree_table_free children hK params seed circuits B T Ms lays words tags μ s host cube ycube
      steps z0 zn present word W
  exact ⟨f, steps, z0, zn, present, word, cells⟩

/-- **The register's draws fit** with error at most `2^−119`: they have the sizes of
`rAlignedSolved`'s. -/
theorem rAlignedFreeSolved_fits (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (rAlignedFreeSolved children hK params seed circuits B T Ms lays words params μ s host cube
      ycube).split.base.Fits (1 / 2 ^ 119) :=
  DirectCloseCoin.Sided.freed_fits
    (rAlignedSolved_fits children hK params seed circuits B T Ms lays words s (alignedMap_bases μ s host) cube ycube)

/-- **The mask reads which kinds the view holds, and no point.** -/
theorem rAlignedPublic_blind (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V V' : (𝐑).CompactView (rSpot tags) (Slots ℕ) 𝐄) (same : V.hide = V'.hide) :
    (rAlignedPublic children hK params seed circuits B T Ms lays words tags μ s host cube ycube).mask V =
      (rAlignedPublic children hK params seed circuits B T Ms lays words tags μ s host cube ycube).mask V' := by
  have held : (fun kind => (V.accs kind).isSome) = fun kind => (V'.accs kind).isSome :=
    funext fun kind => (CompactView.hide_isSome V kind).symm.trans
      ((congrArg (fun W : (𝐑).CompactView (rSpot tags) (Slots ℕ) 𝐄 => (W.accs kind).isSome)
        same).trans (CompactView.hide_isSome V' kind))
  funext x
  change unreadCells _ (freeCell _ _ _ _ _ _ _ fun kind => (V.accs kind).isSome) _ =
    unreadCells _ (freeCell _ _ _ _ _ _ _ fun kind => (V'.accs kind).isSome) _
  rw [held]

/-- **The verifier's parts of the register read no point.** Two views with the same statement,
depths, positions, challenges, kinds held and `η`s, whatever their `α`s and `τ`s, have the same
batch, weights, forms, sent values, claimed values and ends. -/
theorem rAlignedFreeSolved_blind (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V V' : (𝐑).CompactView (rSpot tags) (Slots ℕ) 𝐄) (same : V.hide = V'.hide) :
    let D := rAlignedFreeSolved children hK params seed circuits B T Ms lays words tags μ s host cube ycube
    D.split.base.batch V = D.split.base.batch V' ∧
      D.split.base.weights V = D.split.base.weights V' ∧
      D.split.base.forms V = D.split.base.forms V' ∧ D.sent V = D.sent V' ∧
      D.split.base.claimed V = D.split.base.claimed V' ∧
      D.split.base.sideEnd V = D.split.base.sideEnd V' := by
  obtain ⟨batch, weights, forms, sent, claimed, ends⟩ :=
    rAlignedSolved_blind children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube V V' same
  have mask := rAlignedPublic_blind children hK params seed circuits B T Ms lays words tags μ s host cube ycube V V' same
  refine ⟨batch, ?_, ?_, sent, claimed, ends⟩
  · exact congrArg₂ (fun (mask : ℕ → Bool) (U : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → ℕ →
      ℕ → 𝐄) => fun c e i => offCells mask (U c e i)) mask weights
  · exact congrArg₂ (fun (mask : ℕ → Bool) (U : List 𝐄 → Fin (8 + (3 + 2) + (2 + (3 + 3))) →
      Fin 4 → ℕ → 𝐄) => fun at' c e => offCells mask (U at' c e)) mask forms

end Scheme

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister.rAlignedFree_game
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister.rAlignedFreeSolved_group
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister.rAlignedFreeSolved_table_free
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister.rAlignedFreeSolved_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister.rAlignedPublic_blind
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister.rAlignedFreeSolved_blind
