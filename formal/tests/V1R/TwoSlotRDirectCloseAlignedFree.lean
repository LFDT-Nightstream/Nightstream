import tests.V1R.TwoSlotRDirectCloseAlignedGroups
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.PointFree
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the game whose first committed table is any table of the
aligned blocks

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 21.

In the game of `rAlignedSolved` the table committed with the first message is the cells of
accumulators that the message holds. Here the first message holds a table of its own
(`TableFirst`), and the committed table is that table on the aligned blocks of the map: every
table of the blocks is the first table of a first message. The accumulators that the
statement of knowledge is about are read from the table's cells (`pointFree`), and the
verifier's weights are zero at the cells of the blocks that hold nothing of an accumulator.

* `rAlignedCells`, `rAlignedCells_early`, `rAlignedFree`: **the first message with a table on
  an aligned map.**
* `rAlignedFree_table_free`: **every table of the map's blocks is the first table of a first
  message.**
* `rAlignedFree_off`: the first table is zero outside the map's blocks.
* `rAlignedFree_sound`, `rAlignedFree_restores`: **knowledge**, with the event and the bound
  of `rAlignedSolved`.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree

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

/-- **The first message with a table at variant R's sizes, on the bases of an aligned map**:
`pointFree` with the points' cells exchanged with the cells after the first table, as the
setup's. The cells read are a run from `fbase`. -/
noncomputable def rAlignedCells (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube ycube).groups.Free :=
  (pointFree 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags) (hq := rSpot_queries tags)
    (rAlignedAccSizes children hK params seed circuits B T Ms lays words s bases)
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
theorem rAlignedCells_early (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedCells children hK params seed circuits B T Ms lays words tags s bases cube ycube).First) {x : ℕ}
    (read : (rAlignedCells children hK params seed circuits B T Ms lays words tags s bases cube ycube).cells f x = true) :
    (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube ycube).groups.early x = true ∧
      fbase ≤ x ∧ x < fbase + firstWidth 21 s.hosted + 408 := by
  have early : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube ycube).groups.early x = true :=
    pointFree_cells_early 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags)
      (hq := rSpot_queries tags)
      (rAlignedAccSizes children hK params seed circuits B T Ms lays words s bases)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2 s.le f read
  exact ⟨early, of_decide_eq_true ((rAlignedSolved_early children hK params seed circuits B T Ms lays words tags s bases cube ycube
    x).symm.trans early)⟩

/-- **The first message with a table on an aligned map.** The committed table is the
message's table on the map's aligned blocks, the cells from `fbase` to `tbase`, and no cell
outside them. -/
noncomputable def rAlignedFree (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.Free :=
  (rAlignedCells children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).within
    (fun x => decide (μ.fbase ≤ x ∧ x < μ.tbase)) fun f x read => by
      have inside := (rAlignedCells_early children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube
        f read).2
      have group := (alignedMap_bases μ s host).group
      exact decide_eq_true ⟨inside.1, by omega⟩

/-- **Every table of the map's aligned blocks is the first table of a first message**, with
any statement, any kinds present with any `η`s, and any declared words: for a table `W` of
cells of `ℤ_q`, the committed table of that message holds `W`'s cell at every cell of the
blocks. -/
theorem rAlignedFree_table_free (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (steps : ℕ) (z0 zn : (𝐑).types.State) (present : CircuitKind → Option (Fq4 Q 2))
    (word : CircuitKind → (Fin 25 → Bool) → Fq4 Q 2) (W : ℕ → ZMod Q) :
    ∃ f : TableFirst (𝐑).types.State 2 25,
      f.steps = steps ∧ f.z0 = z0 ∧ f.zn = zn ∧ f.present = present ∧ f.word = word ∧
      (∀ x, μ.fbase ≤ x → x < μ.tbase →
        (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table f x = algebraMap (ZMod Q) 𝐄 (W x)) ∧
      ∀ (i : Fin μ.blockCount) (y : ℕ), y < 2 ^ μ.blockVars →
        blockTable μ.blockVars (μ.blockAt i)
            ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table f) y =
          algebraMap (ZMod Q) 𝐄 (W (y + 2 ^ μ.blockVars * μ.blockAt i)) := by
  let σ := swapCells (𝐖) (μ.fbase + firstWidth 21 s.hosted) (2 * pointWidth (6 + 20) 25)
  have twice : ∀ x, σ (σ x) = x :=
    swapCells_involutive (rAligned_apart T s (alignedMap_bases μ s host))
  have cells : ∀ x, μ.fbase ≤ x → x < μ.tbase →
      (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table
        ⟨steps, z0, zn, present, word, fun y => W (σ y)⟩ x = algebraMap (ZMod Q) 𝐄 (W x) :=
    fun x lo hi => by
      change (if decide (μ.fbase ≤ x ∧ x < μ.tbase) = true then
        algebraMap (ZMod Q) 𝐄 (W (σ (σ x))) else 0) = _
      rw [ite_eq_left (decide_eq_true ⟨lo, hi⟩), twice]
  refine ⟨⟨steps, z0, zn, present, word, fun y => W (σ y)⟩, rfl, rfl, rfl, rfl, rfl, cells,
    fun i y small => ?_⟩
  have held := ((μ.blocks_hold (y + 2 ^ μ.blockVars * μ.blockAt i)).2.2).mp ⟨i, by
    rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt small, zero_add]⟩
  exact cells _ held.1 held.2

/-- **The first table is zero outside the map's blocks.** -/
theorem rAlignedFree_off (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).First) {x : ℕ}
    (outside : ¬(μ.fbase ≤ x ∧ x < μ.tbase)) :
    (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table f x = 0 :=
  (rAlignedCells children hK params seed circuits B T Ms lays words tags s
    (alignedMap_bases μ s host) cube ycube).within_off _ _ f (decide_eq_false outside)

/-- **Knowledge of the game whose first committed table is any table of the map's blocks,
with ideal openings.** In the state-restoration experiment with `queries` restorations,
against every strategy of the prover, the verifier accepts a transcript without the relaxed
predicate on Poseidon2 at the drawn elements, or without the spot check against the declared
word, with probability at most `queries / 2^119`. The transcript's accumulators are those
read from the cells of the committed table. The event and the bound are those of
`RAlignedSolvedAt`. -/
theorem rAlignedFree_sound (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (st : Strategy (Option (Option ((𝐑).CoinTranscript (rSpot params) 𝐄)))) (queries : ℕ) :
    prob st (restore ((rAlignedSolved children hK params seed circuits B T Ms lays words params s (alignedMap_bases μ s host) cube
        ycube).freeGame (rAlignedFree children hK params seed circuits B T Ms lays words params μ s host cube ycube)) queries [])
      (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
        (𝐑).DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists t.close.claim ∧
          SpotChecked t) ≤ queries * (1 / 2 ^ 119) :=
  DirectCloseCoin.Solved.free_sound _ _ (fun _ _ opened => opened)
    (rAlignedSolved_fits children hK params seed circuits B T Ms lays words s (alignedMap_bases μ s host) cube ycube)
    (fun _ => ZMod.val_injective Q)
    (fun _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x) st queries

/-- **The composition on one oracle for the game whose first committed table is any table**:
the statement of `rAlignedSolved_restores`, with the same event and the same number. -/
theorem rAlignedFree_restores (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) {Y : Type}
    {O' : RoK.PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4}
    (res : Y → Option (Option ((𝐑).CoinTranscript (rSpot params) 𝐄)))
    {I : Interaction (RoK.PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) Y}
    {queries : ℕ}
    (run : Interaction.Restores O' res
      ((rAlignedSolved children hK params seed circuits B T Ms lays words params s (alignedMap_bases μ s host) cube ycube).withLog.freeGame
        (rAlignedFree children hK params seed circuits B T Ms lays words params μ s host cube ycube).withLog)
      ((rAlignedSolved children hK params seed circuits B T Ms lays words params s (alignedMap_bases μ s host) cube ycube).FreeLogLegal
        (rAlignedFree children hK params seed circuits B T Ms lays words params μ s host cube ycube))
      [] queries [] I)
    (Fails : List (RoK.PermQuery (RoK.Block (ZMod Q) 12 4) × RoK.Block (ZMod Q) 12 4) → Y →
      Prop) :
    Interaction.prob O' I Fails ≤ queries * (1 / 2 ^ 119) +
      Interaction.prob O' I fun tr y => (∀ b, res y = some b →
        (∀ t, b = some t →
          (𝐑).DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
              t.close.claim ∧ SpotChecked t) ∧
        ∀ t, b = some t → WordAnchored tr t) ∧ Fails tr y :=
  DirectCloseCoin.Solved.free_restores_le_add_on _ _ (fun _ _ opened => opened)
    (rAlignedSolved_fits children hK params seed circuits B T Ms lays words s (alignedMap_bases μ s host) cube ycube)
    (fun _ => ZMod.val_injective Q)
    (fun _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x) res run Fails

end Scheme

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedCells_early
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_table_free
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_off
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_restores
