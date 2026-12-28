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

* `rAlignedMarked`, `rAlignedMarked_early`, `rAlignedFree`: **the first message with a table on
  an aligned map.**
* `rAlignedFree_table_free`: **every table of the map's blocks is the first table of a first
  message.**
* `rAlignedFree_off`: the first table is zero outside the map's blocks.
* `rAlignedFree_sound`, `rAlignedFree_restores`: **knowledge**, with the event and the bound
  of `rAlignedSolved`.
* `rAlignedFree_reads`, `rAlignedFree_accepted`: **the last check of the main sum-check at
  the final point of a path** takes `alignedValues` of the play's two committed tables, and an
  accepted path passes it.
* `early_cover_both`, `early_cover_one`, `rAlignedFree_early_both`, `rAlignedFree_early_one`:
  **the verifier's coefficient of the first table is a sum over five or four aligned blocks**
  that cover the cells read from it. No closed form of a block's part is stated.
* `rAlignedFreeRounds`, `rAlignedFreeWire`, `rAlignedFreeWire_keeps`,
  `rAlignedFreeWire_values`: **the output outside Akita's part as a function of a play's
  moves**, with the hosted kinds that have an accumulator.
* `rAlignedFree_output`, `alignedFree_at_measurement`: its bytes, one more than
  `AlignedMap.bytes`, and the totals at the measured ranges of Akita's part.

The declared words of a first message are in no committed table and in no output: no check of
the game reads them (`hiddenSolved_free_word`). They are part of the event alone, where the
query list of `rAlignedFree_restores` ties them to the root in the first table's cells.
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

section Cover

variable {E : Type} [Field E]

/-- The variables of the five aligned blocks that cover `2^25 + 664` cells from a multiple of
`2^25`. -/
def bothSizes : Fin 5 → ℕ := ![25, 9, 7, 4, 3]

/-- The numbers of those blocks, from cell `b · 2^25`. -/
def bothBlocks (b : ℕ) : Fin 5 → ℕ :=
  ![b, (b + 1) * 2 ^ 16, (b + 1) * 2 ^ 18 + 4, (b + 1) * 2 ^ 21 + 40, (b + 1) * 2 ^ 22 + 82]

/-- The variables of the four aligned blocks that cover `2^24 + 536` cells from a multiple of
`2^24`. -/
def oneSizes : Fin 4 → ℕ := ![24, 9, 4, 3]

/-- The numbers of those blocks, from cell `b · 2^24`. -/
def oneBlocks (b : ℕ) : Fin 4 → ℕ :=
  ![b, (b + 1) * 2 ^ 15, (b + 1) * 2 ^ 20 + 32, (b + 1) * 2 ^ 21 + 66]

/-- **Weights on the `2^25 + 664` cells from `b · 2^25` have, at a point, the value
`∑ c_j · g_j` over five aligned blocks** of `2^25`, 512, 128, 16 and 8 cells: `g_j` is the
value of block `j`'s table of the weights at the point's first coordinates, and `c_j` reads
no weight. -/
theorem early_cover_both (b : ℕ) (ρ : List E) (A : ℕ → Bool) (G : ℕ → E)
    (range : ∀ x, A x = decide (b * 2 ^ 25 ≤ x ∧ x < b * 2 ^ 25 + 2 ^ 25 + 664))
    (long : 25 ≤ ρ.length) :
    mle ρ (onCells A G) =
      ∑ j, mle (ρ.drop (bothSizes j)) (fun i => if i = bothBlocks b j then 1 else 0) *
        mle (ρ.take (bothSizes j)) (blockTable (bothSizes j) (bothBlocks b j) G) := by
  refine mle_onCells_cover ρ A G bothSizes (bothBlocks b) (fun j => ?_) (fun x j j' => ?_)
    fun x => ?_
  · fin_cases j <;> simp [bothSizes] <;> omega
  · fin_cases j <;> fin_cases j' <;> simp [bothSizes, bothBlocks] <;> omega
  · rw [range, decide_eq_true_eq]
    simp [Fin.exists_fin_succ, bothSizes, bothBlocks]
    omega

/-- **Weights on the `2^24 + 536` cells from `b · 2^24` have, at a point, the value
`∑ c_j · g_j` over four aligned blocks** of `2^24`, 512, 16 and 8 cells. -/
theorem early_cover_one (b : ℕ) (ρ : List E) (A : ℕ → Bool) (G : ℕ → E)
    (range : ∀ x, A x = decide (b * 2 ^ 24 ≤ x ∧ x < b * 2 ^ 24 + 2 ^ 24 + 536))
    (long : 24 ≤ ρ.length) :
    mle ρ (onCells A G) =
      ∑ j, mle (ρ.drop (oneSizes j)) (fun i => if i = oneBlocks b j then 1 else 0) *
        mle (ρ.take (oneSizes j)) (blockTable (oneSizes j) (oneBlocks b j) G) := by
  refine mle_onCells_cover ρ A G oneSizes (oneBlocks b) (fun j => ?_) (fun x j j' => ?_)
    fun x => ?_
  · fin_cases j <;> simp [oneSizes] <;> omega
  · fin_cases j <;> fin_cases j' <;> simp [oneSizes, oneBlocks] <;> omega
  · rw [range, decide_eq_true_eq]
    simp [Fin.exists_fin_succ, oneSizes, oneBlocks]
    omega

/-- A map that hosts both accumulators starts its first table at a multiple of `2^25`. -/
theorem both_fbase (μ : AlignedMap) (both : μ.most = 2) : μ.fbase / 2 ^ 25 * 2 ^ 25 = μ.fbase := by
  cases μ
  · decide
  · decide
  · exact absurd both (by decide)

/-- **The totals with the byte of the kinds present, at the measured range of Akita's part.**
With the most accumulators that the map hosts, the output of `rAlignedFreeWire` beside a
measured opening is

* 79,674 to 79,803 bytes with one block of `2^26` cells, 197 to 326 under 80,000;
* 79,663 to 79,782 bytes with two blocks of `2^25`, 218 to 337 under 80,000;
* 79,170 to 79,302 bytes with one accumulator, 698 to 830 under 80,000.

The count is at most 80,000 exactly when Akita's part is at most 75,938, 75,922 and 76,226.
The ranges of Akita's part are measurements and no Lean facts. -/
theorem alignedFree_at_measurement (μ : AlignedMap) (akita : ℕ) (lo : μ.measured.1 ≤ akita)
    (hi : akita ≤ μ.measured.2) :
    μ.bytes μ.most + 1 + akita ≤ 80000 ∧
      (μ = .oneBlock → 79674 ≤ μ.bytes μ.most + 1 + akita ∧
        μ.bytes μ.most + 1 + akita ≤ 79803 ∧ 197 ≤ 80000 - (μ.bytes μ.most + 1 + akita)) ∧
      (μ = .twoTables → 79663 ≤ μ.bytes μ.most + 1 + akita ∧
        μ.bytes μ.most + 1 + akita ≤ 79782 ∧ 218 ≤ 80000 - (μ.bytes μ.most + 1 + akita)) ∧
      (μ = .oneAccumulator → 79170 ≤ μ.bytes μ.most + 1 + akita ∧
        μ.bytes μ.most + 1 + akita ≤ 79302 ∧ 698 ≤ 80000 - (μ.bytes μ.most + 1 + akita)) ∧
      (AlignedMap.oneBlock.bytes 2 + 1 + akita ≤ 80000 ↔ akita ≤ 75938) ∧
      (AlignedMap.twoTables.bytes 2 + 1 + akita ≤ 80000 ↔ akita ≤ 75922) ∧
      (AlignedMap.oneAccumulator.bytes 1 + 1 + akita ≤ 80000 ↔ akita ≤ 76226) := by
  have one : AlignedMap.oneBlock.bytes 2 = 4061 := by decide
  have two : AlignedMap.twoTables.bytes 2 = 4077 := by decide
  have three : AlignedMap.oneAccumulator.bytes 1 = 3773 := by decide
  cases μ <;> simp only [AlignedMap.measured, AlignedMap.most] at lo hi ⊢ <;>
    rw [one, two, three] <;> simp <;> omega

end Cover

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
noncomputable def rAlignedMarked (s : AccShape) {fbase tbase : ℕ}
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
theorem rAlignedMarked_early (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedMarked children hK params seed circuits B T Ms lays words tags s bases cube ycube).First) {x : ℕ}
    (read : (rAlignedMarked children hK params seed circuits B T Ms lays words tags s bases cube ycube).cells f x = true) :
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
  (rAlignedMarked children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).within
    (fun x => decide (μ.fbase ≤ x ∧ x < μ.tbase)) fun f x read => by
      have inside := (rAlignedMarked_early children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube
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
  (rAlignedMarked children hK params seed circuits B T Ms lays words tags s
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

/-- **At the final point of a path of the game on a map, the last check takes the values of
`alignedValues`**: the main table's value at the point `ρ` of the main sum-check's challenges
and the value of each aligned block's table of the first table at the first `blockVars`
coordinates of `ρ`. The last check is the final claim against
`(∑ c_i · values (i + 1)) · g + values 0 · h`, where `c_i` reads no table and `g` and `h` are
the values at `ρ` of the combined weights on the cells read from the first table and on the
others, with the weights zero on the cells that hold nothing of an accumulator. -/
theorem rAlignedFree_reads (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (p : Path ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freeGame (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube)))
    {play : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).FreePlay (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube)}
    (moves : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freePlay (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube) p = some play) :
    ∃ last, (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freeLast (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube) p = some last ∧ last.run = play.run.main ∧
      last.point = List.ofFn play.run.main.coins ∧ last.point.length = 29 ∧
      last.accepts = decide (last.claim =
        (∑ i, mle (last.point.drop μ.blockVars) (fun j => if j = μ.blockAt i then 1 else 0) *
            alignedValues μ ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table play.first) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.main play.main)
              (last.point.take μ.blockVars) (last.point.drop μ.blockVars) i.succ) *
            mle last.point (onCells ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).cells play.first) (combinedG
              (fun c e => offCells ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).junk play.first) (last.forms c e))
              last.run.ω last.run.μ)) +
          alignedValues μ ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table play.first) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.main play.main)
              (last.point.take μ.blockVars) (last.point.drop μ.blockVars)
              (0 : Fin (μ.blockCount + 1)) *
            mle last.point (offCells ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).cells play.first) (combinedG
              (fun c e => offCells ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).junk play.first) (last.forms c e))
              last.run.ω last.run.μ))) := by
  obtain ⟨last, at', run, point, length, check⟩ :=
    (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freeLast_reads (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube) μ.blockVars μ.blockAt μ.blockAt_apart
      (show μ.blockVars ≤ 29 by cases μ <;> decide)
      (fun f x other => rAlignedFree_off children hK params seed circuits B T Ms lays words tags
        μ s host cube ycube f fun inside =>
          (not_exists.mpr other) ((μ.blocks_hold x).2.2.mpr inside)) p moves
  refine ⟨last, at', run, point, length, ?_⟩
  rw [check]
  unfold alignedValues
  rw [List.take_append_drop]
  rfl

/-- **An accepted path of the game on a map passes that last check.** -/
theorem rAlignedFree_accepted (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (p : Path ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freeGame (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube)))
    {t : (𝐑).CoinTranscript (rSpot tags) 𝐄} (accepted : Path.result _ p = some t) :
    ∃ play last, (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freePlay (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube) p = some play ∧ (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freeLast (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube) p = some last ∧
      last.accepts = true := by
  obtain ⟨play, moves, -⟩ := (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freePlay_accepted (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube) p accepted
  obtain ⟨last, at', ok⟩ := (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freeLast_accepted (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube) p accepted
  exact ⟨play, last, moves, at', ok⟩

/-- **The verifier's coefficient of the first table, with both accumulators, is a sum over
five aligned blocks.** At a point `ρ` the value of the combined weights on the cells read
from the first table is `∑ c_j · g_j` over the blocks of `2^25`, 512, 128, 16 and 8 cells
that cover the `2^25 + 664` cells from `fbase`: `c_j` reads no weight, and `g_j` is the value
at the first coordinates of `ρ` of block `j`'s table of the combined weights, zero on the
cells that hold nothing of an accumulator. No closed form of `g_j` is stated. -/
theorem rAlignedFree_early_both (μ : AlignedMap) (both : μ.most = 2)
    (host : Hosts μ bothAccumulatorsShape)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedFree children hK params seed circuits B T Ms lays words tags μ bothAccumulatorsShape host cube ycube).First)
    (G : Fin (rAlignedSolved children hK params seed circuits B T Ms lays words tags bothAccumulatorsShape (alignedMap_bases μ bothAccumulatorsShape host) cube ycube).split.base.lanes → Fin (rAlignedSolved children hK params seed circuits B T Ms lays words tags bothAccumulatorsShape (alignedMap_bases μ bothAccumulatorsShape host) cube ycube).split.base.values → ℕ → 𝐄) (ω ξ : 𝐄)
    (ρ : List 𝐄) (long : 25 ≤ ρ.length) :
    mle ρ (onCells ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ bothAccumulatorsShape host cube ycube).cells f)
        (combinedG (fun c e => offCells ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ bothAccumulatorsShape host cube ycube).junk f) (G c e)) ω ξ)) =
      ∑ j, mle (ρ.drop (bothSizes j))
          (fun i => if i = bothBlocks (μ.fbase / 2 ^ 25) j then 1 else 0) *
        mle (ρ.take (bothSizes j)) (blockTable (bothSizes j) (bothBlocks (μ.fbase / 2 ^ 25) j)
          (combinedG (fun c e => offCells ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ bothAccumulatorsShape host cube ycube).junk f) (G c e)) ω ξ)) := by
  have base := both_fbase μ both
  have width : firstWidth 21 bothAccumulatorsShape.hosted + 408 = 2 ^ 25 + 664 := by decide
  rw [(rAlignedFree children hK params seed circuits B T Ms lays words tags μ bothAccumulatorsShape host cube ycube).onCells_combined (fun f x read => (rAlignedMarked_early children hK params seed
    circuits B T Ms lays words tags bothAccumulatorsShape
    (alignedMap_bases μ bothAccumulatorsShape host) cube ycube f read).1) f G ω ξ]
  refine early_cover_both (μ.fbase / 2 ^ 25) ρ _ _ (fun x => ?_) long
  rw [rAlignedSolved_early children hK params seed circuits B T Ms lays words tags
    bothAccumulatorsShape (alignedMap_bases μ bothAccumulatorsShape host) cube ycube x, base,
    Nat.add_assoc, width, ← Nat.add_assoc]

/-- **The verifier's coefficient of the first table, with one accumulator, is a sum over
four aligned blocks** of `2^24`, 512, 16 and 8 cells that cover the `2^24 + 536` cells from
`fbase`, as `rAlignedFree_early_both`. -/
theorem rAlignedFree_early_one (host : Hosts .oneAccumulator oneAccumulatorShape)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedFree children hK params seed circuits B T Ms lays words tags .oneAccumulator oneAccumulatorShape host cube ycube).First)
    (G : Fin (rAlignedSolved children hK params seed circuits B T Ms lays words tags oneAccumulatorShape (alignedMap_bases .oneAccumulator oneAccumulatorShape host) cube ycube).split.base.lanes → Fin (rAlignedSolved children hK params seed circuits B T Ms lays words tags oneAccumulatorShape (alignedMap_bases .oneAccumulator oneAccumulatorShape host) cube ycube).split.base.values → ℕ → 𝐄) (ω ξ : 𝐄)
    (ρ : List 𝐄) (long : 24 ≤ ρ.length) :
    mle ρ (onCells ((rAlignedFree children hK params seed circuits B T Ms lays words tags .oneAccumulator oneAccumulatorShape host cube ycube).cells f)
        (combinedG (fun c e => offCells ((rAlignedFree children hK params seed circuits B T Ms lays words tags .oneAccumulator oneAccumulatorShape host cube ycube).junk f) (G c e)) ω ξ)) =
      ∑ j, mle (ρ.drop (oneSizes j)) (fun i => if i = oneBlocks 18 j then 1 else 0) *
        mle (ρ.take (oneSizes j)) (blockTable (oneSizes j) (oneBlocks 18 j)
          (combinedG (fun c e => offCells ((rAlignedFree children hK params seed circuits B T Ms lays words tags .oneAccumulator oneAccumulatorShape host cube ycube).junk f) (G c e)) ω ξ)) := by
  have width : firstWidth 21 oneAccumulatorShape.hosted + 408 = 2 ^ 24 + 536 := by decide
  have base : AlignedMap.oneAccumulator.fbase = 18 * 2 ^ 24 := by decide
  rw [(rAlignedFree children hK params seed circuits B T Ms lays words tags .oneAccumulator oneAccumulatorShape host cube ycube).onCells_combined (fun f x read => (rAlignedMarked_early children hK params seed
    circuits B T Ms lays words tags oneAccumulatorShape
    (alignedMap_bases .oneAccumulator oneAccumulatorShape host) cube ycube f read).1) f G ω ξ]
  refine early_cover_one 18 ρ _ _ (fun x => ?_) long
  rw [rAlignedSolved_early children hK params seed circuits B T Ms lays words tags
    oneAccumulatorShape (alignedMap_bases .oneAccumulator oneAccumulatorShape host) cube ycube x,
    base, Nat.add_assoc, width, ← Nat.add_assoc]

/-- **The messages of the two phases of the sum-check of a play**, each message as the
elements of the opening field that the output holds. -/
noncomputable def rAlignedFreeRounds (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (play : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).FreePlay (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube)) :
    (Fin (solvedPointsShape s.hosted).headRounds →
        Fin (solvedPointsShape s.hosted).headElements → 𝐄) ×
      (Fin (solvedPointsShape s.hosted).tailRounds →
        Fin (solvedPointsShape s.hosted).tailElements → 𝐄) :=
  (play.run.headMsgs, play.run.tailMsgs)

/-- **The output outside Akita's part of a play of the game on a map**: a function of the
play's moves and of the frame's bytes. It holds which hosted kinds have an accumulator, and
the output of `AlignedWire`: of the first message the statement and `η` of each hosted
accumulator, of the main message the depths, each in `ℤ_q`, every message of the sum-check's
two phases with the element between them, the message of values, every message of the main
sum-check, and `alignedValues` of the play's two committed tables at the main sum-check's
final point. -/
noncomputable def rAlignedFreeWire (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (frame : (Fin 5 → Fin 256) × (Fin 8 → Fin 256) × (Fin 8 → Fin 256))
    (play : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).FreePlay (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube)) :
    (Fin s.hosted → Bool) × AlignedWire (ZMod Q) 𝐄 (solvedPointsShape s.hosted) μ.committed :=
  (fun i => (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).first (kindAt i)).isSome,
    { header := frame.1
      values := alignedValues μ ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table play.first) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.main play.main)
        ((List.ofFn play.run.main.coins).take μ.blockVars)
        ((List.ofFn play.run.main.coins).drop μ.blockVars)
      openingLength := frame.2.1
      mainCount := frame.2.2
      outside :=
        { steps := (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).steps : ZMod Q)
          z0 := ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).z0
          zn := ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).zn
          shown := fun i => (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).shown ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first) play.main).get (kindAt i) :
            ZMod Q)
          accs := fun i => etaCoords
            (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).first (kindAt i))
          headRounds := (rAlignedFreeRounds children hK params seed circuits B T Ms lays words tags μ s host cube ycube play).1
          hint := play.run.hint
          tailRounds := (rAlignedFreeRounds children hK params seed circuits B T Ms lays words tags μ s host cube ycube play).2
          named := Fintype.equivOfCardEq (α := SolvedNamed 2 s.hosted)
            (β := Fin (solvedPointsShape s.hosted).named → 𝐄)
            (by rw [solvedNamed_card, Fintype.card_fun, Fintype.card_fin,
              solvedPointsShape_named])
            play.run.sent
          mainRounds := play.run.main.msgs } })

/-- **The output keeps what the verifier reads of a play.** Two plays of the game on a map
with one output have the same frame, the same hosted kinds with an accumulator and the same
`η` of each, the same messages of the two phases, the same element between them, the same
message of values, the same messages of the main sum-check and the same values of the
committed tables. Their statements and depths are the same in `ℤ_q`. The committed tables,
the declared words and the challenges are no part of the output. -/
theorem rAlignedFreeWire_keeps (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (frame frame' : (Fin 5 → Fin 256) × (Fin 8 → Fin 256) × (Fin 8 → Fin 256))
    (play play' : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).FreePlay (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube))
    (same : rAlignedFreeWire children hK params seed circuits B T Ms lays words tags μ s host
        cube ycube frame play =
      rAlignedFreeWire children hK params seed circuits B T Ms lays words tags μ s host
        cube ycube frame' play') :
    frame = frame' ∧
      (∀ i : Fin s.hosted,
        (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).first (kindAt i)).map (fun entry => entry.1.claim.η) =
          (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first)).first (kindAt i)).map
            (fun entry => entry.1.claim.η)) ∧
      rAlignedFreeRounds children hK params seed circuits B T Ms lays words tags μ s host cube ycube play =
        rAlignedFreeRounds children hK params seed circuits B T Ms lays words tags μ s host cube ycube play' ∧
      play.run.hint = play'.run.hint ∧
      play.run.sent = play'.run.sent ∧ play.run.main.msgs = play'.run.main.msgs ∧
      alignedValues μ ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table play.first) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.main play.main)
          ((List.ofFn play.run.main.coins).take μ.blockVars)
          ((List.ofFn play.run.main.coins).drop μ.blockVars) =
        alignedValues μ ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table play'.first) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.main play'.main)
          ((List.ofFn play'.run.main.coins).take μ.blockVars)
          ((List.ofFn play'.run.main.coins).drop μ.blockVars) ∧
      (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).steps : ZMod Q) =
        ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first)).steps ∧
      ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).z0 = ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first)).z0 ∧
      ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).zn = ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first)).zn ∧
      ∀ kind, ((((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).shown ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first) play.main).get kind : ℕ) : ZMod Q) =
        (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).shown ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first) play'.main).get kind : ℕ) := by
  have wire := congrArg Prod.snd same
  have outside := congrArg AlignedWire.outside wire
  refine ⟨Prod.ext (congrArg AlignedWire.header wire)
      (Prod.ext (congrArg AlignedWire.openingLength wire) (congrArg AlignedWire.mainCount wire)),
    fun i => ?_, Prod.ext (congrArg SplitOutside.headRounds outside)
      (congrArg SplitOutside.tailRounds outside), congrArg SplitOutside.hint outside,
    (Equiv.injective _) (congrArg SplitOutside.named outside),
    congrArg SplitOutside.mainRounds outside, congrArg AlignedWire.values wire,
    congrArg SplitOutside.steps outside, congrArg SplitOutside.z0 outside,
    congrArg SplitOutside.zn outside, fun kind => ?_⟩
  · have present := congrFun (congrArg Prod.fst same) i
    have eta := congrFun (congrArg SplitOutside.accs outside) i
    change Option.isSome _ = Option.isSome _ at present
    change etaCoords _ = etaCoords _ at eta
    cases one : ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).first (kindAt i) <;>
      cases other : ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first)).first (kindAt i) <;>
      rw [one, other] at present eta
    · cases present
    · cases present
    · exact congrArg some (Fq4.coordEquiv.injective eta)
  · have depth := congrFun (congrArg SplitOutside.shown outside)
      ⟨kindIndex kind, kindIndex_lt_two kind⟩
    simpa only [rAlignedFreeWire, kindAt_kindIndex] using depth

/-- **The output of a play on a map fits the map's bytes and one more.** The outputs with `a`
accumulators, at most two, number at most `256 ^ (μ.bytes a + 1)`: the byte past
`AlignedWire` holds which hosted kinds have an accumulator. That is 4,062 bytes with one
block of `2^26` cells, 4,078 with two blocks of `2^25` and 3,774 with one accumulator. -/
theorem rAlignedFree_output (μ : AlignedMap) (a : ℕ) (few : a ≤ 2) :
    Fintype.card ((Fin a → Bool) ×
        AlignedWire (ZMod Q) 𝐄 (solvedPointsShape a) μ.committed) ≤ 256 ^ (μ.bytes a + 1) ∧
      μ.bytes a + 1 = (429 + 36 * a) * 8 + (22 + 16 * μ.committed) ∧
      AlignedMap.oneBlock.bytes 2 + 1 = 4062 ∧ AlignedMap.twoTables.bytes 2 + 1 = 4078 ∧
      AlignedMap.oneAccumulator.bytes 1 + 1 = 3774 := by
  refine ⟨?_, by rw [(μ.bytes_eq a).1]; omega, by decide, by decide, by decide⟩
  rw [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, Fintype.card_bool, pow_succ,
    Nat.mul_comm]
  exact Nat.mul_le_mul (rAlignedSolved_wire a μ.committed).2.1
    ((Nat.pow_le_pow_right (by norm_num) few).trans (by norm_num))

/-- **The values of the output are the values that the last check of the play's path takes**:
`alignedValues` of the play's two committed tables at the final point of the path's main
sum-check. -/
theorem rAlignedFreeWire_values (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (frame : (Fin 5 → Fin 256) × (Fin 8 → Fin 256) × (Fin 8 → Fin 256))
    (p : Path ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freeGame (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube)))
    {play : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).FreePlay (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube)}
    (moves : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freePlay (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube) p = some play) :
    ∃ last, (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).freeLast (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube) p = some last ∧
      (rAlignedFreeWire children hK params seed circuits B T Ms lays words tags μ s host cube ycube frame play).2.values =
        alignedValues μ ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table play.first) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.main play.main)
          (last.point.take μ.blockVars) (last.point.drop μ.blockVars) := by
  obtain ⟨last, at', -, point, -⟩ := rAlignedFree_reads children hK params seed circuits B T Ms lays words tags μ s host cube ycube p moves
  exact ⟨last, at', by rw [point]; rfl⟩

end Scheme

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedMarked_early
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_table_free
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_off
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_restores
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.early_cover_both
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.early_cover_one
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_reads
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_accepted
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_early_both
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_early_one
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.both_fbase
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.alignedFree_at_measurement
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFreeWire_keeps
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFree_output
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree.rAlignedFreeWire_values
