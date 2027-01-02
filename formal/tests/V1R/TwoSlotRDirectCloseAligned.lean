import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenMoved
import tests.V1R.TwoSlotRDirectCloseHiddenCells
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the cells committed before the challenges in aligned blocks

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 15. In the
cell map of `rHidden` the cells committed before the challenges are two runs far apart: the
408 cells of the points after the closing lane's input columns, and the first table from cell
`131 · 2^21`. Here they are one run, the first table and then the points, from a cell `fbase`
that is a multiple of a power of two, and every cell that the main message fills is outside
the block of that many cells from `fbase`.

The map has two parameters: `fbase`, where the first table starts, and `tbase`, where the
trees start. Three choices are used.

| Map | `fbase` | `tbase` | The cells before the challenges are in |
|---|---|---|---|
| Both accumulators, one block | `160 · 2^21` | `192 · 2^21` | one aligned block of `2^26` cells |
| Both accumulators, two tables | `144 · 2^21` | `176 · 2^21` | two aligned blocks of `2^25` |
| One accumulator | `144 · 2^21` | `160 · 2^21` | one aligned block of `2^25` cells |

The setup is `pointSetup` at these bases with the points' cells exchanged with the 408 cells
after the first table (`DirectCloseCoin.moved`, `swapPerm`), and the register is
`hiddenRegister` on it (`Sided.moved`).

* `AlignedBases`, `bothBlockBases`, `bothTablesBases`, `oneBlockBases`: the bases.
* `alignedBefore`, `alignedAfter`, `alignedRanges`, `alignedRanges_eq`, `ordered_apart`,
  `alignedRanges_apart`, `alignedRanges_disjoint`: **the cell map**: its ranges are pairwise
  apart and inside the `2^29` cells.
* `aligned_holds`, `aligned_excludes`, `aligned_starts`: **alignment**: the cells committed
  before the challenges are inside the block and no other range of the map meets it.
* `rAlignedAccSizes`, `rAlignedHiddenSizes`, `rAlignedTreeSizes`: the layout's sizes.
* `rAlignedSetup`, `rAligned`: **the setup and the register.**
* `rAligned_before`, `rAligned_after`: **which cells the first message fixes**: the table at a
  cell of the first table or of the points is the same for every main message, and at every
  other cell it is the same for every first message.
* `rAligned_sizes`, `rAligned_fits`, `rAligned_lossless`, `rAligned_sound`,
  `rAligned_restores`: its sizes, and **knowledge with the bound of `rHidden`.**
* `rAlignedCells`, `rAlignedCells_nine`, `rAlignedCells_ten`, `aligned_bounds`: **the cube
  cells end inside the `2^29` cells** for a block with a bounded number of rows whose seventh
  form is written.
* `aligned_measured`: the measured blocks' rows with a seventh power are within every bound.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAligned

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
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-! ## The bases and the cell map -/

/-- **The bases of an aligned map** with `a` accumulators: the first table starts at `fbase`,
after the step slots, the 408 cells of the points follow it, the trees start at `tbase` after
them, and the trees' `2^19` cells are inside the `2^29`. -/
structure AlignedBases (a fbase tbase : ℕ) : Prop where
  slots : 131 * 2 ^ 21 ≤ fbase
  group : fbase + firstWidth 21 a + 408 ≤ tbase
  trees : tbase + 2 ^ 19 ≤ 2 ^ 29

/-- **Both accumulators, one aligned block of `2^26` cells**, at every shape: the first table
from `160 · 2^21` and the trees from `192 · 2^21`. -/
theorem bothBlockBases (s : AccShape) : AlignedBases s.hosted (160 * 2 ^ 21) (192 * 2 ^ 21) := by
  have hosted := s.le
  refine ⟨by norm_num, ?_, by norm_num⟩
  unfold firstWidth
  omega

/-- **Both accumulators, two aligned blocks of `2^25` cells**, at every shape: the first table
from `144 · 2^21` and the trees from `176 · 2^21`. -/
theorem bothTablesBases (s : AccShape) :
    AlignedBases s.hosted (144 * 2 ^ 21) (176 * 2 ^ 21) := by
  have hosted := s.le
  refine ⟨by norm_num, ?_, by norm_num⟩
  unfold firstWidth
  omega

/-- **One accumulator, one aligned block of `2^25` cells**: the first table from `144 · 2^21`
and the trees from `160 · 2^21`. -/
theorem oneBlockBases (s : AccShape) (one : s.hosted ≤ 1) :
    AlignedBases s.hosted (144 * 2 ^ 21) (160 * 2 ^ 21) := by
  refine ⟨by norm_num, ?_, by norm_num⟩
  unfold firstWidth
  omega

/-- **The ranges of cells that the first message fixes**, each from its first cell to the cell
after its last: the first table, then the 408 cells of the two kinds' points. -/
def alignedBefore (a fbase : ℕ) : List (ℕ × ℕ) :=
  [(fbase, fbase + firstWidth 21 a), (fbase + firstWidth 21 a, fbase + firstWidth 21 a + 408)]

/-- **The ranges of cells that the main message fills**, with `cubes` cells of the cube lanes
and `light` and `refresh` cells of the two kinds' tower cubes:

0. the lane's 57,768 input columns;
1. the 408 cells that the points' cells are exchanged with, which no row reads;
2. the lane's 860,880 own columns;
3. the 268 cells of the drawn positions;
4. the 130 step slots of `2^21` cells;
5. the eight trees of the points;
6. the cube lanes' cells;
7. the light kind's tower cubes;
8. the refresh kind's tower cubes. -/
def alignedAfter (tbase cubes light refresh : ℕ) : List (ℕ × ℕ) :=
  [(0, 57768), (57768, 58176), (58176, 919056), (2 ^ 20, 2 ^ 20 + 268),
    (2 ^ 21, 131 * 2 ^ 21), (tbase, tbase + 2 ^ 19), (tbase + 2 ^ 19, tbase + 2 ^ 19 + cubes),
    (tbase + 2 ^ 19 + cubes, tbase + 2 ^ 19 + cubes + light),
    (tbase + 2 ^ 19 + cubes + light, tbase + 2 ^ 19 + cubes + light + refresh)]

/-- **The cell map in the order of its cells**: the main message's five ranges before the
first table, the first message's two ranges, and the main message's four ranges from the
trees. -/
def alignedRanges (a fbase tbase cubes light refresh : ℕ) : List (ℕ × ℕ) :=
  [(0, 57768), (57768, 58176), (58176, 919056), (2 ^ 20, 2 ^ 20 + 268),
    (2 ^ 21, 131 * 2 ^ 21), (fbase, fbase + firstWidth 21 a),
    (fbase + firstWidth 21 a, fbase + firstWidth 21 a + 408), (tbase, tbase + 2 ^ 19),
    (tbase + 2 ^ 19, tbase + 2 ^ 19 + cubes),
    (tbase + 2 ^ 19 + cubes, tbase + 2 ^ 19 + cubes + light),
    (tbase + 2 ^ 19 + cubes + light, tbase + 2 ^ 19 + cubes + light + refresh)]

/-- **The cell map is the ranges of the first message among those of the main message.** -/
theorem alignedRanges_eq (a fbase tbase cubes light refresh : ℕ) :
    alignedRanges a fbase tbase cubes light refresh =
      (alignedAfter tbase cubes light refresh).take 5 ++ alignedBefore a fbase ++
        (alignedAfter tbase cubes light refresh).drop 5 :=
  rfl

/-- **Ranges in which each ends no later than the next starts, and each from the second on
starts no later than it ends, are pairwise apart.** -/
theorem ordered_apart (l : List (ℕ × ℕ))
    (chain : l.IsChain fun s t => s.2 ≤ t.1 ∧ t.1 ≤ t.2) : l.Pairwise fun s t => s.2 ≤ t.1 := by
  have trans : IsTrans (ℕ × ℕ) (fun s t => s.2 ≤ t.1 ∧ t.1 ≤ t.2) :=
    ⟨fun _ _ _ ab bc => ⟨ab.1.trans (ab.2.trans bc.1), bc.2⟩⟩
  exact (List.isChain_iff_pairwise.mp chain).imp fun h => h.1

/-- **The ranges are pairwise apart and inside the `2^29` cells**, each ending no later than
the next starts, when the cube cells end inside the table. -/
theorem alignedRanges_apart {a fbase tbase : ℕ} (bases : AlignedBases a fbase tbase)
    (cubes light refresh : ℕ) (inside : tbase + 2 ^ 19 + cubes + light + refresh ≤ 2 ^ 29) :
    (alignedRanges a fbase tbase cubes light refresh).Pairwise (fun s t => s.2 ≤ t.1) ∧
      ∀ s ∈ alignedRanges a fbase tbase cubes light refresh, s.1 ≤ s.2 ∧ s.2 ≤ 2 ^ 29 := by
  have slots := bases.slots
  have group := bases.group
  constructor
  · refine ordered_apart _ ?_
    unfold alignedRanges
    simp only [List.isChain_cons_cons, List.isChain_singleton, and_true]
    split_ands <;> omega
  · unfold alignedRanges
    simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
    norm_num at inside slots group ⊢
    omega

/-- **Two cells of two of the ranges are two cells.** -/
theorem alignedRanges_disjoint {a fbase tbase : ℕ} (bases : AlignedBases a fbase tbase)
    (cubes light refresh : ℕ) (inside : tbase + 2 ^ 19 + cubes + light + refresh ≤ 2 ^ 29)
    (i j : ℕ) (order : i < j)
    (hj : j < (alignedRanges a fbase tbase cubes light refresh).length) (x : ℕ)
    (first : (alignedRanges a fbase tbase cubes light refresh)[i].1 ≤ x ∧
      x < (alignedRanges a fbase tbase cubes light refresh)[i].2) :
    ¬((alignedRanges a fbase tbase cubes light refresh)[j].1 ≤ x ∧
      x < (alignedRanges a fbase tbase cubes light refresh)[j].2) := fun second =>
  absurd (Nat.lt_of_lt_of_le first.2
    ((List.pairwise_iff_getElem.mp (alignedRanges_apart bases cubes light refresh inside).1
      i j (order.trans hj) hj order).trans second.1)) (lt_irrefl x)

/-- **The cells that the first message fixes are inside the `span` cells from `fbase`**, when
the first table and the points are at most `span` cells. -/
theorem aligned_holds (a fbase span : ℕ) (fits : firstWidth 21 a + 408 ≤ span) :
    ∀ s ∈ alignedBefore a fbase, fbase ≤ s.1 ∧ s.2 ≤ fbase + span := by
  unfold alignedBefore
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  omega

/-- **No range that the main message fills meets the `span` cells from `fbase`**, when the
trees start after them. -/
theorem aligned_excludes {a fbase tbase : ℕ} (bases : AlignedBases a fbase tbase) (span : ℕ)
    (after : fbase + span ≤ tbase) (cubes light refresh : ℕ) :
    ∀ s ∈ alignedAfter tbase cubes light refresh, s.2 ≤ fbase ∨ fbase + span ≤ s.1 := by
  have slots := bases.slots
  unfold alignedAfter
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  norm_num at slots after ⊢
  omega

/-- **The three maps' blocks are aligned and hold the cells committed before the
challenges.**

* One block of `2^26` cells from `160 · 2^21`, a multiple of `2^26`, to `192 · 2^21`: the
  `2^25 + 664` cells of both accumulators, with 33,553,768 cells idle.
* Two blocks of `2^25` cells from `144 · 2^21` and from `160 · 2^21`, multiples of `2^25`, to
  `176 · 2^21`: the first holds the `2^25` cells of the two kinds' messages and coefficients
  and has no idle cell (`first_block_full`), the second the 256 cells of the roots, `µ` and
  `x` and the 408 cells of the points. The two are not one aligned block of `2^26` cells.
* One block of `2^25` cells from `144 · 2^21` to `160 · 2^21`: the `2^24 + 536` cells of one
  accumulator, with 16,776,680 cells idle.

An `η` on cells would add four cells for each accumulator, which the idle cells hold. -/
theorem aligned_starts :
    (160 * 2 ^ 21) % 2 ^ 26 = 0 ∧ 160 * 2 ^ 21 + 2 ^ 26 = 192 * 2 ^ 21 ∧
      firstWidth 21 2 + 408 = 2 ^ 25 + 664 ∧ 2 ^ 26 - (2 ^ 25 + 664) = 33553768 ∧
      (144 * 2 ^ 21) % 2 ^ 25 = 0 ∧ 144 * 2 ^ 21 + 2 ^ 25 = 160 * 2 ^ 21 ∧
      (160 * 2 ^ 21) % 2 ^ 25 = 0 ∧ 160 * 2 ^ 21 + 2 ^ 25 = 176 * 2 ^ 21 ∧
      firstWidth 21 2 = 2 ^ 25 + 256 ∧ 256 + 408 ≤ 2 ^ 25 ∧ (144 * 2 ^ 21) % 2 ^ 26 ≠ 0 ∧
      firstWidth 21 1 + 408 = 2 ^ 24 + 536 ∧ 2 ^ 25 - (2 ^ 24 + 536) = 16776680 ∧
      2 * 4 ≤ 33553768 ∧ 4 ≤ 16776680 := by
  norm_num [firstWidth]

/-! ## The room for the cubes -/

/-- **The cube cells from the trees' end are inside the `2^29` cells for a block with at most
the bound's rows whose seventh form is written**, and for no larger bound, by the count
`103,974,891 + 69 b` with 9 children and `105,257,739 + 69 b` with 10.

| Trees from | 9 children | 10 children |
|---|---|---|
| `192 · 2^21`, both accumulators in one block of `2^26` | 430,703 | 412,111 |
| `176 · 2^21`, both accumulators in two blocks of `2^25` | 916,999 | 898,407 |
| `160 · 2^21`, one accumulator in one block of `2^25` | 1,403,295 | 1,384,703 |

The count is an upper bound: every row of the two deployed circuits outside the block counts
as a row with a seventh power, and the table writes both kinds' cubes at every shape. -/
theorem aligned_bounds :
    192 * 2 ^ 21 + 2 ^ 19 + (103974891 + 69 * 430703) ≤ 2 ^ 29 ∧
      2 ^ 29 < 192 * 2 ^ 21 + 2 ^ 19 + (103974891 + 69 * 430704) ∧
      192 * 2 ^ 21 + 2 ^ 19 + (105257739 + 69 * 412111) ≤ 2 ^ 29 ∧
      2 ^ 29 < 192 * 2 ^ 21 + 2 ^ 19 + (105257739 + 69 * 412112) ∧
      176 * 2 ^ 21 + 2 ^ 19 + (103974891 + 69 * 916999) ≤ 2 ^ 29 ∧
      2 ^ 29 < 176 * 2 ^ 21 + 2 ^ 19 + (103974891 + 69 * 917000) ∧
      176 * 2 ^ 21 + 2 ^ 19 + (105257739 + 69 * 898407) ≤ 2 ^ 29 ∧
      2 ^ 29 < 176 * 2 ^ 21 + 2 ^ 19 + (105257739 + 69 * 898408) ∧
      160 * 2 ^ 21 + 2 ^ 19 + (103974891 + 69 * 1403295) ≤ 2 ^ 29 ∧
      2 ^ 29 < 160 * 2 ^ 21 + 2 ^ 19 + (103974891 + 69 * 1403296) ∧
      160 * 2 ^ 21 + 2 ^ 19 + (105257739 + 69 * 1384703) ≤ 2 ^ 29 ∧
      2 ^ 29 < 160 * 2 ^ 21 + 2 ^ 19 + (105257739 + 69 * 1384704) := by
  norm_num

/-- **The measured blocks are within every bound.** The numbers are measurements by a Rust
probe of the benchmark's circuits, not Lean facts: 7,868 rows of the WASM block and 109,164 of
the interleaving block have a seventh power, 117,032 together, and the joint shape has at
most 16 rows more, 117,048. The largest of the three transitions that the probe built has
117,632, 117,648 with the 16. The smallest bound, 412,111, holds the joint shape with 295,063
rows to spare, and 430,703 with 313,655. -/
theorem aligned_measured :
    7868 + 109164 = 117032 ∧ 117032 + 16 = 117048 ∧ 117632 + 16 = 117648 ∧
      117648 ≤ 412111 ∧ 412111 - 117048 = 295063 ∧ 430703 - 117048 = 313655 ∧
      898407 - 117048 = 781359 ∧ 916999 - 117048 = 799951 ∧
      1384703 - 117048 = 1267655 ∧ 1403295 - 117048 = 1286247 ∧
      412111 ≤ 430703 ∧ 430703 ≤ 898407 ∧ 898407 ≤ 916999 ∧ 916999 ≤ 1384703 ∧
      1384703 ≤ 1403295 := by
  norm_num

section Cubes

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The cube cells from the trees' end are inside the `2^29` cells** when the count for a
block with at most `b` rows whose seventh form is written and a refresh circuit with at most
`R` rows with a seventh power ends inside them. Both kinds' tower cubes are counted. -/
theorem rAlignedCells (tbase b R : ℕ) (block : seventhRows B.rows ≤ b)
    (refresh : sevenths ((rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs .refresh) ≤ R)
    (fits : tbase + 2 ^ 19 + (69 * (120270 + b) + 69 * R + 867294) ≤ 2 ^ 29) :
    tbase + 2 ^ 19 + rHiddenBaseCubes children hK params seed circuits B T lays words +
        rHiddenLightTowers children hK params seed circuits B T lays words 2 +
        rHiddenRefreshTowers children hK params seed circuits B T lays words 2 ≤ 2 ^ 29 := by
  have count := rHiddenCubes_le children hK params seed circuits B T lays words 2 b R block
    refresh
  norm_num at count
  omega

end Cubes

section Fit

variable (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **With 9 children**, by the count `103,974,891 + 69 b`. -/
theorem rAlignedCells_nine (tbase b : ℕ) (block : seventhRows B.rows ≤ b)
    (fits : tbase + 2 ^ 19 + (103974891 + 69 * b) ≤ 2 ^ 29) :
    tbase + 2 ^ 19 + rHiddenBaseCubes 9 nine_children params seed circuits B T lays words +
        rHiddenLightTowers 9 nine_children params seed circuits B T lays words 2 +
        rHiddenRefreshTowers 9 nine_children params seed circuits B T lays words 2 ≤ 2 ^ 29 :=
  rAlignedCells 9 nine_children params seed circuits B T lays words tbase b _ block
    (rRefresh_sevenths params seed circuits B T lays words) (by omega)

/-- **With 10 children**, by the count `105,257,739 + 69 b`. -/
theorem rAlignedCells_ten (tbase b : ℕ) (block : seventhRows B.rows ≤ b)
    (fits : tbase + 2 ^ 19 + (105257739 + 69 * b) ≤ 2 ^ 29) :
    tbase + 2 ^ 19 + rHiddenBaseCubes 10 ten_children params seed circuits B T lays words +
        rHiddenLightTowers 10 ten_children params seed circuits B T lays words 2 +
        rHiddenRefreshTowers 10 ten_children params seed circuits B T lays words 2 ≤ 2 ^ 29 :=
  rAlignedCells 10 ten_children params seed circuits B T lays words tbase b _ block
    (rRefresh_sevenths_ten params seed circuits B T lays words) (by omega)

end Fit

/-! ## The setup and the register -/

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
local notation "𝐅" => ℕ × (Fin 4 → ZMod Q) × (Fin 4 → ZMod Q) ×
  (CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21)) ×
  (CircuitKind → (Fin 25 → Bool) → RField)

/-- **The layout's sizes at the bases of an aligned map**: those of `rAccSizes` with the first
table from `fbase`. -/
theorem rAlignedAccSizes (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) :
    AccSizes 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134 (rAcc_arity_pos T) (rAcc_arity_two T)
      s.hosted 29 fbase (2 ^ 20) (2 ^ 21) 7 := by
  have recorded := rAccSizes children hK params seed circuits B T Ms lays words s
  have group := bases.group
  have trees := bases.trees
  exact ⟨recorded.inputs, recorded.positions, by omega, recorded.blocks, recorded.slots,
    recorded.rows, recorded.joint, recorded.places, recorded.depth, recorded.digest⟩

/-- **The sizes with the points' columns at the bases of an aligned map**: those of
`rHiddenSizes` with the first table from `fbase`. -/
theorem rAlignedHiddenSizes (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) :
    HiddenSizes 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134 (rAcc_arity_pos T) (rAcc_arity_two T)
      s.hosted 29 fbase (2 ^ 20) (2 ^ 21) 7 := by
  have recorded := rHiddenSizes children hK params seed circuits B T Ms lays words s
  have group := bases.group
  have trees := bases.trees
  exact ⟨recorded.inputs, recorded.apart.trans bases.slots, recorded.positions, by omega,
    recorded.blocks, recorded.slots, recorded.rows, recorded.joint, recorded.places,
    recorded.depth, recorded.digest⟩

/-- **The sizes of the points' trees from `tbase`.** -/
theorem rAlignedTreeSizes {a fbase tbase : ℕ} (bases : AlignedBases a fbase tbase) :
    TreeSizes (6 + 20) 25 29 7 13 13 tbase := by
  have trees := bases.trees
  refine ⟨rfl, by norm_num, by norm_num, by norm_num, by norm_num, ?_⟩
  norm_num at trees ⊢
  omega

/-- The points' columns of the closing lane end before the run that they are exchanged
with. -/
theorem rAligned_apart (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) :
    𝐖 + 2 * pointWidth (6 + 20) 25 ≤ fbase + firstWidth 21 s.hosted := by
  have slots := bases.slots
  rw [closeInputWidth_r 2 _ rfl rfl rfl]
  norm_num [pointWidth] at slots ⊢
  omega

/-- The run that the points' columns are exchanged with is inside the `2^29` cells. -/
theorem rAligned_inside (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) :
    fbase + firstWidth 21 s.hosted + 2 * pointWidth (6 + 20) 25 ≤ 2 ^ 29 := by
  have group := bases.group
  have trees := bases.trees
  norm_num [pointWidth] at trees ⊢
  omega

/-- **The setup of an aligned map at variant R's sizes**, at a shape, on Poseidon2:
`pointSetup` with the first table from `fbase`, and the 408 cells of the points exchanged with
the 408 cells after the first table. Its messages, opening and body are those of
`rPointSetup`. -/
noncomputable def rAlignedSetup (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) :
    (𝐑).DirectCloseCoin (rSpot tags) (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2)
      (AccPathsBound 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (rSpot tags)) :=
  (pointSetup 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags) (hq := rSpot_queries tags)
    (rAlignedAccSizes children hK params seed circuits B T Ms lays words s bases)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2).moved
    (swapPerm (𝐖) (fbase + firstWidth 21 s.hosted) (2 * pointWidth (6 + 20) 25)
      (rAligned_apart T s bases))
    (swapPerm_within (rAligned_apart T s bases) (rAligned_inside s bases))

/-- **The register that keeps the points committed, on an aligned map**: `hiddenRegister` at
the map's bases on the moved setup, for any weights `cube` of the cube lanes and `ycube` of
the towers' cubes. A weight of the register at cell `x` is the weight of `hiddenRegister` at
the cell that `x` is exchanged with. -/
noncomputable def rAligned (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).Sided :=
  (hiddenRegister 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags) (hq := rSpot_queries tags)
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

/-- **The first message fixes the cells of the first table and of the points.** At a cell of
the `firstWidth + 408` cells from `fbase` the table of the setup is the same for every main
message. -/
theorem rAligned_before (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (f : 𝐅) (m m' : Slots ℕ × (ℕ → ZMod Q)) {x : ℕ}
    (low : fbase ≤ x) (high : x < fbase + firstWidth 21 s.hosted + 408) :
    (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).table f m
        x =
      (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).table f m'
        x := by
  have before : 𝐖 + 2 * pointWidth (6 + 20) 25 ≤ fbase :=
    (pointBlock_eq (6 + 20) 25) ▸
      (rAlignedHiddenSizes children hK params seed circuits B T Ms lays words s bases).apart
  by_cases first : x < fbase + firstWidth 21 s.hosted
  · exact (movedPoints_first 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos _ rfl _ _ _ _ _ _ _ _ _
      (rAligned_apart T s bases) (rAligned_inside s bases) before (Or.inl le_rfl) f m low
      first).trans
      (movedPoints_first 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos _ rfl _ _ _ _ _ _ _ _ _
        (rAligned_apart T s bases) (rAligned_inside s bases) before (Or.inl le_rfl) f m' low
        first).symm
  · obtain ⟨y, rfl⟩ := Nat.exists_eq_add_of_le (Nat.not_lt.mp first)
    have small : y < 2 * pointWidth (6 + 20) 25 := by
      norm_num [pointWidth]
      omega
    exact (movedPoints_point 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos _ rfl _ _ _ _ _ _ _ _ _
      (rAligned_apart T s bases) (rAligned_inside s bases) before f m small).trans
      (movedPoints_point 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos _ rfl _ _ _ _ _ _ _ _ _
        (rAligned_apart T s bases) (rAligned_inside s bases) before f m' small).symm

/-- **Every other cell is the main message's.** At a cell outside the `firstWidth + 408`
cells from `fbase` the table of the setup is the same for every first message. -/
theorem rAligned_after (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (f f' : 𝐅) (m : Slots ℕ × (ℕ → ZMod Q)) {x : ℕ}
    (outside : x < fbase ∨ fbase + firstWidth 21 s.hosted + 408 ≤ x) :
    (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).table f m
        x =
      (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).table f' m
        x := by
  have before : 𝐖 + 2 * pointWidth (6 + 20) 25 ≤ fbase :=
    (pointBlock_eq (6 + 20) 25) ▸
      (rAlignedHiddenSizes children hK params seed circuits B T Ms lays words s bases).apart
  have first : x < fbase ∨ fbase + firstWidth 21 s.hosted ≤ x := by omega
  have run : x < fbase + firstWidth 21 s.hosted ∨
      fbase + firstWidth 21 s.hosted + 2 * pointWidth (6 + 20) 25 ≤ x := by
    norm_num [pointWidth]
    omega
  exact (movedPoints_main 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos _ rfl _ _ _ _ _ _ _ _ _
    (rAligned_apart T s bases) (rAligned_inside s bases) before (Or.inl le_rfl) f m first
    run).trans
    (movedPoints_main 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos _ rfl _ _ _ _ _ _ _ _ _
      (rAligned_apart T s bases) (rAligned_inside s bases) before (Or.inl le_rfl) f' m first
      run).symm

/-- **The register's sizes are those of `rHidden`**: degree 4, twenty-one lanes of four named
values, four side claims over two coordinates, a table of `2^29` cells, and at every view a
batch of seventeen members with 33 rounds and rows of degree at most 4. Its messages are those
of `rHidden`, so the count outside the two tables is `441 + 52 a` elements. -/
theorem rAligned_sizes (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let S := rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases
    let D := rAligned children hK params seed circuits B T Ms lays words tags s bases cube ycube
    D.degree = 4 ∧ D.lanes = 21 ∧ D.values = 4 ∧ D.claims = 4 ∧ S.coords = 2 ∧ S.wVars = 29 ∧
      (∀ V, (D.batch V).n = 33 ∧ (D.batch V).members = 17 ∧ (D.batch V).d = 4) ∧
      (∀ V α, (D.codec V α).Msg = (Fin 4 → Fq2 Q 2)) ∧
      D.Named = (rHidden children hK params seed circuits B T Ms lays words tags s cube
        ycube).Named :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, fun _ => ⟨rfl, rfl, rfl⟩, fun _ _ => rfl, rfl⟩

/-- **The register's draws fit** with error at most `2^−119`, as those of `rHidden`. -/
theorem rAligned_fits (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAligned children hK params seed circuits B T Ms lays words params s bases cube
      ycube).Fits (1 / 2 ^ 119) :=
  DirectCloseCoin.Sided.moved_fits
    (DirectCloseCoin.Sided.Fits.of_sizes _ three_hundred_le
      (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words params)
      (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num)
      (by change 4 * 2 ≤ 300; norm_num)
      (fun _ => by change 6 + 20 + 7 + 4 + 17 ≤ 300; norm_num)
      (by change 21 + 4 + 2 ≤ 300; norm_num))

/-- **The register's encodings lose nothing.** -/
theorem rAligned_lossless (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAligned children hK params seed circuits B T Ms lays words tags s bases cube
      ycube).Lossless :=
  DirectCloseCoin.Sided.moved_lossless
    (hiddenRegister_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)

/-- **Knowledge of the register's game, with ideal openings.** Every strategy of the prover in
the state-restoration experiment with `queries` restorations makes the verifier accept two
tables that lack the relaxed predicate on Poseidon2 at the drawn elements, or the spot check
against the declared word, with probability at most `queries / 2^119`. The event and the
number are those of `RDirectCloseHidden`. -/
theorem rAligned_sound (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2)
    (st : Strategy (Option (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2)))))
    (queries : ℕ) :
    prob st (restore (rAligned children hK params seed circuits B T Ms lays words params s
        bases cube ycube).game queries [])
      (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
        (𝐑).DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
            t.close.claim ∧ SpotChecked t) ≤ queries * (1 / 2 ^ 119) :=
  DirectCloseCoin.Sided.sound _ (fun _ _ opened => opened)
    (rAligned_fits children hK params seed circuits B T Ms lays words s bases cube ycube)
    (fun _ => ZMod.val_injective Q)
    (fun _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x) st queries

/-- **The composition on one oracle for the register on an aligned map**: the statement of
`rHidden_restores` for this register, with the same event and the same number. -/
theorem rAligned_restores (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) {Y : Type}
    {O' : RoK.PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4}
    (res : Y → Option (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))))
    {I : Interaction (RoK.PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) Y}
    {queries : ℕ}
    (run : Interaction.Restores O' res
      (rAligned children hK params seed circuits B T Ms lays words params s bases cube
        ycube).withLog.game
      (rAligned children hK params seed circuits B T Ms lays words params s bases cube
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
    (rAligned_fits children hK params seed circuits B T Ms lays words s bases cube ycube)
    (fun _ => ZMod.val_injective Q)
    (fun _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x) res run Fails

end Scheme

end ProtogaLattice.Tests.TwoSlotRDirectCloseAligned

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.bothBlockBases
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.bothTablesBases
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.oneBlockBases
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.alignedRanges_eq
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.ordered_apart
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.alignedRanges_apart
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.alignedRanges_disjoint
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.aligned_holds
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.aligned_excludes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.aligned_starts
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.aligned_bounds
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.aligned_measured
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAlignedCells
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAlignedCells_nine
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAlignedCells_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAlignedAccSizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAlignedHiddenSizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAlignedTreeSizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAligned_apart
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAligned_inside
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAligned_before
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAligned_after
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAligned_sizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAligned_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAligned_lossless
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAligned_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAligned.rAligned_restores
