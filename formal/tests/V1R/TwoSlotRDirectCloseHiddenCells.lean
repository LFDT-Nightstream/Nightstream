import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenWidth
import tests.V1R.TwoSlotRDirectCloseHidden
import tests.V1R.TwoSlotRCubeCount
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the cells of the register that keeps the points committed

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 14. The
register `rHidden` reads cells of the main table of `2^29` cells in nine ranges. Here the
ranges are listed, in the order of their cells, and they are pairwise apart and inside the
table for a block within a stated bound.

The cube cells of `tests/V1R/TwoSlotRCubeCount.lean` (`rAccCubes_one`, `rAccCubes_both`) start
before the trees' cells and may run to the table's end, so they are not a layout for this
register: `accCubes_cover_trees`. Here the cube cells start where the trees end.

* `rHiddenLane_inside`, `rHiddenLane_rows`: the lane with the points on columns ends at cell
  919,056 and has the 867,294 rows of `rAccLaneRows` with the added rows.
* `accCubes_cover_trees`, `accCubes_both_meet_trees`, `accCubes_one_meet_trees`: **the cube
  cells of `AccCubesFit` at the recorded bases contain the trees' cells.**
* `rHiddenCubeBase`, `rHiddenBaseCubes`, `rHiddenTowerCells`, `rHiddenCubes_le`: the cube
  cells from the trees' end: the cells of `ℤ_q` of the cube lanes, then four for each row with
  a seventh power of each hosted accumulator's circuit.
* `hiddenRanges`, `hiddenRanges_apart`: **the nine ranges are pairwise apart and inside the
  `2^29` cells** when the cube cells end inside them.
* `rHiddenCells_one`, `rHiddenCells_both`, `rHiddenCells_one_ten`, `rHiddenCells_both_ten`:
  **the cell map at variant R's circuits**, for a block with at most 1,847,672, 1,768,017,
  1,830,158 and 1,749,425 rows whose seventh form is written.
* `hidden_measured_rows`: the measured joint block's 1,739,022 rows are within each bound.
* `hidden_measured_sevenths`: the measured count of rows whose seventh form is written, at
  most 117,048, is within each bound by more than 1,632,000 rows.
* `first_group_over`, `first_group_one`, `first_group_pieces`: **the cells committed before
  the coins.** With both accumulators they are `2^25 + 664`, more than `2^25`, in two pieces
  that are not one aligned block. With one accumulator they are `2^24 + 536`.
* `aligned_block_room`: **with a block of `2^26` cells for them, the counted cube cells of the
  joint block do not fit the `2^29` cells**, whatever the order of the ranges.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells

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
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-! ## The lane with the points on columns -/

section Lane

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **The lane with the points on columns ends at cell 919,056**, inside its `2^20` cells: its
57,768 input columns, the 408 cells of the points, and its 860,880 own columns. -/
theorem rHiddenLane_inside
    (P : ClosePublic RField (stepShape (rTwoSlot children params seed circuits B) rColumns).zw
      (6 + 20) 25 134) :
    closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134 +
        2 * pointBlock (6 + 20) 25 +
        hiddenWidth (X := rTwoSlot children params seed circuits B) (h8 := rColumns)
          (rVerifierStep T) 64 134 (rAcc_arity_pos T) (rAcc_arity_two T) (𝐑).scheme.key P =
      919056 ∧ 919056 ≤ 2 ^ 20 := by
  rw [hiddenWidth_eq, closeInputWidth_r 2 _ rfl rfl rfl]
  change _ + closeLaneWidth (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 134 = _ ∧
    _
  rw [(closeLane_r_134 _ rfl rfl rfl).1]
  norm_num [pointBlock]

/-- **The lane's rows and its added rows are the 867,294 of `rAccLaneRows`**: the lane with the
points on columns has the rows of the lane of DR-045. -/
theorem rHiddenLane_rows
    (P : ClosePublic RField (stepShape (rTwoSlot children params seed circuits B) rColumns).zw
      (6 + 20) 25 134) :
    (hiddenRows (X := rTwoSlot children params seed circuits B) (h8 := rColumns)
        (rVerifierStep T) 64 134 (rAcc_arity_pos T) (rAcc_arity_two T)
        (𝐑).scheme.key P).length + (2 * 134 + 2 * (4 + 36)) = rAccLaneRows := by
  rw [hiddenRows_length]
  change closeLaneHeight (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 134 + 11 +
    (2 * 134 + 2 * (4 + 36)) = _
  rw [(closeLane_r_134 _ rfl rfl rfl).2.1]
  rfl

end Lane

/-! ## The recorded cube cells and the trees -/

/-- **Cube cells that satisfy `AccCubesFit` at a base before the trees and reach past them
contain every cell of the trees.** `AccCubesFit` bounds the cube cells by the first table's end
and the table's end alone. -/
theorem accCubes_cover_trees (a cubeBase cells : ℕ) (before : cubeBase ≤ 148 * 2 ^ 21)
    (reaches : 148 * 2 ^ 21 + 4 * (8 * 2 ^ (max 13 13 + 1)) ≤ cubeBase + cells)
    (_fit : AccCubesFit a cubeBase cells) (x : ℕ) (lo : 148 * 2 ^ 21 ≤ x)
    (hi : x < 148 * 2 ^ 21 + 4 * (8 * 2 ^ (max 13 13 + 1))) :
    cubeBase ≤ x ∧ x < cubeBase + cells :=
  ⟨before.trans lo, Nat.lt_of_lt_of_le hi reaches⟩

/-- **With both accumulators, the first cell of the trees is a cube cell of the recorded
layout** once there are more than `2^21 − 256` cube cells, and `AccCubesFit` holds of a run
that long: the cells that `rAccCubes_both` allows for the joint block. -/
theorem accCubes_both_meet_trees (cells : ℕ) (many : 2 ^ 21 - 256 < cells) :
    147 * 2 ^ 21 + 256 ≤ 148 * 2 ^ 21 ∧ 148 * 2 ^ 21 < 147 * 2 ^ 21 + 256 + cells ∧
      AccCubesFit 2 (147 * 2 ^ 21 + 256) 223967409 ∧ 2 ^ 21 - 256 < 223967409 := by
  refine ⟨by norm_num, by norm_num at many ⊢; omega, ?_, by norm_num⟩
  norm_num [AccCubesFit, firstWidth]

/-- **With one accumulator**, once there are more than `9 · 2^21 − 128` cube cells. -/
theorem accCubes_one_meet_trees (cells : ℕ) (many : 9 * 2 ^ 21 - 128 < cells) :
    139 * 2 ^ 21 + 128 ≤ 148 * 2 ^ 21 ∧ 148 * 2 ^ 21 < 139 * 2 ^ 21 + 128 + cells := by
  refine ⟨by norm_num, ?_⟩
  norm_num at many ⊢
  omega

/-! ## The cube cells from the trees' end -/

/-- **The first cube cell**: the cell after the trees' `2^19` cells from `148 · 2^21`. -/
def rHiddenCubeBase : ℕ :=
  148 * 2 ^ 21 + 2 ^ 19

theorem rHiddenCubeBase_eq :
    rHiddenCubeBase = 148 * 2 ^ 21 + 4 * (8 * 2 ^ (max 13 13 + 1)) ∧
      rHiddenCubeBase = 310902784 := by
  norm_num [rHiddenCubeBase]

section Cubes

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The cells of the three cube lanes**: one for each row with a seventh power of each of a
kind's 65 slots, and one for each of the lane's `rAccLaneRows` rows
(`Register.cubeCount`). -/
noncomputable def rHiddenBaseCubes : ℕ :=
  Register.cubeCount (fun kind : CircuitKind =>
    (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs kind)
    (fun _ => 64 + 1) rAccLaneRows

/-- **The cells of the light kind's tower cubes**: four cells of `ℤ_q` for each row with a
seventh power of its circuit, when the register hosts its accumulator. -/
noncomputable def rHiddenLightTowers (a : ℕ) : ℕ :=
  if 0 < a then 4 * sevenths ((rSteps children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words).cs .light) else 0

/-- **The cells of the refresh kind's tower cubes.** -/
noncomputable def rHiddenRefreshTowers (a : ℕ) : ℕ :=
  if 1 < a then 4 * sevenths ((rSteps children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words).cs .refresh) else 0

/-- **The cube cells are at most the counts below**, for a block with at most `b` rows whose
seventh form is written and a refresh circuit with at most `R` rows with a seventh power. -/
theorem rHiddenCubes_le (a b R : ℕ) (block : seventhRows B.rows ≤ b)
    (refresh : sevenths ((rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs .refresh) ≤ R) :
    rHiddenBaseCubes children hK params seed circuits B T lays words ≤
        65 * (120270 + b) + 65 * R + 867294 ∧
      rHiddenLightTowers children hK params seed circuits B T lays words a ≤
        (if 0 < a then 4 * (120270 + b) else 0) ∧
      rHiddenRefreshTowers children hK params seed circuits B T lays words a ≤
        if 1 < a then 4 * R else 0 := by
  have light := (rLight_sevenths children hK params seed circuits B T lays words).trans
    (Nat.add_le_add_left block _)
  refine ⟨?_, ?_, ?_⟩
  · unfold rHiddenBaseCubes Register.cubeCount rAccLaneRows
    exact Nat.add_le_add_right (Nat.add_le_add (Nat.mul_le_mul_left _ light)
      (Nat.mul_le_mul_left _ refresh)) _
  · unfold rHiddenLightTowers
    split_ifs
    · exact Nat.mul_le_mul_left _ light
    · exact le_rfl
  · unfold rHiddenRefreshTowers
    split_ifs
    · exact Nat.mul_le_mul_left _ refresh
    · exact le_rfl

end Cubes

/-! ## The cell map -/

/-- **The ranges of cells that the register reads**, each from its first cell to the cell
after its last, with `a` hosted accumulators, `cubes` cells of the cube lanes and `light` and
`refresh` cells of the two kinds' tower cubes:

0. the lane's 57,768 input columns;
1. the 408 cells of the two kinds' points;
2. the lane's 860,880 own columns;
3. the 268 cells of the drawn positions;
4. the 130 step slots of `2^21` cells;
5. the first table;
6. the eight trees of the points;
7. the cube lanes' cells;
8. the light kind's tower cubes;
9. the refresh kind's tower cubes. -/
def hiddenRanges (a cubes light refresh : ℕ) : List (ℕ × ℕ) :=
  [(0, 57768), (57768, 58176), (58176, 919056), (2 ^ 20, 2 ^ 20 + 268),
    (2 ^ 21, 131 * 2 ^ 21), (131 * 2 ^ 21, 131 * 2 ^ 21 + firstWidth 21 a),
    (148 * 2 ^ 21, rHiddenCubeBase), (rHiddenCubeBase, rHiddenCubeBase + cubes),
    (rHiddenCubeBase + cubes, rHiddenCubeBase + cubes + light),
    (rHiddenCubeBase + cubes + light, rHiddenCubeBase + cubes + light + refresh)]

/-- **The ranges are pairwise apart and inside the `2^29` cells**, each ending no later than
the next starts, when there are at most two accumulators and the cube cells end inside the
table. -/
theorem hiddenRanges_apart (a cubes light refresh : ℕ) (hosted : a ≤ 2)
    (inside : rHiddenCubeBase + cubes + light + refresh ≤ 2 ^ 29) :
    (hiddenRanges a cubes light refresh).Pairwise (fun s t => s.2 ≤ t.1) ∧
      ∀ s ∈ hiddenRanges a cubes light refresh, s.1 ≤ s.2 ∧ s.2 ≤ 2 ^ 29 := by
  have first : firstWidth 21 a ≤ 2 ^ 25 + 256 := by
    unfold firstWidth
    omega
  unfold rHiddenCubeBase at inside
  unfold hiddenRanges rHiddenCubeBase
  constructor
  · simp only [List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq, List.Pairwise.nil, and_true]
    norm_num at inside first ⊢
    omega
  · simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
    norm_num at inside first ⊢
    omega

/-- **Two cells of two of the ranges are two cells.** -/
theorem hiddenRanges_disjoint (a cubes light refresh : ℕ) (hosted : a ≤ 2)
    (inside : rHiddenCubeBase + cubes + light + refresh ≤ 2 ^ 29) (i j : ℕ) (order : i < j)
    (hj : j < (hiddenRanges a cubes light refresh).length) (x : ℕ)
    (first : (hiddenRanges a cubes light refresh)[i].1 ≤ x ∧
      x < (hiddenRanges a cubes light refresh)[i].2) :
    ¬((hiddenRanges a cubes light refresh)[j].1 ≤ x ∧
      x < (hiddenRanges a cubes light refresh)[j].2) := fun second =>
  absurd (Nat.lt_of_lt_of_le first.2
    ((List.pairwise_iff_getElem.mp (hiddenRanges_apart a cubes light refresh hosted inside).1
      i j (order.trans hj) hj order).trans second.1)) (lt_irrefl x)

section Map

variable (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The cell map with the light kind's accumulator, 9 children.** The cube cells end inside
the `2^29` cells, for a block with at most 1,847,672 rows whose seventh form is written, so
the ranges are pairwise apart and inside the table. -/
theorem rHiddenCells_one (block : seventhRows B.rows ≤ 1847672) :
    rHiddenCubeBase + rHiddenBaseCubes 9 nine_children params seed circuits B T lays words +
        rHiddenLightTowers 9 nine_children params seed circuits B T lays words 1 +
        rHiddenRefreshTowers 9 nine_children params seed circuits B T lays words 1 ≤ 2 ^ 29 := by
  have count := rHiddenCubes_le 9 nine_children params seed circuits B T lays words 1 _ _
    block (rRefresh_sevenths params seed circuits B T lays words)
  norm_num at count
  norm_num [rHiddenCubeBase]
  omega

/-- **With both accumulators**, for a block with at most 1,768,017 such rows. -/
theorem rHiddenCells_both (block : seventhRows B.rows ≤ 1768017) :
    rHiddenCubeBase + rHiddenBaseCubes 9 nine_children params seed circuits B T lays words +
        rHiddenLightTowers 9 nine_children params seed circuits B T lays words 2 +
        rHiddenRefreshTowers 9 nine_children params seed circuits B T lays words 2 ≤ 2 ^ 29 := by
  have count := rHiddenCubes_le 9 nine_children params seed circuits B T lays words 2 _ _
    block (rRefresh_sevenths params seed circuits B T lays words)
  norm_num at count
  norm_num [rHiddenCubeBase]
  omega

/-- **With 10 children and the light kind's accumulator**, for a block with at most 1,830,158
such rows. -/
theorem rHiddenCells_one_ten (block : seventhRows B.rows ≤ 1830158) :
    rHiddenCubeBase + rHiddenBaseCubes 10 ten_children params seed circuits B T lays words +
        rHiddenLightTowers 10 ten_children params seed circuits B T lays words 1 +
        rHiddenRefreshTowers 10 ten_children params seed circuits B T lays words 1 ≤ 2 ^ 29 := by
  have count := rHiddenCubes_le 10 ten_children params seed circuits B T lays words 1 _ _
    block (rRefresh_sevenths_ten params seed circuits B T lays words)
  norm_num at count
  norm_num [rHiddenCubeBase]
  omega

/-- **With 10 children and both accumulators**, for a block with at most 1,749,425 such
rows. -/
theorem rHiddenCells_both_ten (block : seventhRows B.rows ≤ 1749425) :
    rHiddenCubeBase + rHiddenBaseCubes 10 ten_children params seed circuits B T lays words +
        rHiddenLightTowers 10 ten_children params seed circuits B T lays words 2 +
        rHiddenRefreshTowers 10 ten_children params seed circuits B T lays words 2 ≤ 2 ^ 29 := by
  have count := rHiddenCubes_le 10 ten_children params seed circuits B T lays words 2 _ _
    block (rRefresh_sevenths_ten params seed circuits B T lays words)
  norm_num at count
  norm_num [rHiddenCubeBase]
  omega

end Map

/-- **The measured joint block's 1,739,022 rows are within each bound**, by 10,403 rows with
10 children and both accumulators. The bounds of `rAccCubes_both` and `rAccCubes_both_ten`,
1,806,006 and 1,787,414, are above the bounds here. -/
theorem hidden_measured_rows :
    jointShape.rows ≤ 1749425 ∧ 1749425 ≤ 1768017 ∧ 1768017 ≤ 1830158 ∧ 1830158 ≤ 1847672 ∧
      1749425 - jointShape.rows = 10403 ∧ 1768017 < 1806006 ∧ 1749425 < 1787414 := by
  norm_num [wasmShape, interleavingShape, jointShape]

/-- **The measured rows whose seventh form is written are within each bound**, by 1,632,377
rows with 10 children and both accumulators. The bounds of this file are on `seventhRows` of
the block's rows, and the measured count for the joint block is at most 117,048
(`measured_sevenths`), where `hidden_measured_rows` compares the count of all rows. -/
theorem hidden_measured_sevenths :
    117048 ≤ 1749425 ∧ 1749425 ≤ 1768017 ∧ 1768017 ≤ 1830158 ∧ 1830158 ≤ 1847672 ∧
      1749425 - 117048 = 1632377 := by
  norm_num

/-! ## The cells committed before the coins -/

/-- **With both accumulators the cells committed before the coins are more than `2^25`**: the
first table's `2^25 + 256` and the 408 cells of the points, `2^25 + 664`. The first table
alone is more than `2^25`. No map puts them in a block of `2^25` cells. -/
theorem first_group_over :
    firstWidth 21 2 = 2 ^ 25 + 256 ∧
      firstWidth 21 2 + 2 * pointBlock (6 + 20) 25 = 2 ^ 25 + 664 ∧
      2 ^ 25 < firstWidth 21 2 ∧ firstWidth 21 2 + 2 * pointBlock (6 + 20) 25 ≤ 2 ^ 26 := by
  norm_num [firstWidth, pointBlock]

/-- **With one accumulator they are `2^24 + 536`**, within `2^25`. -/
theorem first_group_one :
    firstWidth 21 1 + 2 * pointBlock (6 + 20) 25 = 2 ^ 24 + 536 ∧
      firstWidth 21 1 + 2 * pointBlock (6 + 20) 25 ≤ 2 ^ 25 := by
  norm_num [firstWidth, pointBlock]

/-- **In the register's layout they are two pieces, and neither is an aligned block.** The
points' cells are cells 57,768 to 58,175, between the lane's input columns and its own. The
first table starts at cell `131 · 2^21`, which is no multiple of `2^25`, and with both
accumulators it crosses the multiple `144 · 2^21` of `2^25`. -/
theorem first_group_pieces :
    57768 + 2 * pointBlock (6 + 20) 25 = 58176 ∧ 58176 < 131 * 2 ^ 21 ∧
      (131 * 2 ^ 21) % 2 ^ 25 ≠ 0 ∧ 131 * 2 ^ 21 < 144 * 2 ^ 21 ∧
      144 * 2 ^ 21 < 131 * 2 ^ 21 + firstWidth 21 2 ∧ (144 * 2 ^ 21) % 2 ^ 25 = 0 := by
  norm_num [firstWidth, pointBlock]

/-- **With a block of `2^26` cells for the cells committed before the coins, the counted cube
cells of the joint block do not fit the `2^29` cells**, with both accumulators, in any order
of the ranges. The other ranges are the lane's 918,648 columns, the 268 position cells, the
130 slots and the trees' `2^19` cells, 274,072,964 cells. The cells that are left are
195,689,084, and the count for a block of `b` rows is `103,974,891 + 69 b` with 9 children: at
most 1,329,191 rows, below the joint block's 1,739,022. With one accumulator and a block of
`2^25` cells the count `98,478,719 + 69 b` fits for at most 1,895,141 rows. -/
theorem aligned_block_room :
    918648 + 268 + 130 * 2 ^ 21 + 2 ^ 19 = 274072964 ∧
      2 ^ 29 - 274072964 - 2 ^ 26 = 195689084 ∧
      103974891 + 69 * 1329191 ≤ 195689084 ∧ 195689084 < 103974891 + 69 * 1329192 ∧
      1329191 < jointShape.rows ∧
      2 ^ 29 < 274072964 + 2 ^ 26 + (103974891 + 69 * jointShape.rows) ∧
      2 ^ 29 - 274072964 - 2 ^ 25 = 229243516 ∧
      98478719 + 69 * 1895141 ≤ 229243516 ∧ 229243516 < 98478719 + 69 * 1895142 ∧
      jointShape.rows ≤ 1895141 := by
  norm_num [wasmShape, interleavingShape, jointShape]

/-- **With both accumulators the first `2^25` cells of the first table are the cells of the two
kinds' messages and coefficients, with no cell idle**: every cell of the block of `2^25` cells
from `fbase` is coordinate `b` of element `i < 2^21` of a kind's message (`which = 0`) or
coefficients (`which = 1`), `vecCell`. An entry's message and coefficients are any two vectors
of `2^21` elements of `F_{q^4}`. So the 40 cells of a kind's root, `µ` and `x` and the 204
cells of its point have no place in that block: the cells committed before the coins are at
least `2^25 + 488`. -/
theorem first_block_full (fbase y : ℕ) (inside : y < 2 ^ 25) :
    ∃ (which : ℕ) (kind : CircuitKind) (i : ℕ) (b : Fin 4), which < 2 ∧ i < 2 ^ 21 ∧
      vecCell 21 fbase which kind i b = fbase + y := by
  have index := kindIndex_kindAt ⟨y / 2 ^ 23 / 2, by omega⟩
  refine ⟨y / 2 ^ 23 % 2, kindAt (y / 2 ^ 23 / 2), y % 2 ^ 23 / 4,
    ⟨y % 2 ^ 23 % 4, Nat.mod_lt _ (by norm_num)⟩, Nat.mod_lt _ (by norm_num), by omega, ?_⟩
  unfold vecCell
  rw [index]
  simp only
  omega

/-- **The cells committed before the coins that are in use**, with both accumulators: the
`2^25` cells of the vectors, 4 cells of a root and 36 of `µ` and `x` for each kind, and the
408 cells of the points: `2^25 + 488`, more than `2^25`. -/
theorem first_group_used :
    2 * 2 * (4 * 2 ^ 21) = 2 ^ 25 ∧ 2 * (4 + 4 * (1 + (4 + 4))) = 80 ∧
      2 * pointBlock (6 + 20) 25 = 408 ∧ 2 ^ 25 < 2 ^ 25 + 80 + 408 := by
  norm_num [pointBlock]

/-- **An aligned block for the cells committed before the coins, with the cubes in one range
after it.** The step slots end at cell `131 · 2^21`, so the first aligned block of `2^25` cells
past them starts at `144 · 2^21` and the first of `2^26` at `160 · 2^21`.

* One accumulator, block of `2^25` cells from `144 · 2^21`: it holds the `2^24 + 536` cells.
  With the trees after it and the cubes in one range after the trees, the count
  `98,478,719 + 69 b` fits for a block of at most 1,482,950 rows, below the joint block's
  1,739,022.
* Both accumulators, block of `2^26` cells from `160 · 2^21`: the count `103,974,891 + 69 b`
  fits for at most 430,703 rows. With every cell from `131 · 2^21` outside the block and the
  trees free, 194,510,848 cells, the joint block's count 223,967,409 does not fit either.

The counts are upper bounds: a row of a circuit counts as a row with a seventh power. -/
theorem aligned_block_cubes :
    (144 * 2 ^ 21) % 2 ^ 25 = 0 ∧ 131 * 2 ^ 21 ≤ 144 * 2 ^ 21 ∧
      firstWidth 21 1 + 2 * pointBlock (6 + 20) 25 ≤ 2 ^ 25 ∧
      144 * 2 ^ 21 + 2 ^ 25 + 2 ^ 19 + (98478719 + 69 * 1482950) ≤ 2 ^ 29 ∧
      2 ^ 29 < 144 * 2 ^ 21 + 2 ^ 25 + 2 ^ 19 + (98478719 + 69 * 1482951) ∧
      1482950 < jointShape.rows ∧
      (160 * 2 ^ 21) % 2 ^ 26 = 0 ∧
      160 * 2 ^ 21 + 2 ^ 26 + 2 ^ 19 + (103974891 + 69 * 430703) ≤ 2 ^ 29 ∧
      2 ^ 29 < 160 * 2 ^ 21 + 2 ^ 26 + 2 ^ 19 + (103974891 + 69 * 430704) ∧
      2 ^ 29 - 131 * 2 ^ 21 - 2 ^ 26 - 2 ^ 19 = 194510848 ∧
      103974891 + 69 * jointShape.rows = 223967409 ∧ 194510848 < 223967409 := by
  norm_num [firstWidth, pointBlock, wasmShape, interleavingShape, jointShape]

end ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.rHiddenLane_inside
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.rHiddenLane_rows
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.accCubes_cover_trees
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.accCubes_both_meet_trees
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.accCubes_one_meet_trees
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.rHiddenCubeBase_eq
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.rHiddenCubes_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.hiddenRanges_apart
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.hiddenRanges_disjoint
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.rHiddenCells_one
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.rHiddenCells_both
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.rHiddenCells_one_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.rHiddenCells_both_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.hidden_measured_rows
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.hidden_measured_sevenths
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.first_group_over
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.first_group_one
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.first_group_pieces
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.aligned_block_room
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.first_block_full
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.first_group_used
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells.aligned_block_cubes
