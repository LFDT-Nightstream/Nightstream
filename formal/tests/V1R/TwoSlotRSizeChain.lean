import tests.V1R.TwoSlotRDirectCloseHidden
import tests.V1R.TwoSlotRCubeCount
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: what the size chain of DR-051 does not cover

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 12. The
totals of `pastRefresh_against_limit` are a count beside a measured Akita's part. The
measurement is the size probe's at commit a4b07cc8 (`direct_close_size_probe.md`, section D):
a final table of `2^29` cells with one precommitted table of `2^25` cells. Here are the points
where the register's layout is not that shape, and where two layouts of the main table that
are each proved "inside the table" share cells.

* `firstGroup_exceeds_measured`: the first message's cells with the points are `2^25 + 664`,
  more than the measured precommitted table's `2^25`.
* `firstTable_unaligned`: the first table is not an aligned block of `2^25` cells of the
  `2^29`.
* `alignedFirst_room`: with the first message as one aligned block of `2^26` cells the free
  cells hold a block of at most 1,312,115 rows with a seventh power, below the joint shape's
  1,739,022 rows.
* `alignedFirst_measured`: the measured count of rows with a seventh power, at most 117,048,
  is within that bound and within the bounds of the aligned maps of section 15.
* `treeCell`, `cubes_cover_trees`, `cubes_meet_trees_both`, `cubes_meet_trees_one`,
  `recorded_layouts_collide`: **`AccCubesFit` at the recorded base does not keep the cube
  cells off the trees' cells.**
* `room_after_trees`: the room when the cubes start after the trees.
-/

namespace ProtogaLattice.Tests.TwoSlotRSizeChain

open ProtogaLattice ProtogaLattice.Exec.Circuit.TwoSlotStep
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.IVC.DirectFresh
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRDirectCloseHidden

/-- **The first message's cells with the points are more than `2^25`**: the first table's
`2^25 + 256` and the 408 point cells. The measured precommitted table has `2^25` cells. -/
theorem firstGroup_exceeds_measured :
    firstWidth 21 2 = 2 ^ 25 + 256 ∧ 2 ^ 25 < firstWidth 21 2 + 2 * pointBlock (6 + 20) 25 ∧
      firstWidth 21 2 + 2 * pointBlock (6 + 20) 25 = 2 ^ 25 + 664 := by
  norm_num [firstWidth, pointBlock]

/-- **The first table is not an aligned block of the `2^29` cells.** It starts at cell
`131 · 2^21`, which is not a multiple of `2^25`, and it crosses the boundary `144 · 2^21`
between two aligned blocks of `2^25` cells. -/
theorem firstTable_unaligned :
    (131 * 2 ^ 21) % 2 ^ 25 ≠ 0 ∧ 131 * 2 ^ 21 < 144 * 2 ^ 21 ∧
      144 * 2 ^ 21 < 131 * 2 ^ 21 + firstWidth 21 2 ∧ (144 * 2 ^ 21) % 2 ^ 25 = 0 := by
  norm_num [firstWidth]

/-- **The room if the first message is one aligned block of `2^26` cells**, a scenario and not
the register's layout: the block `[160 · 2^21, 192 · 2^21)`, the cells before the first slot's
end at `131 · 2^21` kept, and the trees' `2^19` cells. The free cells are 194,510,848, below
the 223,967,409 of the joint block's bound with both accumulators, and the bound on the block
falls to 1,312,115 rows, below the joint shape's 1,739,022. -/
theorem alignedFirst_room :
    2 ^ 29 - 131 * 2 ^ 21 - 2 ^ 26 - 2 ^ 19 = 194510848 ∧ 194510848 < 223967409 ∧
      103974891 + 69 * 1312115 ≤ 194510848 ∧ 194510848 < 103974891 + 69 * 1312116 ∧
      1312115 < 1739022 := by
  norm_num

/-- **The measured rows with a seventh power are within the room of `alignedFirst_room`.**
The bound there is on the rows with a seventh power and its last comparison is with the count
of all rows, 1,739,022. The measured count of rows with a seventh power is at most 117,048
(`TwoSlotRCubeCount.measured_sevenths`). It is within 1,312,115, and within the bounds 430,703
and 412,111 of the map of `TwoSlotRDirectCloseAligned.aligned_bounds` with that block, which
are lower because the cubes there are the cells after the trees alone. -/
theorem alignedFirst_measured :
    117048 ≤ 412111 ∧ 412111 ≤ 430703 ∧ 430703 ≤ 1312115 ∧ 1312115 - 117048 = 1195067 := by
  norm_num

/-- The trees' cells of `rTreeSizes`: the `2^19` cells from `148 · 2^21`. -/
def treeCell (x : ℕ) : Prop :=
  148 * 2 ^ 21 ≤ x ∧ x < 148 * 2 ^ 21 + 4 * (8 * 2 ^ (max 13 13 + 1))

/-- **With both accumulators, a run of cube cells from the base of `rAccCubes_both` that
reaches past the trees holds every tree cell.** `AccCubesFit` does not exclude it. -/
theorem cubes_cover_trees (cells : ℕ) (reaches : 2 ^ 21 - 256 + 2 ^ 19 ≤ cells)
    (_fit : AccCubesFit 2 (147 * 2 ^ 21 + 256) cells) (x : ℕ) (tree : treeCell x) :
    147 * 2 ^ 21 + 256 ≤ x ∧ x < 147 * 2 ^ 21 + 256 + cells := by
  unfold treeCell at tree
  norm_num at tree reaches ⊢
  omega

/-- **The first tree cell is a cube cell as soon as the run has more than `2^21 − 256`
cells**, with both accumulators. -/
theorem cubes_meet_trees_both (cells : ℕ) (many : 2 ^ 21 - 256 < cells) :
    treeCell (148 * 2 ^ 21) ∧
      147 * 2 ^ 21 + 256 ≤ 148 * 2 ^ 21 ∧ 148 * 2 ^ 21 < 147 * 2 ^ 21 + 256 + cells := by
  unfold treeCell
  norm_num at many ⊢
  omega

/-- **The same with one accumulator**, at the base of `rAccCubes_one`, for a run of more than
`9 · 2^21 − 128` cells. -/
theorem cubes_meet_trees_one (cells : ℕ) (many : 9 * 2 ^ 21 - 128 < cells) :
    treeCell (148 * 2 ^ 21) ∧
      139 * 2 ^ 21 + 128 ≤ 148 * 2 ^ 21 ∧ 148 * 2 ^ 21 < 139 * 2 ^ 21 + 128 + cells := by
  unfold treeCell
  norm_num at many ⊢
  omega

/-- **The two layouts are both inside the table and share cells.** A run of the joint block's
223,967,409 cells satisfies `AccCubesFit` at the recorded base, `rTreeSizes` holds, and cell
`148 · 2^21` belongs to both. -/
theorem recorded_layouts_collide :
    AccCubesFit 2 (147 * 2 ^ 21 + 256) 223967409 ∧
      TreeSizes (6 + 20) 25 29 7 13 13 (148 * 2 ^ 21) ∧
      treeCell (148 * 2 ^ 21) ∧
      147 * 2 ^ 21 + 256 ≤ 148 * 2 ^ 21 ∧ 148 * 2 ^ 21 < 147 * 2 ^ 21 + 256 + 223967409 := by
  refine ⟨?_, rTreeSizes, ?_, by norm_num, by norm_num⟩
  · norm_num [AccCubesFit, firstWidth]
  · unfold treeCell
    norm_num

/-- **The room once the cubes start after the trees**: 225,968,128 cells, where the recorded
room is 228,589,312. With the bounds `103,974,891 + 69 b` and `105,257,739 + 69 b` on the cube
cells, the block's bound falls from 1,806,006 to 1,768,017 rows with 9 children and from
1,787,414 to 1,749,425 with 10. The joint shape's 1,739,022 rows are within both, by 10,403
rows with 10 children. -/
theorem room_after_trees :
    2 ^ 29 - (147 * 2 ^ 21 + 256) = 228589312 ∧
      2 ^ 29 - 310902784 = 225968128 ∧
      103974891 + 69 * 1768017 ≤ 225968128 ∧ 225968128 < 103974891 + 69 * 1768018 ∧
      105257739 + 69 * 1749425 ≤ 225968128 ∧ 225968128 < 105257739 + 69 * 1749426 ∧
      225968128 < 103974891 + 69 * 1806006 ∧ 225968128 < 105257739 + 69 * 1787414 ∧
      1739022 ≤ 1749425 ∧ 1749425 - 1739022 = 10403 := by
  norm_num

end ProtogaLattice.Tests.TwoSlotRSizeChain

#audit_axioms ProtogaLattice.Tests.TwoSlotRSizeChain.firstGroup_exceeds_measured
#audit_axioms ProtogaLattice.Tests.TwoSlotRSizeChain.firstTable_unaligned
#audit_axioms ProtogaLattice.Tests.TwoSlotRSizeChain.alignedFirst_room
#audit_axioms ProtogaLattice.Tests.TwoSlotRSizeChain.alignedFirst_measured
#audit_axioms ProtogaLattice.Tests.TwoSlotRSizeChain.cubes_cover_trees
#audit_axioms ProtogaLattice.Tests.TwoSlotRSizeChain.cubes_meet_trees_both
#audit_axioms ProtogaLattice.Tests.TwoSlotRSizeChain.cubes_meet_trees_one
#audit_axioms ProtogaLattice.Tests.TwoSlotRSizeChain.recorded_layouts_collide
#audit_axioms ProtogaLattice.Tests.TwoSlotRSizeChain.room_after_trees
