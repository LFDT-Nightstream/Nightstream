import ProtogaLattice.Proofs.Compression.Fresh.Direct.SeventhCount
import tests.V1R.TwoSlotRDirectCloseCubed
import tests.V1R.TwoSlotRBlockFit
import tests.V1R.TwoSlotRDirectCloseAccSetup
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the rows with a seventh power, and the room for their cubes

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10. The
register with cube members (`tests/V1R/TwoSlotRDirectCloseCubed.lean`) needs one committed
cell for each row with a seventh power of each hosted slot, and one for each row of the
closing lane. Here those rows are counted for the deployed step circuits, and the cells are
set against the free cells of the main table at each shape.

The counts are upper bounds. A row is counted when its seventh form is written with a
constant or a term (`seventhRows`), and every row of variant R is counted: 120,270 of the light
circuit, 1,374,043 of the refresh circuit with 9 children and 1,392,635 with 10. The block
is any, so its rows are a parameter: `seventhRows B.rows`, at most `B.rows.length`.

* `rStep_sevenths_le`, `rLight_sevenths`, `rLight_sevenths_rows`, `rRefresh_sevenths`,
  `rRefresh_sevenths_ten`: **the rows with a seventh power of each deployed step circuit.**
* `rLaneRows`, `rCubeCells`, `rCubeCells_le`: **the cube cells of the register at a shape.**
* `CubesFit`: the cells are in the table, between the closing lane's columns and the slots
  or past the slots.
* `smallest_tables_full`: the tables of `2^22` and `2^24` cells have no cell past their slots.
* `rCubes_oneStep`, `rCubes_sevenStep`, `rCubes_beforeRefresh`, `rCubes_bothKinds`,
  `rCubes_bothKinds_ten`: **the cubes fit each shape's table without growing it**, for a block
  with at most 1,859,620, 161,511, 1,878,617, 2,537,199 and 2,518,607 rows whose seventh form
  is written.
* `oneStepWideShape`, `sevenStepWideShape`, `rCubes_oneStepWide`, `rCubes_sevenStepWide`: with
  one more variable, one step holds a block of 4,017,420 such rows and 7 steps one of
  2,267,863.
* `rAccLaneRows`, `rAccLane_rows`, `rAccCubeCells`, `rAccCubeCells_le`, `AccCubesFit`: **the
  cube cells past the first refresh**, with four cells of `ℤ_q` for each row with a seventh
  power of each hosted accumulator's circuit.
* `rAccCubes_one`, `rAccCubes_both`, `rAccCubes_one_ten`, `rAccCubes_both_ten`: **they fit
  the `2^29` cells**, for a block with at most 2,128,810, 1,806,006, 2,111,296 and 1,787,414
  rows whose seventh form is written. `acc_table_needs_29`: no smaller table holds the
  register there.
* `measured_rows`: the measured blocks' rows are within every bound but that of 7 steps in
  `2^24` cells.
* `measured_sevenths`: the measured count of rows whose seventh form is written, at most
  117,048 for the joint block, is within every bound, that of 7 steps in `2^24` cells too.
-/

namespace ProtogaLattice.Tests.TwoSlotRCubeCount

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseTransferTen
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.TwoSlotRIdealTen ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
open ProtogaLattice.RoK.PermQuery
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
  ProtogaLattice.Tests.TwoSlotRBlockFit ProtogaLattice.Tests.TwoSlotRDirectCloseCubed
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Count

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

/-- **A kind's step circuit has at most as many rows with a seventh power as its rows of
variant R and its block have rows whose seventh form is written**, at any side gadgets. The 8
link rows have none. -/
theorem rStep_sevenths_le (kind : CircuitKind) :
    sevenths ((rSteps children hK params seed circuits B T Ms lays words).cs kind) ≤
      seventhRows (rRows (rFolds children hK params seed circuits B kind)
        (rTags children params seed circuits B T) (Ms kind)) +
      seventhRows (kindBlock (rTwoSlot children params seed circuits B) kind).rows := by
  cases kind
  · exact (sevenths_linkedCCS_le 4 _).trans (seventhRows_assemble_le _ _ _ _)
  · exact (sevenths_linkedCCS_le 4 _).trans (seventhRows_assemble_le _ _ _ _)

/-- **The deployed light circuit has at most `120,270 + seventhRows B.rows` rows with a seventh
power**, at any number of children: its 120,270 rows of variant R and the block's. -/
theorem rLight_sevenths :
    sevenths ((rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs .light) ≤
      120270 + seventhRows B.rows := by
  refine (rStep_sevenths_le children hK params seed circuits B T _ lays words .light).trans
    (Nat.add_le_add_right ?_ _)
  exact (seventhRows_le_length _).trans
    (rDeployed_light children hK params seed circuits B T).2.le

/-- **The deployed light circuit has at most as many rows with a seventh power as it has
rows before its unused ones**: 120,270 and the block's. -/
theorem rLight_sevenths_rows :
    sevenths ((rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs .light) ≤
      120270 + B.rows.length :=
  (rLight_sevenths children hK params seed circuits B T lays words).trans
    (Nat.add_le_add_left (seventhRows_le_length _) _)

end Count

section Refresh

variable (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The deployed refresh circuit with 9 children has at most 1,374,043 rows with a seventh
power**, whatever the block: its rows of variant R. The rest block has none. -/
theorem rRefresh_sevenths :
    sevenths ((rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) lays words).cs .refresh) ≤ 1374043 := by
  refine (rStep_sevenths_le 9 nine_children params seed circuits B T _ lays words .refresh).trans
    ?_
  have rest : seventhRows (kindBlock (rTwoSlot 9 params seed circuits B) .refresh).rows = 0 :=
    seventhRows_rest _
  rw [rest, Nat.add_zero]
  exact (seventhRows_le_length _).trans (rDeployed_refresh params seed circuits B T).2.le

/-- **With 10 children, at most 1,392,635.** -/
theorem rRefresh_sevenths_ten :
    sevenths ((rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) lays words).cs .refresh) ≤ 1392635 := by
  refine (rStep_sevenths_le 10 ten_children params seed circuits B T _ lays words
    .refresh).trans ?_
  have rest : seventhRows (kindBlock (rTwoSlot 10 params seed circuits B) .refresh).rows = 0 :=
    seventhRows_rest _
  rw [rest, Nat.add_zero]
  exact (seventhRows_le_length _).trans (rDeployed_refresh_ten params seed circuits B T).2.le

end Refresh

/-! ## The cube cells of a register and the room for them -/

/-- **The closing lane's rows** in a register of `cap` places a kind: its `56,602 + 610 cap`
rows and the `cap + 1` rows of the register of the light kind alone. -/
def rLaneRows (cap : ℕ) : ℕ :=
  56603 + 611 * cap

/-- **A run of one step in a table of `2^23` cells.** -/
def oneStepWideShape : RegisterShape :=
  ⟨false, 0, 0, 23, by norm_num, by norm_num, by norm_num, by norm_num [registerStride]⟩

/-- **A run of at most 7 steps in a table of `2^25` cells.** -/
def sevenStepWideShape : RegisterShape :=
  ⟨false, 6, 3, 25, by norm_num, by norm_num, by norm_num, by norm_num [registerStride]⟩

/-- **`cells` cube cells from `cubeBase` fit the main table of a shape**: they are cells of
the table, and they are either between the closing lane's `60,648 + 626 cap` columns and the
step slots, or past the step slots. -/
def CubesFit (s : RegisterShape) (cubeBase cells : ℕ) : Prop :=
  cubeBase + cells ≤ 2 ^ s.wVars ∧
    (60648 + 626 * s.cap ≤ cubeBase ∧ cubeBase + cells ≤ 2 ^ 21 ∨
      2 ^ 21 + registerStride s.both * (s.cap + 1) * 2 ^ 21 ≤ cubeBase)

/-- **The step slots of the smallest tables end at the table's last cell**: the tables of
`2^22` cells for one step and of `2^24` cells for 7 steps have no cell past their slots. -/
theorem smallest_tables_full :
    2 ^ 21 + registerStride oneStepShape.both * (oneStepShape.cap + 1) * 2 ^ 21 =
        2 ^ oneStepShape.wVars ∧
      2 ^ 21 + registerStride sevenStepShape.both * (sevenStepShape.cap + 1) * 2 ^ 21 =
        2 ^ sevenStepShape.wVars := by
  constructor <;> norm_num [oneStepShape, sevenStepShape, registerStride]

section Cells

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The cube cells of the deployed register at a shape**: one for each row with a seventh
power of each hosted slot of each kind, and one for each of `rLaneRows` rows of the closing
lane (`Register.cubeCount`). -/
noncomputable def rCubeCells (s : RegisterShape) : ℕ :=
  Register.cubeCount (fun kind : CircuitKind =>
    (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs kind)
    (registerCount s.cap s.both) (rLaneRows s.cap)

/-- **The cube cells are at most the count below**, for a block with at most `b` rows whose
seventh form is written and a refresh circuit with at most `R` rows with a seventh power. -/
theorem rCubeCells_le (s : RegisterShape) (b R : ℕ) (block : seventhRows B.rows ≤ b)
    (refresh : s.both = true → sevenths ((rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs .refresh) ≤ R) :
    rCubeCells children hK params seed circuits B T lays words s ≤
      (s.cap + 1) * (120270 + b) + (if s.both then (s.cap + 1) * R else 0) + rLaneRows s.cap := by
  unfold rCubeCells Register.cubeCount
  have light := (rLight_sevenths children hK params seed circuits B T lays words).trans
    (Nat.add_le_add_left block _)
  refine Nat.add_le_add_right (Nat.add_le_add (Nat.mul_le_mul_left _ light) ?_) _
  cases both : s.both
  · simp [registerCount]
  · simpa [registerCount] using Nat.mul_le_mul_left (s.cap + 1) (refresh both)

/-- **One step, `2^22` cells.** The cubes fit between the closing lane's columns and the slot,
for a block with at most 1,859,620 rows whose seventh form is written. -/
theorem rCubes_oneStep (block : seventhRows B.rows ≤ 1859620) :
    CubesFit oneStepShape 60648
      (rCubeCells children hK params seed circuits B T lays words oneStepShape) := by
  have count := rCubeCells_le children hK params seed circuits B T lays words oneStepShape _ 0
    block (fun both => by cases both)
  norm_num [oneStepShape, rLaneRows] at count
  norm_num [CubesFit, oneStepShape, registerStride]
  omega

/-- **One step, `2^23` cells.** The cubes fit past the slot, for a block with at most
4,017,420 such rows. -/
theorem rCubes_oneStepWide (block : seventhRows B.rows ≤ 4017420) :
    CubesFit oneStepWideShape (2 * 2 ^ 21)
      (rCubeCells children hK params seed circuits B T lays words oneStepWideShape) := by
  have count := rCubeCells_le children hK params seed circuits B T lays words oneStepWideShape
    _ 0 block (fun both => by cases both)
  norm_num [oneStepWideShape, rLaneRows] at count
  norm_num [CubesFit, oneStepWideShape, registerStride]
  omega

/-- **At most 7 steps, `2^24` cells.** The cubes fit between the closing lane's columns and
the slots, for a block with at most 161,511 such rows. -/
theorem rCubes_sevenStep (block : seventhRows B.rows ≤ 161511) :
    CubesFit sevenStepShape 64404
      (rCubeCells children hK params seed circuits B T lays words sevenStepShape) := by
  have count := rCubeCells_le children hK params seed circuits B T lays words sevenStepShape _ 0
    block (fun both => by cases both)
  norm_num [sevenStepShape, rLaneRows] at count
  norm_num [CubesFit, sevenStepShape, registerStride]
  omega

/-- **At most 7 steps, `2^25` cells.** The cubes fit past the slots, for a block with at most
2,267,863 such rows. -/
theorem rCubes_sevenStepWide (block : seventhRows B.rows ≤ 2267863) :
    CubesFit sevenStepWideShape (8 * 2 ^ 21)
      (rCubeCells children hK params seed circuits B T lays words sevenStepWideShape) := by
  have count := rCubeCells_le children hK params seed circuits B T lays words
    sevenStepWideShape _ 0 block (fun both => by cases both)
  norm_num [sevenStepWideShape, rLaneRows] at count
  norm_num [CubesFit, sevenStepWideShape, registerStride]
  omega

/-- **Before the first refresh, 65 slots, `2^28` cells.** The cubes fit past the slots, for a
block with at most 1,878,617 such rows. -/
theorem rCubes_beforeRefresh (block : seventhRows B.rows ≤ 1878617) :
    CubesFit beforeRefreshShape (66 * 2 ^ 21)
      (rCubeCells children hK params seed circuits B T lays words beforeRefreshShape) := by
  have count := rCubeCells_le children hK params seed circuits B T lays words
    beforeRefreshShape _ 0 block (fun both => by cases both)
  norm_num [beforeRefreshShape, rLaneRows] at count
  norm_num [CubesFit, beforeRefreshShape, registerStride]
  omega

end Cells

section Both

variable (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **Both kinds, 65 slots a kind, `2^29` cells, 9 children.** The cubes fit past the slots,
for a block with at most 2,537,199 rows whose seventh form is written. -/
theorem rCubes_bothKinds (block : seventhRows B.rows ≤ 2537199) :
    CubesFit bothKindsShape (131 * 2 ^ 21)
      (rCubeCells 9 nine_children params seed circuits B T lays words bothKindsShape) := by
  have count := rCubeCells_le 9 nine_children params seed circuits B T lays words
    bothKindsShape _ _ block (fun _ => rRefresh_sevenths params seed circuits B T lays words)
  norm_num [bothKindsShape, rLaneRows] at count
  norm_num [CubesFit, bothKindsShape, registerStride]
  omega

/-- **The same with 10 children**, for a block with at most 2,518,607 such rows. -/
theorem rCubes_bothKinds_ten (block : seventhRows B.rows ≤ 2518607) :
    CubesFit bothKindsShape (131 * 2 ^ 21)
      (rCubeCells 10 ten_children params seed circuits B T lays words bothKindsShape) := by
  have count := rCubeCells_le 10 ten_children params seed circuits B T lays words
    bothKindsShape _ _ block
    (fun _ => rRefresh_sevenths_ten params seed circuits B T lays words)
  norm_num [bothKindsShape, rLaneRows] at count
  norm_num [CubesFit, bothKindsShape, registerStride]
  omega

end Both

/-! ## Past the first refresh -/

/-- **The closing lane's rows past the first refresh**: its 866,946 rows at 134 openings a
kind and the 348 added rows. -/
def rAccLaneRows : ℕ :=
  867294

/-- **The cube cells from `cubeBase` fit the main table past the first refresh**, with `a`
hosted accumulators: they are past the first message's cells, which end at
`131 · 2^21 + firstWidth 21 a`, and inside the `2^29` cells. -/
def AccCubesFit (a cubeBase cells : ℕ) : Prop :=
  131 * 2 ^ 21 + firstWidth 21 a ≤ cubeBase ∧ cubeBase + cells ≤ 2 ^ 29

section Acc

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

/-- **The closing lane's rows and its added rows past the first refresh are
`rAccLaneRows`.** -/
theorem rAccLane_rows
    (P : ClosePublic RField (stepShape (rTwoSlot children params seed circuits B) rColumns).zw
      (6 + 20) 25 134) :
    (closeRows (cap := 64) (h := 16)
        (stepShape (rTwoSlot children params seed circuits B) rColumns)
        (rTags children params seed circuits B T) (rVerifierStep T).acc (rAcc_arity_pos T)
        (rAcc_arity_two T)
        (rScheme children hK params seed circuits B T Ms lays words).scheme.key P).length +
      (2 * 134 + 2 * (4 + 36)) = rAccLaneRows := by
  rw [closeRows_length]
  change closeLaneHeight (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 134 + 11 +
    (2 * 134 + 2 * (4 + 36)) = _
  rw [(closeLane_r_134 _ rfl rfl rfl).2.1]
  rfl

/-- **The cube cells of the deployed register past the first refresh**, with `a` hosted
accumulators: the cells of both kinds' 65 slots and of the closing lane's `rAccLaneRows` rows
(`Register.cubeCount`), and for each hosted accumulator four cells of `ℤ_q` for each row with
a seventh power of its kind's circuit, the two coordinates over `F_{q^2}` of the cube in
`F_{q^4}` (`towerWeights`). -/
noncomputable def rAccCubeCells (a : ℕ) : ℕ :=
  Register.cubeCount (fun kind : CircuitKind =>
    (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs kind)
    (fun _ => 64 + 1) rAccLaneRows +
  4 * ((if 0 < a then sevenths ((rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs .light) else 0) +
    if 1 < a then sevenths ((rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs .refresh) else 0)

/-- **The cube cells past the first refresh are at most `69 (120,270 + b + R) + 867,294`**,
for a block with at most `b` rows whose seventh form is written and a refresh circuit with at
most `R` rows with a seventh power. -/
theorem rAccCubeCells_le (a b R : ℕ) (block : seventhRows B.rows ≤ b)
    (refresh : sevenths ((rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs .refresh) ≤ R) :
    rAccCubeCells children hK params seed circuits B T lays words a ≤
      65 * (120270 + b) + 65 * R + 867294 +
        4 * ((if 0 < a then 120270 + b else 0) + if 1 < a then R else 0) := by
  unfold rAccCubeCells Register.cubeCount rAccLaneRows
  have light := (rLight_sevenths children hK params seed circuits B T lays words).trans
    (Nat.add_le_add_left block _)
  have first : (if 0 < a then sevenths ((rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs .light) else 0) ≤
      if 0 < a then 120270 + b else 0 := by
    split_ifs
    · exact light
    · exact le_rfl
  have second : (if 1 < a then sevenths ((rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).cs .refresh) else 0) ≤
      if 1 < a then R else 0 := by
    split_ifs
    · exact refresh
    · exact le_rfl
  exact Nat.add_le_add (Nat.add_le_add_right (Nat.add_le_add (Nat.mul_le_mul_left _ light)
    (Nat.mul_le_mul_left _ refresh)) _) (Nat.mul_le_mul_left _ (Nat.add_le_add first second))

end Acc

section AccFits

variable (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **Past the first refresh with the light kind's accumulator, `2^29` cells, 9 children.**
The cubes fit past the first message's cells, for a block with at most 2,128,810 rows whose
seventh form is written. -/
theorem rAccCubes_one (block : seventhRows B.rows ≤ 2128810) :
    AccCubesFit 1 (139 * 2 ^ 21 + 128)
      (rAccCubeCells 9 nine_children params seed circuits B T lays words 1) := by
  have count := rAccCubeCells_le 9 nine_children params seed circuits B T lays words 1 _ _
    block (rRefresh_sevenths params seed circuits B T lays words)
  norm_num at count
  norm_num [AccCubesFit, firstWidth]
  omega

/-- **With both accumulators**, for a block with at most 1,806,006 such rows. -/
theorem rAccCubes_both (block : seventhRows B.rows ≤ 1806006) :
    AccCubesFit 2 (147 * 2 ^ 21 + 256)
      (rAccCubeCells 9 nine_children params seed circuits B T lays words 2) := by
  have count := rAccCubeCells_le 9 nine_children params seed circuits B T lays words 2 _ _
    block (rRefresh_sevenths params seed circuits B T lays words)
  norm_num at count
  norm_num [AccCubesFit, firstWidth]
  omega

/-- **With 10 children and the light kind's accumulator**, for a block with at most 2,111,296
such rows. -/
theorem rAccCubes_one_ten (block : seventhRows B.rows ≤ 2111296) :
    AccCubesFit 1 (139 * 2 ^ 21 + 128)
      (rAccCubeCells 10 ten_children params seed circuits B T lays words 1) := by
  have count := rAccCubeCells_le 10 ten_children params seed circuits B T lays words 1 _ _
    block (rRefresh_sevenths_ten params seed circuits B T lays words)
  norm_num at count
  norm_num [AccCubesFit, firstWidth]
  omega

/-- **With 10 children and both accumulators**, for a block with at most 1,787,414 such
rows. -/
theorem rAccCubes_both_ten (block : seventhRows B.rows ≤ 1787414) :
    AccCubesFit 2 (147 * 2 ^ 21 + 256)
      (rAccCubeCells 10 ten_children params seed circuits B T lays words 2) := by
  have count := rAccCubeCells_le 10 ten_children params seed circuits B T lays words 2 _ _
    block (rRefresh_sevenths_ten params seed circuits B T lays words)
  norm_num at count
  norm_num [AccCubesFit, firstWidth]
  omega

end AccFits

/-- **A table of `2^28` cells does not hold the register past the first refresh**: the first
message's cells alone end past it. So the cube cells neither force nor allow another size
than `2^29` there. -/
theorem acc_table_needs_29 (a : ℕ) : 2 ^ 28 < 131 * 2 ^ 21 + firstWidth 21 a := by
  unfold firstWidth
  omega

/-- **The measured blocks' rows against the bounds.** The joint shape's 1,739,022 rows, and
so each measured block's, are within the bound of every case but that of 7 steps in `2^24`
cells, which holds 161,511; they are within the bound of 7 steps in `2^25` cells. -/
theorem measured_rows :
    wasmShape.rows ≤ jointShape.rows ∧ interleavingShape.rows ≤ jointShape.rows ∧
      jointShape.rows ≤ 1859620 ∧ jointShape.rows ≤ 1878617 ∧ jointShape.rows ≤ 2518607 ∧
      jointShape.rows ≤ 2267863 ∧ jointShape.rows ≤ 1787414 ∧
      161511 < interleavingShape.rows := by
  norm_num [wasmShape, interleavingShape, jointShape]

/-- **The measured rows whose seventh form is written against the bounds.** The bounds of this
file are on `seventhRows` of the block's rows, which `measured_rows` compares with the count
of all rows. The measurement is the row probe's at commit 5766dda4 for the create transition:
7,868 such rows in the WASM block and 109,164 in the interleaving block, and for the joint
block their sum 117,032 and at most 16 rows of joining, 117,048. The joint block's count is
that sum and not a measurement of the joint block. It is within every bound, the 161,511 of
7 steps in `2^24` cells too, and it is below the count of all rows by 1,621,974. -/
theorem measured_sevenths :
    7868 + 109164 = 117032 ∧ 117032 + 16 = 117048 ∧ 117048 ≤ 161511 ∧ 161511 ≤ 1787414 ∧
      1787414 ≤ 1859620 ∧ 1859620 ≤ 1878617 ∧ 1878617 ≤ 2267863 ∧ 2267863 ≤ 2518607 ∧
      jointShape.rows - 117048 = 1621974 := by
  norm_num [wasmShape, interleavingShape, jointShape]

end ProtogaLattice.Tests.TwoSlotRCubeCount

#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rStep_sevenths_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rLight_sevenths
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rLight_sevenths_rows
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rRefresh_sevenths
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rRefresh_sevenths_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.smallest_tables_full
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rCubeCells_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rCubes_oneStep
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rCubes_oneStepWide
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rCubes_sevenStep
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rCubes_sevenStepWide
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rCubes_beforeRefresh
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rCubes_bothKinds
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rCubes_bothKinds_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rAccLane_rows
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rAccCubeCells_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rAccCubes_one
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rAccCubes_both
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rAccCubes_one_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.rAccCubes_both_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.acc_table_needs_29
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.measured_rows
#audit_axioms ProtogaLattice.Tests.TwoSlotRCubeCount.measured_sevenths
