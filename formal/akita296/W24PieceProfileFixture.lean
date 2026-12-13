import W24PieceProfile
import W24ProfileFixture

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture
open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate (linked512)
open ProtogaLattice.Exec.IVC.HeterogeneousCreate
open ProtogaLattice.Exec.Memory
open ProtogaLattice.Math
open ProtogaLattice.Akita.Fresh24.Profile (BooleanRowPattern)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
open Fin.CommRing

variable (C : Create)

open ProtogaLattice.Akita.Fresh24.Profile.Fixture (Entry)

def wasm : Entry := ⟨1, 1389142, 1420897, 2196731, 2867098⟩

def entry : Fin 5 → Entry := ![wasm, wasm, wasm, wasm, Profile.Fixture.interleaving]

theorem measured (j : Fin 5) :
    (entry j).direct = ![3677645, 3677645, 3677645, 3677645, 1716566] j ∧
    (entry j).used = ![4376122, 4376122, 4376122, 4376122, 1859095] j ∧
    (entry j).firstBit = ![1480914, 1480914, 1480914, 1480914, 1176638] j := by
  fin_cases j <;> decide +kernel

theorem minimal_cube (j : Fin 5) :
    2 ^ (rounds j - 1) < (entry j).used ∧
    (entry j).used ≤ 2 ^ rounds j ∧ (entry j).direct ≤ 2 ^ rounds j := by
  fin_cases j <;> decide +kernel

variable (c : Fin 5)

abbrev memory := MemoryApp.memoryCells (C.runFor c).plan.toGeometry (C.runFor c).app (C.runFor c).n

structure RunMatches {cols : ℕ} (R : Run cols) (seed : List UInt8) (x : Entry) : Prop where
  steps : R.n = x.steps
  memoryColumns : (MemoryApp.memoryCells R.plan.toGeometry R.app R.n).k = x.memoryColumns
  memoryRows : (MemoryApp.memoryCells R.plan.toGeometry R.app R.n).used = x.memoryRows
  appColumns : R.cells.k = x.appColumns
  appRows : R.cells.used = x.appRows
  firstLane : R.spans[x.memoryColumns]? = some .lane
  unmasked : ∀ i : Fin (2 ^ cols), i.val = x.firstBit →
    ¬ BooleanRowPattern (Circuit.CompactLane.assembled
      (Circuit.CompactLane.base R.colFits seed R.block R.spans) R.colFits).dk.cs i

abbrev Matches (x : Entry) := RunMatches (C.runFor c) C.seed x

variable {C c} {x : Entry}

theorem matching_columns (h : Matches C c x) : columns C c = x.direct := by
  let r := C.runFor c
  change Circuit.CompactLane.firstColumn + ((memory C c).k +
    (MemoryApp.copies r.plan.toGeometry r.app r.n r.cells).k) = _
  rw [(MemoryApp.copies_sizes ..).1, show (memory C c).k = _ from h.memoryColumns]
  change Circuit.CompactLane.firstColumn + (x.memoryColumns + (C.runFor c).n * (C.runFor c).cells.k) = _
  rw [h.steps, h.appColumns]
  rfl

theorem matching_rows (h : Matches C c x) :
    Circuit.CompactLane.firstRow + (C.runFor c).block.rows.length = x.used := by
  let r := C.runFor c
  have count (b : Circuit.CellBlock fieldModulus) :
      (Circuit.Block.ofCells b : Circuit.Block fieldModulus 4).rows.length = b.used := by
    simp only [Circuit.Block.ofCells, List.length_map, List.length_range]
  unfold IVC.HeterogeneousCreate.Run.block
  rw [count]
  change Circuit.CompactLane.firstRow + ((memory C c).used +
    (MemoryApp.copies r.plan.toGeometry r.app r.n r.cells).used) = _
  rw [(MemoryApp.copies_sizes ..).2, show (memory C c).used = _ from h.memoryRows]
  change Circuit.CompactLane.firstRow + (x.memoryRows + (C.runFor c).n * (C.runFor c).cells.used) = _
  rw [h.steps, h.appRows]
  rfl

theorem uncovered (h : Matches C c x) : ∃ col, Uncovered C c col := by
  have fit := compact_fits C c
  have len := (List.getElem?_eq_some_iff.mp h.firstLane).choose
  have inBlock := Nat.add_lt_add_left len Circuit.CompactLane.firstColumn
  have inCube := inBlock
  rw [fit.2.2.1] at inCube
  let i : Fin (2 ^ Create.columns c) := ⟨x.firstBit, inCube.trans_le fit.2.1⟩
  let col := (binEquiv (Create.columns c)).symm i
  have pos : i.val ≠ 0 := by
    change Circuit.CompactLane.firstColumn + x.memoryColumns ≠ 0
    unfold Circuit.CompactLane.firstColumn
    omega
  have eq : binEquiv (Create.columns c) col = i := Equiv.apply_symm_apply _ _
  refine ⟨col, ?_, h.unmasked _ (congrArg Fin.val eq)⟩
  have width := spanLayoutC_width_pos (c := col)
    (by rw [Ne, ← binEquiv_eq_zero_iff, eq]; exact pos) (by decide)
    (by rw [eq]; exact inBlock) fit.2.2.2
  change spanWidth (Create.columns c) (2 ^ 19) 64 41 Circuit.CompactLane.firstColumn (C.runFor c).spans col = 1
  rw [spanWidth_eq width, eq, spanPlace, ite_eq_right pos,
    ite_eq_right (show ¬ i.val < Circuit.CompactLane.firstColumn from
      Nat.not_lt.mpr (Nat.le_add_right _ _))]
  rw [show i.val - Circuit.CompactLane.firstColumn = x.memoryColumns from
    Nat.add_sub_cancel_left _ _, h.firstLane]
  rfl

/-- Bind the three templates once each. The two statements for each WASM run use the same template. -/
structure RegisteredShape (C : Create) : Prop where
  coordinator : Matches C 0 wasm
  utxo : Matches C 2 wasm
  interleaving : Matches C 4 Profile.Fixture.interleaving

theorem matchesEntry (h : RegisteredShape C) (j : Fin 5) : Matches C j (entry j) := by
  fin_cases j
  · exact h.coordinator
  · exact h.coordinator
  · exact h.utxo
  · exact h.utxo
  · exact h.interleaving

theorem size (h : RegisteredShape C) : Size C := by
  refine ⟨fun j => uncovered (matchesEntry h j), ?_, ?_⟩
  · intro j
    change (columns C j + 2 ^ 15 - 1) / 2 ^ 15 = chunks j
    rw [matching_columns (matchesEntry h j)]
    fin_cases j <;> decide +kernel
  · intro j
    exact (matching_rows (matchesEntry h j)).trans_le (minimal_cube j).2.1

theorem heights (h : RegisteredShape C) (j : Fin 5) :
    2 ^ (rounds j - 1) < usedRows C j ∧ usedRows C j ≤ 2 ^ rounds j := by
  rw [usedRows, matching_rows (matchesEntry h j)]
  exact ⟨(minimal_cube j).1, (minimal_cube j).2.1⟩

theorem direct_columns (h : RegisteredShape C) :
    (direct C).directCols = ![3677645, 3677645, 3677645, 3677645, 1716566] := by
  funext j
  exact (matching_columns (matchesEntry h j)).trans (measured j).1

noncomputable def registration (h : RegisteredShape C) (m : C.Checked) (input : Input C) :
    Registered := register C m (size h) input


private def checkObserved (json memoryJson : Lean.Json) : Except String Unit := do
  let #[row, legacy] ← json.getArr? | throw "unexpected Medium registration count"
  let block ← memoryJson.getObjVal? "block"
  let field (obj : Lean.Json) (key : String) := obj.getObjVal? key >>= Lean.Json.getNat?
  unless (← row.getObjVal? "name" >>= Lean.Json.getStr?) == "medium" &&
      (← row.getObjVal? "protocol" >>= Lean.Json.getStr?) == "CompactV2" &&
      (← legacy.getObjVal? "protocol" >>= Lean.Json.getStr?) == "V1" &&
      (← field block "own_columns") == wasm.memoryColumns &&
      (← field block "used_rows") == wasm.memoryRows &&
      (← field row "steps") == wasm.steps &&
      (← field row "application_lanes") + (← field row "application_fields") == wasm.appColumns &&
      (← field row "application_rows") == wasm.appRows &&
      (← field row "first_column") == Circuit.CompactLane.firstColumn &&
      (← field row "first_row") == Circuit.CompactLane.firstRow &&
      (← field row "direct_cols") == wasm.direct &&
      (← field row "assignment_len") == wasm.direct &&
      (← field row "used_rows") == wasm.used &&
      (← field row "first_uncovered") == wasm.firstBit &&
      (← field row "rounds") == rounds 0 &&
      (← field row "degree") == linked512.d 0 &&
      (← field row "named") == 5 do
    throw "Medium registration disagrees with the compact five-piece layout"

#eval show IO Unit from do
  let json ← IO.ofExcept (Lean.Json.parse (include_str "fixtures/w24_medium_registration.json"))
  let block ← IO.ofExcept (Lean.Json.parse (include_str "fixtures/memory_medium.json"))
  IO.ofExcept (checkObserved json block)

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture.measured
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture.minimal_cube
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture.matching_columns
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture.matching_rows
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture.uncovered
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture.matchesEntry
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture.size
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture.heights
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture.direct_columns
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture.registration

end ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.Fixture
