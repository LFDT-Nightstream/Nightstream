import W24Profile

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Profile.Fixture
open ProtogaLattice.Exec ProtogaLattice.Exec.Memory
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun
open ProtogaLattice.Math
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
open Fin.CommRing

structure Entry where
  steps : ℕ
  memoryColumns : ℕ
  memoryRows : ℕ
  appColumns : ℕ
  appRows : ℕ

def Entry.direct (x : Entry) : ℕ :=
  Circuit.CompactLane.firstColumn + (x.memoryColumns + x.steps * x.appColumns)

def Entry.used (x : Entry) : ℕ :=
  Circuit.CompactLane.firstRow + (x.memoryRows + x.steps * x.appRows)

def Entry.firstBit (x : Entry) : ℕ := Circuit.CompactLane.firstColumn + x.memoryColumns

variable (C : WholeRunClaims) (c : Fin 3)

def memory := MemoryApp.memoryCells (C.run c).plan.toGeometry (C.run c).app (C.run c).n

structure Matches (x : Entry) : Prop where
  steps : (C.run c).n = x.steps
  memoryColumns : (memory C c).k = x.memoryColumns
  memoryRows : (memory C c).used = x.memoryRows
  appColumns : (C.run c).cells.k = x.appColumns
  appRows : (C.run c).cells.used = x.appRows
  firstLane : (C.run c).spans[x.memoryColumns]? = some .lane
  unmasked : ∀ i : Fin (2 ^ C.cols c), i.val = x.firstBit →
    ¬ BooleanRowPattern (lanes (rows C) c).dk.cs i

variable {C c} {x : Entry}

theorem matching_columns (h : Matches C c x) : columns C c = x.direct := by
  let r := C.run c
  change Circuit.CompactLane.firstColumn + ((memory C c).k +
    (MemoryApp.copies r.plan.toGeometry r.app r.n r.cells).k) = _
  rw [(MemoryApp.copies_sizes ..).1, h.memoryColumns]
  change Circuit.CompactLane.firstColumn + (x.memoryColumns + (C.run c).n * (C.run c).cells.k) = _
  rw [h.steps, h.appColumns]
  rfl

theorem matching_rows (h : Matches C c x) :
    Circuit.CompactLane.firstRow + (C.run c).block.rows.length = x.used := by
  let r := C.run c
  have count (b : Circuit.CellBlock fieldModulus) :
      (Circuit.Block.ofCells b : Circuit.Block fieldModulus 4).rows.length = b.used := by
    simp only [Circuit.Block.ofCells, List.length_map, List.length_range]
  unfold IVC.HeterogeneousCreate.Run.block
  rw [count]
  change Circuit.CompactLane.firstRow + ((memory C c).used +
    (MemoryApp.copies r.plan.toGeometry r.app r.n r.cells).used) = _
  rw [(MemoryApp.copies_sizes ..).2, h.memoryRows]
  change Circuit.CompactLane.firstRow + (x.memoryRows + (C.run c).n * (C.run c).cells.used) = _
  rw [h.steps, h.appRows]
  rfl

theorem uncovered (h : Matches C c x) : ∃ col, Uncovered C c col := by
  have fit := compact_fits C c
  have len := (List.getElem?_eq_some_iff.mp h.firstLane).choose
  have inBlock := Nat.add_lt_add_left len Circuit.CompactLane.firstColumn
  have inCube := inBlock
  rw [fit.2.2.1] at inCube
  let i : Fin (2 ^ C.cols c) := ⟨x.firstBit, inCube.trans_le fit.2.1⟩
  let col := (binEquiv (C.cols c)).symm i
  have pos : i.val ≠ 0 := by
    change Circuit.CompactLane.firstColumn + x.memoryColumns ≠ 0
    unfold Circuit.CompactLane.firstColumn
    omega
  have eq : binEquiv (C.cols c) col = i := Equiv.apply_symm_apply _ _
  refine ⟨col, ?_, h.unmasked _ (congrArg Fin.val eq)⟩
  have width := spanLayoutC_width_pos (c := col)
    (by rw [Ne, ← binEquiv_eq_zero_iff, eq]; exact pos) (by decide)
    (by rw [eq]; exact inBlock) fit.2.2.2
  change spanWidth (C.cols c) (2 ^ 19) 64 41 Circuit.CompactLane.firstColumn (C.run c).spans col = 1
  rw [spanWidth_eq width, eq, spanPlace, ite_eq_right pos,
    ite_eq_right (show ¬ i.val < Circuit.CompactLane.firstColumn from
      Nat.not_lt.mpr (Nat.le_add_right _ _))]
  rw [show i.val - Circuit.CompactLane.firstColumn = x.memoryColumns from
    Nat.add_sub_cancel_left _ _, h.firstLane]
  rfl

def wasm : Entry := ⟨1, 1723175, 1751730, 1693953, 2210876⟩
def interleaving : Entry := ⟨8, 1084866, 1116376, 67491, 81824⟩
def entry : Fin 3 → Entry := ![wasm, wasm, interleaving]

/-- The equality checks below bind a registered circuit to the observed dimensions
and the first surviving lane. They do not authenticate its entire matrix. -/
def RegisteredShape (claims : WholeRunClaims) := ∀ j, Matches claims j (entry j)

theorem dimensions (j : Fin 3) :
    (entry j).direct = ![3508900, 3508900, 1716566] j ∧
    (entry j).used = ![4050733, 4050733, 1859095] j ∧
    (entry j).firstBit = ![1814947, 1814947, 1176638] j := by
  fin_cases j <;> decide +kernel

theorem size (h : RegisteredShape C) : Size C := by
  refine ⟨fun j => uncovered (h j), ?_, ?_⟩
  · intro j
    rw [matching_columns (h j)]
    fin_cases j <;> decide +kernel
  · intro j
    rw [matching_rows (h j)]
    fin_cases j <;> decide +kernel

theorem direct_columns (h : RegisteredShape C) :
    (Profile.direct C).directCols = ![3508900, 3508900, 1716566] := by
  funext j
  exact (matching_columns (h j)).trans (dimensions j).1

theorem full_columns (h : RegisteredShape C) (j : Fin 3) :
    Circuit.v1LaneFirstColumn + (C.run j).block.k = ![3514763, 3514763, 1722429] j := by
  rw [(package_delta C j).1, matching_columns (h j)]
  fin_cases j <;> decide +kernel

theorem rejects_previous_layout (h : RegisteredShape C) :
    ¬ Small512Layout (rows C) (Profile.direct C) := by
  intro layout
  have eq := (direct_columns h).symm.trans layout.2.2.2
  exact absurd (congrFun eq 0) (by decide)

private def compare (row memoryJson : Lean.Json) (name : String) (obs : Entry) : Except String Unit := do
  let field (obj : Lean.Json) (key : String) := obj.getObjVal? key >>= Lean.Json.getNat?
  let block ← memoryJson.getObjVal? "block"
  unless (← row.getObjVal? "name" >>= Lean.Json.getStr?) == name &&
      (← row.getObjVal? "protocol" >>= Lean.Json.getStr?) == "CompactV2" &&
      (← field block "own_columns") == obs.memoryColumns &&
      (← field block "used_rows") == obs.memoryRows &&
      (← field row "steps") == obs.steps &&
      (← field row "application_lanes") + (← field row "application_fields") == obs.appColumns &&
      (← field row "application_rows") == obs.appRows &&
      (← field row "direct_cols") == obs.direct &&
      (← field row "used_rows") == obs.used &&
      (← field row "first_uncovered") == obs.firstBit do
    throw s!"W24 {name} profile disagrees with the setup observation"

#eval show IO Unit from do
  let json ← IO.ofExcept (Lean.Json.parse (include_str "fixtures/w24_registration.json"))
  let small ← IO.ofExcept (Lean.Json.parse (include_str "fixtures/memory_small.json"))
  let il ← IO.ofExcept (Lean.Json.parse (include_str "fixtures/memory_interleaving.json"))
  let #[a, _, b, _] ← IO.ofExcept json.getArr? | throw (IO.userError "unexpected W24 registrations")
  IO.ofExcept <| compare a small "small" wasm
  IO.ofExcept <| compare b il "interleaving" interleaving

#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.Fixture.matching_columns
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.Fixture.matching_rows
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.Fixture.uncovered
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.Fixture.dimensions
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.Fixture.size
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.Fixture.direct_columns
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.Fixture.full_columns
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.Fixture.rejects_previous_layout
end ProtogaLattice.Akita.Fresh24.Profile.Fixture
