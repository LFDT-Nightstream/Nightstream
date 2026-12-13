import W24PieceProfileFixture
import ProtogaLattice.Spec.Parameters.Memory
import ProtogaLattice.Implementation.Nebula.Circuit.FreeApp

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

open Exec Exec.Memory Exec.Circuit
open Exec.IVC.HeterogeneousCreate (Run)
open Protocols.Memory (Geometry Plan)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] CompactLane.rowsOf CompactLane.slotOn CompactLane.slotFC

inductive Template
  | smallWasm
  | mediumWasm
  | interleaving

namespace Template

def geometry : Template → Geometry
  | .smallWasm => Params.WasmSize.small.geometry
  | .mediumWasm => Params.WasmSize.medium.geometry
  | .interleaving => Params.interleaving

def entry : Template → Profile.Fixture.Entry
  | .smallWasm => Profile.Fixture.wasm
  | .mediumWasm => Pieces.V2.Medium.Fixture.wasm
  | .interleaving => Profile.Fixture.interleaving

def width : Template → ℕ
  | .interleaving => 32
  | _ => 47

def cols : Template → ℕ
  | .interleaving => 21
  | _ => 22

def lanes : Template → ℕ
  | .smallWasm => 1498496
  | .mediumWasm => 1943248
  | .interleaving => 46722

variable (t : Template)

theorem fieldValid : t.geometry.FieldValid := by
  cases t
  · exact Params.WasmSize.small.fieldValid
  · exact Params.WasmSize.medium.fieldValid
  · exact ⟨Params.interleaving_valid.1, ⟨by decide, by decide⟩⟩

def ports := freeApp t.geometry t.width (by cases t <;> decide)

def Sizing : Prop :=
  MemoryApp.blockColumns t.geometry t.ports t.entry.steps = t.entry.memoryColumns ∧
  MemoryApp.blockRows t.geometry t.ports t.entry.steps = t.entry.memoryRows

instance : Decidable t.Sizing := by
  unfold Sizing
  infer_instance

/-- The spans follow Block::new in crates/pgl-starstream/src/convert.rs. -/
def appSpans : List Span :=
  (List.replicate t.entry.steps
    (List.replicate t.lanes Span.lane ++ List.replicate (t.entry.appColumns - t.lanes) Span.field)).flatten

theorem span_counts :
    t.appSpans.length = t.entry.steps * t.entry.appColumns ∧
    t.appSpans.count .lane = t.entry.steps * t.lanes ∧
    t.appSpans.count .field = t.entry.steps * (t.entry.appColumns - t.lanes) := by
  simp only [appSpans, List.length_flatten, List.count_flatten, List.map_replicate,
    List.sum_replicate, smul_eq_mul, List.length_append, List.length_replicate,
    List.count_append, List.count_replicate]
  cases t <;> decide

theorem room :
    t.entry.memoryRows + t.entry.steps * t.entry.appRows ≤ 33460570 ∧
    97635 + t.entry.memoryColumns + t.entry.steps * t.entry.appColumns ≤ 2 ^ t.cols ∧
    t.entry.steps * MemoryApp.bitWords t.geometry + t.entry.steps * t.lanes +
      41 * (t.entry.memoryColumns - t.entry.steps * MemoryApp.bitWords t.geometry +
        t.entry.steps * (t.entry.appColumns - t.lanes)) ≤ 29551438 := by
  cases t <;> decide +kernel

def spans := MemoryApp.spans t.geometry t.ports t.entry.steps ++ t.appSpans

variable {t}

theorem dimensions (size : t.Sizing) :
    (MemoryApp.block t.geometry t.ports t.entry.steps).k = t.entry.memoryColumns ∧
    (MemoryApp.block t.geometry t.ports t.entry.steps).rows.length = t.entry.memoryRows :=
  let sz := MemoryApp.block_sized t.geometry t.ports t.entry.steps
  ⟨sz.1.trans size.1, sz.2.trans size.2⟩

theorem firstLane (size : t.Sizing) : t.spans[t.entry.memoryColumns]? = some .lane := by
  have len := (MemoryApp.spans_counts t.geometry t.ports t.entry.steps).1.trans (dimensions size).1
  rw [spans, List.getElem?_append_right len.le, len, Nat.sub_self]
  cases t <;> rfl

structure Package (t : Template) where
  rom : Fin t.geometry.romSize → UInt32
  ram : Fin t.geometry.ramSize → UInt32
  matrices : Fin 4 → List (ℕ × ℕ × F)

namespace Package

variable (p : Package t)

def plan : Plan :=
  { t.geometry with
    rom := fun i => if h : i < t.geometry.romSize then (p.rom ⟨i, h⟩).toNat else 0
    ram := fun i => if h : i < t.geometry.ramSize then (p.ram ⟨i, h⟩).toNat else 0 }

theorem valid : p.plan.Valid where
  toValid := t.fieldValid.toValid
  romWords i h := by
    simp only [plan] at h ⊢
    rw [dite_eq_left h]
    exact UInt32.toNat_lt _
  ramWords i h := by
    simp only [plan] at h ⊢
    rw [dite_eq_left h]
    exact UInt32.toNat_lt _

def cells : CellBlock fieldModulus :=
  ⟨t.entry.appColumns, t.entry.appRows, p.matrices⟩

def block : Block fieldModulus 4 :=
  Block.ofCells (MemoryApp.joinCells t.geometry t.ports t.entry.steps p.cells)

theorem fits (size : t.Sizing) (h : 4 + 4 < 2 ^ t.cols) : V1LaneFits h p.block t.spans := by
  have sz := MemoryApp.joinCells_joined t.geometry t.ports t.entry.steps p.cells
  have rows : p.block.rows.length = (MemoryApp.joined t.geometry t.ports t.entry.steps p.cells).rows.length := by
    rw [block, Block.ofCells, List.length_map, List.length_range]
    exact sz.2.1
  have columns : p.block.k = (MemoryApp.joined t.geometry t.ports t.entry.steps p.cells).k := sz.1
  rw [v1LaneFits_room, rows, columns, ← v1LaneFits_room h, spans,
    (MemoryApp.v1LaneFits_spans t.geometry t.ports t.entry.steps h p.cells t.appSpans).2,
    (dimensions size).1, (dimensions size).2, t.span_counts.1, t.span_counts.2.1, t.span_counts.2.2]
  exact ⟨t.room.1, t.room.2.1, rfl, t.room.2.2⟩

theorem colFits (t : Template) : 4 + 4 < 2 ^ t.cols := by cases t <;> decide

def run (size : t.Sizing) (reads : p.cells.ReadsView t.geometry t.ports) : Run t.cols where
  plan := p.plan
  app := t.ports
  cells := p.cells
  n := t.entry.steps
  spans := t.spans
  colFits := colFits t
  slot := by cases t <;> decide
  fieldValid := t.fieldValid
  planValid := p.valid
  reads := reads
  laneFits := p.fits size (colFits t)

noncomputable def circuit (seed : List UInt8) :=
  CompactLane.assembled (CompactLane.base (colFits t) seed p.block t.spans) (colFits t)

def Unmasked (seed : List UInt8) : Prop :=
  ∀ i : Fin (2 ^ t.cols), i.val = t.entry.firstBit →
    ¬ Profile.BooleanRowPattern (p.circuit seed).dk.cs i

theorem shape (seed : List UInt8) (size : t.Sizing) (reads : p.cells.ReadsView t.geometry t.ports)
    (unmasked : p.Unmasked seed) :
    Pieces.V2.Medium.Fixture.RunMatches (p.run size reads) seed t.entry :=
  ⟨rfl, (dimensions size).1, (dimensions size).2, rfl, rfl, firstLane size, unmasked⟩

end Package
end Template
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.fieldValid
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.span_counts
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.room
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.dimensions
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.firstLane
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.Package.valid
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.Package.fits
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.Package.colFits
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.Package.run
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.Package.shape
