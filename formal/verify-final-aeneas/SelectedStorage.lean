import VerifyFinal
import SourceResult

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open nightstream_fprime.bounded_depth neo_reductions.superneo_eval

namespace Nightstream.MatrixStorage

def entries (plan : expand.PlanRows) : neo_ccs.sparse.FactoredEntries where
  ports := match plan.shared_ports with
    | none => .Offsets plan.offsets.deref
    | some (ports, n) => .Shared ports n
  slots := plan.columns.deref
  coefficients := plan.coefficients.deref

def slots (s : layout.SlotSpans) : factored.FactoredSlots where
  starts := s.starts.deref
  widths := s.widths.deref
  ratio := s.ratio

theorem planEntries (plan : expand.PlanRows) : expand.PlanRows.entries plan = .ok (entries plan) := by
  cases h : plan.shared_ports with
  | none => simp [expand.PlanRows.entries, h, entries]
  | some ps => rcases ps with ⟨p,n⟩; simp [expand.PlanRows.entries, h, entries, lift, alloc.boxed.Box.deref]

def portCount (plan : expand.PlanRows) : Usize :=
  match plan.shared_ports with
  | none => plan.offsets.len.wrapping_sub 1#usize
  | some (ports, _) => ports.len

theorem rowCount {plan : expand.PlanRows} {n : Usize} (read : plan.row_count = .ok n) :
    n.val = (portCount plan).val / 4 := by
  have eq : plan.row_count = portCount plan / 4#usize := by
    cases h : plan.shared_ports with
    | none => simp [expand.PlanRows.row_count, h, portCount, expand.PORTS]
    | some ps => rcases ps with ⟨p,k⟩; simp [expand.PlanRows.row_count, h, portCount,
        expand.PORTS, lift, alloc.boxed.Box.deref]
  rw [eq] at read
  have value := Usize.div_spec (portCount plan) (y := 4#usize) (by decide)
  rw [read, WP.spec_ok] at value
  exact value

def Geometry (step : relation.CompiledStep) (shape : matrix_rows.MatrixShape) : Prop :=
  shape.matrices = 4#usize ∧ shape.rows.val = (portCount step.expanded.rows).val / 4 ∧
    shape.columns.val = ((step.expanded.layout.width.val ⌈/⌉ 64) * 64) % UScalar.size .Usize

theorem decodedShape {step : relation.CompiledStep} {shape : matrix_rows.MatrixShape}
    (read : relation.CompiledStep.Insts.Neo_reductionsSuperneo_evalMatrix_rowsMatrixRows.shape step = .ok shape) :
    Geometry step shape := by
  unfold relation.CompiledStep.Insts.Neo_reductionsSuperneo_evalMatrix_rowsMatrixRows.shape at read
  simp only [ExpandedPackage.impl.rows, bind_ok] at read
  obtain ⟨n, hn, read⟩ := returned read
  obtain ⟨b, hb, read⟩ := returned read
  simp only [lift, bind_ok] at read
  cases Result.ok.injEq.mp read
  unfold relation.CompiledStep.blocks at hb
  simp only [ExpandedPackage.impl.layout, layout.LogicalLayout.impl.width, bind_ok] at hb
  have c := UScalar.div_ceil.spec step.expanded.layout.width neo_math.ring.D
    (by unfold neo_math.ring.D; decide)
  change UScalar.div_ceil step.expanded.layout.width neo_math.ring.D = .ok b at hb
  rw [hb, WP.spec_ok] at c
  refine ⟨by simp [relation.MATRICES], rowCount hn, ?_⟩
  rw [Usize.wrapping_mul_val_eq, c]
  simp [neo_math.ring.D]

theorem portInRange {step : relation.CompiledStep} {shape : matrix_rows.MatrixShape}
    (shapeOk : Geometry step shape) {i p : ℕ} (row : i < shape.rows.val) (port : p < 4) :
    4 * i + p < UScalar.size .Usize := by
  have count := shapeOk.2.1
  have bound := UScalar.hSize (portCount step.expanded.rows)
  omega

def stored (step : relation.CompiledStep) (rows : factored.FactoredRows) : Prop :=
  rows.entries = entries step.expanded.rows ∧ rows.slots = slots step.expanded.layout.spans ∧
    rows.prepared = some step.opening_columns ∧ Geometry step rows.shape

theorem compiledStorage {step : relation.CompiledStep} {rows : factored.FactoredRows}
    (read : relation.CompiledStep.factored_rows step = .ok rows) : stored step rows := by
  unfold relation.CompiledStep.factored_rows at read
  simp only [ExpandedPackage.impl.rows, ExpandedPackage.impl.layout,
    layout.LogicalLayout.impl.spans, bind_ok] at read
  obtain ⟨shape, hs, read⟩ := returned read
  simp only [planEntries, factored.FactoredRows.new_unchecked, factored.FactoredRows.with_opening_columns,
    bind_ok] at read
  cases Result.ok.injEq.mp read
  exact ⟨rfl, rfl, rfl, decodedShape hs⟩

theorem selectedStorage {self : BoundedDepth} {i : Usize} {s : StatementRows}
    (read : BoundedDepth.statement_rows self i = .ok s) :
    ∃ r step rows, self.relations.index_usize i = .ok r ∧
      alloc.rcs.arc.Arc.Insts.CoreOpsDerefDeref.deref alloc.alloc.Global r.step = .ok step ∧
      s.factored = some rows ∧ weights.matrix.factored s = .ok (.Ok rows) ∧ stored step rows := by
  unfold BoundedDepth.statement_rows at read
  obtain ⟨r, selected, read⟩ := returned read
  obtain ⟨p, _, read⟩ := returned read
  obtain ⟨rows, factored, read⟩ := returned read
  unfold relation.Relation.factored_rows at factored
  obtain ⟨step, stepRead, compiled⟩ := returned factored
  cases Result.ok.injEq.mp read
  exact ⟨r, step, rows, selected, stepRead, rfl, rfl, compiledStorage compiled⟩

end Nightstream.MatrixStorage
