import CompilerRow

open compiler_delivery
open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open nightstream_fprime bounded_depth bounded_depth.expand

namespace Nightstream.CompilerOrdinaryRows

inductive RowPorts : Builder → List Row → Builder → Prop where
  | nil (b) : RowPorts b [] b
  | cons {b r rs out} (a second c last : Builder) :
      CompilerRow.LinearPort b r.a a → CompilerRow.LinearPort a r.b second →
      CompilerRow.LinearPort second r.c c → Builder.end_port c = .ok last →
      last.rows.columns = c.rows.columns → last.rows.coefficients = c.rows.coefficients →
      last.rows.offsets.val = b.rows.offsets.val ++
        [a.rows.columns.len, second.rows.columns.len, c.rows.columns.len, c.rows.columns.len] →
      RowPorts last rs out → RowPorts b (r :: rs) out

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

private theorem scan (it : core.slice.iter.Iter Row) {b out : Builder}
    (h : Builder.push_rows_loop it b = .ok (.Ok (), out)) :
    RowPorts b (it.slice.val.drop it.i) out := by
  unfold Builder.push_rows_loop loop at h
  obtain ⟨outcome, tick, tail⟩ := returned h
  change Builder.push_rows_loop.body it b = .ok outcome at tick
  unfold Builder.push_rows_loop.body core.slice.iter.IteratorSliceIter.next at tick
  by_cases room : it.i < it.slice.val.length
  · rw [dite_eq_left (show it.i < it.slice.len from room)] at tick
    simp only [bind_ok] at tick
    obtain ⟨⟨status, next⟩, push, tick⟩ := returned tick
    cases status with
    | Err e =>
      simp at tick
      subst outcome
      cases Result.ok.injEq.mp tail
    | Ok u =>
      cases u
      simp at tick
      subst outcome
      obtain ⟨a, second, c, ha, hb, hc, close, _, _, columns, values, offsets⟩ := CompilerRow.row push
      rw [List.drop_eq_getElem_cons room]
      exact .cons a second c next ha hb hc close columns values offsets (scan { it with i := it.i + 1 } tail)
  · rw [dite_eq_right (show ¬ it.i < it.slice.len from room)] at tick
    simp only [bind_ok] at tick
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    rw [List.drop_eq_nil_of_le (by omega : it.slice.val.length ≤ it.i)]
    exact .nil _
termination_by it.slice.val.length - it.i

theorem ordinary {p : bounded_depth.StepPackage} (reference : p.native = none) {b out : Builder}
    {i : Usize} {rows : alloc.vec.Vec Row} {edits}
    (action : expand.StepPackage.append_ordinary p b rows.deref i true edits = .ok (.Ok (), out)) :
    RowPorts b rows.val out := by
  unfold expand.StepPackage.append_ordinary at action
  have write : Builder.push_rows b rows.deref = .ok (.Ok (), out) := by
    split at action
    · exact action
    · simpa only [reference, core.option.Option.is_none, Option.isNone_none, ite_true] using action
  unfold Builder.push_rows at write
  simp only [core.slice.Slice.iter, bind_ok] at write
  simpa [alloc.vec.Vec.deref, Slice.from_val] using scan ⟨rows.deref, 0⟩ write

end Nightstream.CompilerOrdinaryRows
