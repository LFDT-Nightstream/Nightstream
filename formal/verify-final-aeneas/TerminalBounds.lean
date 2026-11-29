import TerminalCountModel
import TerminalStatements

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression

namespace Nightstream.TerminalClosed

theorem boundRead {self : BoundedDepth} {pc slots fresh statements key shape}
    (rows : TerminalStatements.Rows self pc slots fresh statements)
    (hl : ns_compress.layout statements.deref key = .ok (.Ok shape))
    {i : Fin shape.cells.val.length} {b : U64} {s : layout.CellSlice}
    (cell : (shape.cells.val.get i).table = some (b,s)) :
    ∃ j : Fin slots.val.length, i.val = j.val ∧ BoundedDepth.accumulator_bound self (slots.val.get j).2 = .ok b := by
  obtain ⟨running, last, built, source, _, _, finalTag⟩ := rows
  have order := TerminalLayout.ordered hl
  simp only [alloc.vec.Vec.deref, Slice.from_val] at order
  have len : statements.val.length = shape.cells.val.length := order.length_eq
  have hi : i.val < statements.val.length := len.symm ▸ i.isLt
  have tag := (order.get (i := i.val) hi i.isLt).2
  change statements.val[i.val].norm = TerminalLayout.norm (shape.cells.val.get i) at tag
  rw [TerminalLayout.norm, cell] at tag
  have width : slots.val.length = running.length := by simpa using source.length_eq
  have data : statements.val[i.val] = (running ++ [last])[i.val]'(built ▸ hi) := by
    have h := congrArg (fun xs : List Statement => xs[i.val]?) built
    simpa only [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem (built ▸ hi), Option.some.injEq] using h
  by_cases room : i.val < running.length
  · let j : Fin slots.val.length := ⟨i.val, by omega⟩
    have belongs : i.val < slots.val.zipIdx.length := by simpa only [List.length_zipIdx] using j.isLt
    have observed := source.get (i := i.val) belongs room
    change TerminalStatements.Slot self _ running[i.val] at observed
    obtain ⟨_, value, _, _, read, _, expected⟩ := observed
    have eq : (running[i.val]).norm = Norm.Table b := by
      rw [data, List.getElem_append_left room] at tag
      exact tag
    cases Norm.Table.inj (expected.symm.trans eq)
    refine ⟨j, rfl, ?_⟩
    simpa only [List.get_eq_getElem, List.getElem_zipIdx] using read
  · have atLast : i.val = running.length := by
      have total := congrArg List.length built
      simp only [List.length_append, List.length_singleton] at total
      omega
    have freshEq : statements.val[i.val] = last := by
      rw [data, List.getElem_append_right (Nat.le_of_not_gt room)]
      simp [atLast]
    rw [freshEq, finalTag] at tag
    contradiction

theorem productionBounds {self : BoundedDepth} {pc slots fresh statements key shape}
    (rows : TerminalStatements.Rows self pc slots fresh statements)
    (hl : ns_compress.layout statements.deref key = .ok (.Ok shape)) (size : shape.cells.val.length = slots.val.length + 1)
    (numeric : ∀ (j : Fin slots.val.length) (b : U64), BoundedDepth.accumulator_bound self (slots.val.get j).2 = .ok b →
      b.val = productionGlobalParams.accumulatorBound (slots.val.get j).2.val) :
    ProductionBounds shape size (fun j => (slots.val.get j).2.val) := by
  intro i b s table
  obtain ⟨j, same, read⟩ := boundRead rows hl table
  have room : i.val < slots.val.length := by rw [same]; exact j.isLt
  simp only [Production.bound, Fin.val_cast, dite_eq_left room]
  have ij : (⟨i.val, room⟩ : Fin slots.val.length) = j := Fin.ext same
  rw [ij]
  exact numeric j b read

end Nightstream.TerminalClosed
