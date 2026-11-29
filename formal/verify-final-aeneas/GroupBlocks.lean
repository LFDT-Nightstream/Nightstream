import MatrixRowIdentity
import SelectedStorage
import TerminalUseClaims
import TerminalLayout

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth
open NightstreamFPrime.Spec.Compression

namespace Nightstream.MatrixStorage

private theorem placement {st : Slice Statement} {shape key ch rho uses i s c}
    (layout : ns_compress.layout st key = .ok (.Ok shape))
    (made : weights.Uses.new shape ch rho = .ok uses)
    (pair : MatrixDispatch.pairAt st uses i = some (s,c)) :
    Statement.blocks s = .ok c.blocks := by
  unfold MatrixDispatch.pairAt at pair
  cases hs : st.val[i]? with
  | none => simp [hs] at pair
  | some stmt =>
    cases hc : uses.claims.val[i]? with
    | none => simp [hs, hc] at pair
    | some use =>
      simp [hs, hc] at pair
      obtain ⟨rfl, rfl⟩ := pair
      obtain ⟨room, rs⟩ := List.getElem?_eq_some_iff.mp hs
      have paired := TerminalLayout.ordered layout
      have fits : i < shape.cells.val.length := paired.length_eq ▸ room
      have blockRead := (paired.get room fits).1
      simp only [List.get_eq_getElem, rs] at blockRead
      have eq := congrArg (fun l => l[i]?) (TerminalKey.uses_claims made)
      simp only [List.getElem?_map, hc, Option.map_some, List.getElem?_ofFn, fits, ↓reduceDIte, Option.some.injEq] at eq
      have blocks := congrArg Algebra.Use.blocks eq
      change use.blocks.val = (shape.cells.val[i]).blocks.val at blocks
      rw [UScalar.eq_of_val_eq blocks]
      exact blockRead

theorem fromCompiledShape {step : relation.CompiledStep} {fr : neo_reductions.superneo_eval.factored.FactoredRows}
    (read : step.factored_rows = .ok fr) :
    relation.CompiledStep.Insts.Neo_reductionsSuperneo_evalMatrix_rowsMatrixRows.shape step = .ok fr.shape := by
  unfold relation.CompiledStep.factored_rows at read
  simp only [nightstream_fprime.bounded_depth.ExpandedPackage.impl.rows,
    nightstream_fprime.bounded_depth.ExpandedPackage.impl.layout,
    nightstream_fprime.bounded_depth.layout.LogicalLayout.impl.spans, bind_ok] at read
  obtain ⟨shape, original, read⟩ := returned read
  simp only [planEntries, neo_reductions.superneo_eval.factored.FactoredRows.new_unchecked,
    neo_reductions.superneo_eval.factored.FactoredRows.with_opening_columns, bind_ok] at read
  cases Result.ok.injEq.mp read
  exact original

theorem groupBlocks {self : BoundedDepth} {st : Slice Statement} {shape key ch rho uses i s c fr}
    (selected : MatrixDispatch.Selected self st)
    (layout : ns_compress.layout st key = .ok (.Ok shape))
    (made : weights.Uses.new shape ch rho = .ok uses)
    (atGroup : MatrixDispatch.pairAt st uses i = some (s,c))
    (physical : weights.matrix.factored s.rows = .ok (.Ok fr)) :
    c.blocks.val = fr.shape.columns.val / 64 := by
  have placed := placement layout made atGroup
  obtain ⟨_, _, rows, _, _, cached, same, _⟩ := selectedStorage (selected s (MatrixDispatch.pairMember atGroup))
  rw [physical] at same
  cases core.result.Result.Ok.inj (Result.ok.injEq.mp same)
  have seen : Statement.shape s = .ok fr.shape := by
    simp [Statement.shape, cached]
  unfold Statement.blocks at placed
  rw [seen, bind_ok] at placed
  have n := Usize.div_spec fr.shape.columns (y := neo_math.ring.D) (by unfold neo_math.ring.D; decide)
  rw [placed, WP.spec_ok] at n
  simpa only [neo_math.ring.D, show (64#usize).val = 64 by rfl] using n

#print axioms groupBlocks
end Nightstream.MatrixStorage
