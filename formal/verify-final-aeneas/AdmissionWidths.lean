import AdmissionChecks
import MatrixPackageRows
import LayoutWidth
import FinalClaimDimensions
import TerminalStatements

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open nightstream_fprime.bounded_depth
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier

open scoped Production

noncomputable section
namespace Nightstream.Admission

private def blockRead (self : BoundedDepth) (j : Usize) : Result Usize := do
  let r ← self.relations.index_usize j
  relation.Relation.blocks r

private theorem selectedWidth {self : BoundedDepth} {j b : Usize} {s : Statement}
    (outside : Verifier.Factored F) (chosen : BoundedDepth.statement_rows self j = .ok s.rows)
    (blocks : blockRead self j = .ok b) (small : b.val ≤ 2^19)
    {dims} (shape : Statement.shape s = .ok dims) (capacity : 320 ≤ dims.columns.val) :
    (MatrixStorage.family self outside j.val).matrices.columns / 64 = b.val ∧ 5 ≤ b.val := by
  obtain ⟨r, step, fr, selected, opened, cache, fact, storage⟩ := MatrixStorage.selectedStorage chosen
  obtain ⟨fr', lookup, other, _⟩ := MatrixStorage.lookupSelected chosen
  rw [fact] at other
  cases core.result.Result.Ok.inj (Result.ok.injEq.mp other)
  unfold blockRead at blocks
  rw [selected, bind_ok, relation.Relation.blocks, opened, bind_ok] at blocks
  unfold relation.CompiledStep.blocks at blocks
  simp only [ExpandedPackage.impl.layout, layout.LogicalLayout.impl.width, bind_ok] at blocks
  have div := UScalar.div_ceil.spec step.expanded.layout.width neo_math.ring.D (by unfold neo_math.ring.D; decide)
  change UScalar.div_ceil step.expanded.layout.width neo_math.ring.D = .ok b at blocks
  rw [blocks, WP.spec_ok] at div
  simp [neo_math.ring.D] at div
  have columns := storage.2.2.2.2.2
  rw [← div, Nat.mod_eq_of_lt (show b.val * 64 < UScalar.size .Usize from by
    have room := (33554432#usize).hSize
    change 33554432 < UScalar.size .Usize at room
    omega)] at columns
  simp only [Statement.shape, cache, Result.ok.injEq] at shape
  subst dims
  simp only [MatrixStorage.family, lookup, Option.map_some, Option.getD_some]
  change fr.shape.columns.val / 64 = b.val ∧ 5 ≤ b.val
  omega

private theorem slotWidth {self : BoundedDepth} {iteration steps slots fresh st shape blocks}
    (outside : Verifier.Factored F) (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (rows : TerminalStatements.Rows self steps.pc slots.deref fresh st)
    (placed : ns_compress.layout st.deref blocks = .ok (.Ok shape))
    {j b : Usize} (active : j.val < (mode self.compression).slots)
    (read : blockRead self j = .ok b) (small : b.val ≤ 2^19) :
    (MatrixStorage.family self outside j.val).matrices.columns / 64 = b.val ∧ 5 ≤ b.val := by
  obtain ⟨running, last, order, pairs, _⟩ := rows
  obtain ⟨contents, details⟩ := FinalClaimDimensions.slots checked
  have within : j.val < slots.val.length := by rw [contents, (sourceChecks checked).2.2.1]; exact active
  have hi : j.val < slots.deref.val.zipIdx.length := by simpa only [List.length_zipIdx, alloc.vec.Vec.deref, Slice.from_val] using within
  have hr : j.val < running.length := pairs.length_eq ▸ hi
  have witness := pairs.get (i := j.val) hi hr
  obtain ⟨k, _, hk, chosen, _, claim, _⟩ := witness
  simp only [List.get_eq_getElem, List.getElem_zipIdx, Nat.zero_add] at hk claim
  have same : k = j := UScalar.eq_of_val_eq hk
  subst k
  have mem : running[j.val] ∈ st.deref.val := by
    simp only [alloc.vec.Vec.deref, Slice.from_val]
    rw [order]
    exact List.mem_append_left _ (List.getElem_mem _)
  obtain ⟨dims, shapeRead, fits⟩ := LayoutWidth.publicFits placed mem
  have size := (details slots.val[j.val] (List.getElem_mem _)).1.1
  rw [claim] at fits
  simp only [alloc.vec.Vec.deref, Slice.from_val] at fits
  exact selectedWidth outside chosen read small shapeRead (size ▸ fits)

private theorem maxVal (x y : Usize) : (core.cmp.impls.OrdUsize.max x y).val = max x.val y.val := by
  simp [core.cmp.impls.OrdUsize.max]
  split <;> simp_all
  omega

theorem nativeWidths {self : BoundedDepth} {iteration steps slots fresh st shape blocks n}
    (outside : Verifier.Factored F) (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (rows : TerminalStatements.Rows self steps.pc slots.deref fresh st)
    (placed : ns_compress.layout st.deref blocks = .ok (.Ok shape))
    (read : BoundedDepth.key_blocks self = .ok n) (small : n.val ≤ 2^19) :
    let w := fun j => (MatrixStorage.family self outside j).matrices.columns / 64
    n.val = (match mode self.compression with | .both => max (w 0) (w 1) | .light => w 0) ∧
      ∀ i : Fin (mode self.compression).slots, 5 ≤ w i.val ∧ w i.val ≤ n.val := by
  dsimp only
  unfold BoundedDepth.key_blocks at read
  cases shapeMode : self.compression with
  | Both =>
    rw [shapeMode] at read
    obtain ⟨r, h0, read⟩ := returned read
    obtain ⟨x, hx, read⟩ := returned read
    obtain ⟨r', h1, read⟩ := returned read
    obtain ⟨y, hy, read⟩ := returned read
    have total := (congrArg UScalar.val (Result.ok.injEq.mp read)).symm.trans (maxVal x y)
    have a := slotWidth outside checked rows placed (j := 0#usize) (b := x)
      (by rw [shapeMode]; decide) (by simp [blockRead, h0, hx]) (by omega)
    have b := slotWidth outside checked rows placed (j := 1#usize) (b := y)
      (by rw [shapeMode]; decide) (by simp [blockRead, h1, hy]) (by omega)
    simp at a b
    refine ⟨by simpa only [mode, ← a.1, ← b.1] using total, ?_⟩
    intro i
    have cases' : i.val = 0 ∨ i.val = 1 := by have := i.isLt; change i.val < 2 at this; omega
    rcases cases' with h | h
    · rw [h, a.1]; exact ⟨a.2, by omega⟩
    · rw [h, b.1]; exact ⟨b.2, by omega⟩
  | Light =>
    rw [shapeMode] at read
    have a := slotWidth outside checked rows placed (j := 0#usize)
      (by rw [shapeMode]; decide) (show blockRead self 0#usize = .ok n from read) small
    simp at a
    refine ⟨a.1.symm, ?_⟩
    intro i
    have h : i.val = 0 := by have := i.isLt; change i.val < 1 at this; omega
    rw [h, a.1]
    exact ⟨a.2, Nat.le_refl _⟩

end Nightstream.Admission
