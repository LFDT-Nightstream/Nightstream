import PackageChunks
import PackageRowWeights
import SlotDispatch

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression neo_reductions.superneo_eval.factored
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.MatrixStorage

def Worker (self : BoundedDepth) (st : Slice Statement) (u : weights.Uses) (ch : weights.Challenges)
    (g : MatrixDispatch.Batch) (v : K) : Prop :=
  ∃ (s : Statement) (c : weights.Use) (terms : Slice weights.matrix.Term) (out : ClaimRows.Coord)
    (w : MatrixKernel.Inputs s c ch u.form terms out),
    MatrixDispatch.pairAt st u g.1 = some (s,c) ∧ terms.val.map MatrixDispatch.readTerm = g.2 ∧
    decodeNative out = v ∧ lookup self s.rows.index.val = some w.rows ∧
    w.omega.val.length = 4 ∧ SlotEvaluation.Dispatch w ∧ Chunks w g ∧
    ∀ (row : Usize) (value : ClaimRows.Coord), row.val < w.rows.shape.rows.val →
      w.rows.weighted_row row w.omega w.slots.deref = .ok value →
      decodeNative value = Verifier.weightedRow (PhysicalRows.matrix w.rows) row.val 4
        (PerClaimTarget.extAt w.omega.val) (PerClaimTarget.extAt w.slots.val)

theorem portBound {step : relation.CompiledStep} {rows : FactoredRows} (storage : stored step rows)
    {row : Usize} (inside : row.val < rows.shape.rows.val) :
    rows.shape.matrices.val * row.val + 4 ≤ UScalar.size .Usize := by
  have geometry := storage.2.2.2
  have maxPort := portInRange geometry inside (p := 3) (by decide)
  rw [geometry.1]
  change 4 * row.val + 4 ≤ _
  omega

theorem packageWorker {self : BoundedDepth} {st : Slice Statement} {u ch} {g : MatrixDispatch.Batch} {v}
    (sources : PackageRows self st) (width : ∀ s ∈ st.val, s.claim.eval_a.val.length = 4)
    (weight : ∀ {terms : Slice weights.matrix.Term} {tables row x}, terms.val.map MatrixDispatch.readTerm = g.2 →
      weights.RowWeights.from_terms terms = .ok tables → weights.RowWeights.at tables row = .ok x →
      decodeNative x = Verifier.rowWeight g.2 row.val)
    (run : MatrixDispatch.computed st u ch g v) : Worker self st u ch g v := by
  obtain ⟨s,c,terms,out,atRow,item,⟨w⟩,rfl⟩ := run
  have member : s ∈ st.val := MatrixDispatch.pairMember atRow
  obtain ⟨fr, read, ok, step, storage⟩ := sources s member
  rw [w.readRows] at ok
  cases core.result.Result.Ok.inj (Result.ok.injEq.mp ok)
  have four := w.matrixPowers.2.trans (width s member)
  have matrix (row : Usize) (value : ClaimRows.Coord) (inside : row.val < w.rows.shape.rows.val)
      (hr : w.rows.weighted_row row w.omega w.slots.deref = .ok value) :
      decodeNative value = Verifier.weightedRow (PhysicalRows.matrix w.rows) row.val 4
        (PerClaimTarget.extAt w.omega.val) (PerClaimTarget.extAt w.slots.val) := by
    have fits := portBound storage inside
    rw [← four] at fits
    have val := PhysicalRows.weightedRow w.rows row w.omega w.slots.deref value (by omega) fits hr
    simpa only [four, alloc.vec.Vec.deref, Slice.from_val] using val
  exact ⟨s,c,terms,out,w,atRow,item,rfl,read,four,SlotEvaluation.dispatch w,
    chunks w g _ four (fun _ _ h => weight item w.termTable h) matrix, matrix⟩

theorem widthsOrdered {n : ℕ} {st : Slice Statement} (order : st.val.length = n+1)
    (rows : (i : Fin (n+1)) → ClaimedSumReplay.Row (st.val.get (i.cast order.symm))) :
    ∀ s ∈ st.val, s.claim.eval_a.val.length = 4 := by
  intro s hs
  obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hs
  have row := rows (i.cast order)
  have h := row.claim
  simp only [Fin.cast_cast, Fin.cast_refl] at h
  have eq : (st.val.get i).claim = row.ce := Result.ok.injEq.mp h
  rw [eq]
  exact row.matrices

def Workers (self : BoundedDepth) (st : Slice Statement) (u : weights.Uses) (ch : weights.Challenges)
    (out : ClaimRows.Coord) : Prop :=
  ∃ (gs : alloc.vec.Vec MatrixDispatch.Group) (values : List K), weights.matrix.groups st u = .ok gs ∧
    List.Forall₂ (Worker self st u ch) (gs.val.map MatrixDispatch.batch) values ∧ decodeNative out = values.sum

theorem workers {self : BoundedDepth} {iteration steps slots fresh st u ch out}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok st)
    {blocks shape} (layoutOk : ns_compress.layout st.deref blocks = .ok (.Ok shape))
    (sources : PackageRows self st.deref) (width : ∀ s ∈ st.deref.val, s.claim.eval_a.val.length = 4)
    (pass : MatrixDispatch.PhysicalPass st.deref u ch out) : Workers self st.deref u ch out := by
  obtain ⟨_,gs,vs,grouped,outputs,total,_⟩ := pass
  refine ⟨gs, vs, grouped, List.forall₂_of_length_eq_of_get outputs.length_eq ?_, total⟩
  intro i hi hv
  refine packageWorker sources width ?_ (outputs.get hi hv)
  intro terms tables row x items cache read
  exact MatrixDispatch.publicRowWeight checked built layoutOk grouped (List.get_mem _ ⟨i,hi⟩) items cache read

end Nightstream.MatrixStorage
