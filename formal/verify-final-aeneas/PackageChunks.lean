import MatrixChunks
import MatrixPowers
import MatrixPackageRows
import PhysicalWeightedRow

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open Finset
open scoped Production

noncomputable section
namespace Nightstream.MatrixStorage

abbrev Word := akita.requests.Word
abbrev visit := weights.matrix.sum_chunks.closure.Insts.CoreOpsFunctionFnTupleUsizeWord MatrixChunk.rowOp
abbrev initial := weights.matrix.sum_chunks.closure_1.Insts.CoreOpsFunctionFnTupleWord MatrixChunk.rowOp
abbrev merge := weights.matrix.sum_chunks.closure_2.Insts.CoreOpsFunctionFnPairWordWordWord MatrixChunk.rowOp

def sourceRow {s c ch form terms out} (w : MatrixKernel.Inputs s c ch form terms out)
    (g : MatrixDispatch.Batch) (slot : ℕ → K) (row : ℕ) : K :=
  Verifier.rowWeight g.2 row * Verifier.weightedRow (PhysicalRows.matrix w.rows) row 4
    (fun m => decodeNative ch.omega ^ (19 + m)) slot

def Chunks {s c ch form terms out} (w : MatrixKernel.Inputs s c ch form terms out)
    (g : MatrixDispatch.Batch) (slot : ℕ → K := PerClaimTarget.extAt w.slots.val) : Prop :=
  let count := w.rows.shape.rows
  let args := (count, (w.rowWeights, w.rows, w.omega, w.slots.deref))
  ∃ n result, core.num.Usize.div_ceil count 4096#usize = .ok n ∧
    weights.matrix.map_reduce visit initial merge n args () () = .ok result ∧ decodeNative out = decode result ∧
    (∀ (j : Usize) (value : Word), j.val < n.val → visit.call args j = .ok value →
      decode value = ∑ i ∈ Ico (j.val * 4096) (min count.val ((j.val + 1) * 4096)), sourceRow w g slot i) ∧
    (∑ j ∈ range n.val, ∑ i ∈ Ico (min count.val (j * 4096)) (min count.val ((j + 1) * 4096)),
      sourceRow w g slot i) = ∑ i ∈ range count.val, sourceRow w g slot i

theorem chunks {s c ch form terms out} (w : MatrixKernel.Inputs s c ch form terms out)
    (g : MatrixDispatch.Batch) (slot : ℕ → K) (width : w.omega.val.length = 4)
    (weight : ∀ j value, weights.RowWeights.at w.rowWeights j = .ok value →
      decodeNative value = Verifier.rowWeight g.2 j.val)
    (matrix : ∀ (j : Usize) value, j.val < w.rows.shape.rows.val →
      w.rows.weighted_row j w.omega w.slots.deref = .ok value →
      decodeNative value = Verifier.weightedRow (PhysicalRows.matrix w.rows) j.val 4
        (PerClaimTarget.extAt w.omega.val) slot) : Chunks w g slot := by
  obtain ⟨shape, result, read, summed, projected⟩ := MatrixChunk.weighted_call w.sum
  change (Result.ok w.rows.shape) = .ok shape at read
  cases Result.ok.injEq.mp read
  obtain ⟨n, number, reduced⟩ := MatrixChunk.dispatch _ summed
  refine ⟨n, result, number, reduced, projected, ?_, MatrixChunk.coverage _ number⟩
  intro j value inside run
  obtain ⟨trace, each⟩ := MatrixChunk.physical_factors number inside run
  have rowEq (item) (mem : item ∈ trace.values) : decode item.2 = sourceRow w g slot item.1.val := by
    obtain ⟨bound, a, b, ha, hb, mul⟩ := each item mem
    rw [mul, weight _ _ ha, matrix _ _ bound hb]
    apply congrArg (_ * ·)
    unfold Verifier.weightedRow
    apply sum_congr rfl
    intro m hm
    have room : m < w.omega.val.length := width ▸ mem_range.mp hm
    rw [PerClaimTarget.extAt, List.getElem?_eq_getElem room, Option.map_some, Option.getD_some,
      MatrixKernel.matrixPower w.readPowers w.matrixPowers.1 room]
  have same : trace.values.map (fun item => decode item.2) =
      (trace.values.map (·.1.val)).map (sourceRow w g slot) := by
    rw [List.map_map]
    exact List.map_congr_left rowEq
  have span (a len : ℕ) : ((List.range' a len).map (sourceRow w g slot)).sum =
      ∑ i ∈ Ico a (a + len), sourceRow w g slot i := by
    rw [← List.toFinset_range'_1, List.sum_toFinset _ List.nodup_range']
  have info := core.num.Usize.div_ceil.spec_bounds w.rows.shape.rows 4096#usize (by decide)
  rw [number, WP.spec_ok] at info
  change _ ≤ n.val * 4096 ∧ n.val * 4096 < w.rows.shape.rows.val + 4096 at info
  have endBound : j.val * 4096 ≤ min w.rows.shape.rows.val ((j.val + 1) * 4096) := by omega
  rw [trace.total, same, trace.indices, span, Nat.add_sub_of_le endBound]

end Nightstream.MatrixStorage
