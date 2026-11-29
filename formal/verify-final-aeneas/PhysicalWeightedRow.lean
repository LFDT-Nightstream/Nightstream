import PhysicalEntries
import PhysicalDotProduct

open Aeneas Aeneas.Std Result ControlFlow nightstream CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.PhysicalRows

open neo_math.field (ProductSum)
open neo_reductions.superneo_eval.factored (FactoredRows sum_matrices sum_matrices_loop)

private abbrev rowFn := FactoredRows.weighted_row.closure.Insts.CoreOpsFunctionFnPairUsizeProductSumProductSum

private def term (rows : FactoredRows) (row : Usize) (ws : Slice ClaimRows.Coord) (slot : ℕ → K) (m : ℕ) : K :=
  PerClaimTarget.extAt ws.val m *
    (((matrix rows).entries m row.val).map fun e =>
      algebraMap F K e.2 * slot e.1).sum

private theorem rowStep (rows : FactoredRows) (row m : Usize) (ws vals : Slice ClaimRows.Coord)
    (slot : ℕ → K) (read : ∀ i v, vals.val[i]? = some v → decodeNative v = slot i)
    {s t : ProductSum} (n : counted s (2*m.val)) (small : ws.val.length ≤ 4)
    (inside : m.val < ws.val.length)
    (fits : rows.shape.matrices.val * row.val + ws.val.length ≤ UScalar.size .Usize)
    (run : rowFn.call (rows,row,ws,vals) (m,s) = .ok t) :
    counted t (2*(m.val+1)) ∧ value t = value s + term rows row ws slot m.val := by
  change FactoredRows.weighted_row.closure.Insts.CoreOpsFunctionFnPairUsizeProductSumProductSum.call
    (rows,row,ws,vals) (m,s) = .ok t at run
  unfold FactoredRows.weighted_row.closure.Insts.CoreOpsFunctionFnPairUsizeProductSumProductSum.call at run
  obtain ⟨⟨slots,coeffs⟩, portOk, run⟩ := returned run
  obtain ⟨entriesOk, lens⟩ := rowPort _ _ _ (by omega) portOk
  change (do
    let b ← core.slice.Slice.is_empty slots
    if b then return s
    let w ← ws.index_usize m
    let v ← neo_reductions.superneo_eval.factored.port_sum slots coeffs vals
    s.add w v) = .ok t at run
  obtain ⟨b, empty, run⟩ := returned run
  unfold core.slice.Slice.is_empty at empty
  have eb := Result.ok.injEq.mp empty
  cases b with
  | true =>
    cases Result.ok.injEq.mp run
    have hs : slots.val.length = 0 := of_decide_eq_true eb
    have he : (matrix rows).entries m.val row.val = [] := by
      rw [← entriesOk, List.length_eq_zero_iff.mp hs]; rfl
    simp only [term, he, List.map_nil, List.sum_nil, mul_zero, add_zero, and_true]
    exact ⟨by have := n.1; omega, by have := n.2; omega⟩
  | false =>
    obtain ⟨weight, weightOk, run⟩ := returned run
    obtain ⟨x, dotOk, update⟩ := returned run
    obtain ⟨dotEq, canonical⟩ := portSum _ _ _ _ slot read lens dotOk
    obtain ⟨hc, hv⟩ := added n (by omega) canonical update
    refine ⟨by simpa [Nat.mul_add] using hc, ?_⟩
    rw [hv, dotEq, term, ← entriesOk, PerClaimTarget.extAt, MatrixDispatch.readSlice weightOk]
    simp only [List.map_map, dot, Option.map_some, Option.getD_some]
    rfl

private def prefixSum (rows : FactoredRows) (row : Usize) (ws : Slice ClaimRows.Coord) (slot : ℕ → K) (n : ℕ) :=
  ∑ m ∈ Finset.range n, term rows row ws slot m

private theorem rowsTail (rows : FactoredRows) (row : Usize) (ws vals : Slice ClaimRows.Coord)
    (slot : ℕ → K) (read : ∀ i v, vals.val[i]? = some v → decodeNative v = slot i)
    (m : Usize) (s t : ProductSum) (small : ws.val.length ≤ 4)
    (fits : rows.shape.matrices.val * row.val + ws.val.length ≤ UScalar.size .Usize)
    (le : m.val ≤ ws.val.length) (n : counted s (2*m.val))
    (run : sum_matrices_loop rowFn ws.len (rows,row,ws,vals) s m = .ok t) :
    value t + prefixSum rows row ws slot m.val = value s + prefixSum rows row ws slot ws.val.length := by
  unfold sum_matrices_loop loop at run
  obtain ⟨_, head, tail⟩ := returned run
  unfold sum_matrices_loop.body at head
  dsimp only at head
  split at head
  next room =>
    change m.val < ws.val.length at room
    obtain ⟨next, called, head⟩ := returned head
    simp only [lift, bind_ok] at head
    cases Result.ok.injEq.mp head
    obtain ⟨hc, hv⟩ := rowStep _ _ _ _ _ slot read n small room fits called
    have hi := sliceNextIndex ws m room
    have h := rowsTail rows row ws vals slot read (m.wrapping_add 1#usize) next t small fits
      (by rw [hi]; omega) (by rwa [hi]) tail
    rw [hi, hv] at h
    simp only [prefixSum, Finset.sum_range_succ] at h ⊢
    linear_combination h
  next stop =>
    change ¬m.val < ws.val.length at stop
    cases Result.ok.injEq.mp head
    cases Result.ok.injEq.mp tail
    rw [show m.val = ws.val.length by omega]
termination_by ws.val.length - m.val
decreasing_by rw [sliceNextIndex _ _ room]; omega

theorem weightedRowReads (rows : FactoredRows) (row : Usize) (ws vals : Slice ClaimRows.Coord) (out : ClaimRows.Coord)
    (slot : ℕ → K) (read : ∀ i v, vals.val[i]? = some v → decodeNative v = slot i)
    (small : ws.val.length ≤ 4) (fits : rows.shape.matrices.val * row.val + ws.val.length ≤ UScalar.size .Usize)
    (run : rows.weighted_row row ws vals = .ok out) :
    decodeNative out = Verifier.weightedRow (matrix rows) row.val ws.val.length
      (PerClaimTarget.extAt ws.val) slot := by
  unfold FactoredRows.weighted_row sum_matrices at run
  obtain ⟨s, start, run⟩ := returned run
  obtain ⟨t, looped, stop⟩ := returned run
  obtain ⟨hc, hv⟩ := initial start
  obtain ⟨done, _⟩ := finished stop
  have h := rowsTail _ _ _ _ slot read _ _ _ small fits (Nat.zero_le _) hc looped
  rw [done]
  unfold Verifier.weightedRow
  simpa only [show (0#usize).val = 0 by decide, prefixSum, Finset.range_zero, Finset.sum_empty,
    add_zero, hv, zero_add, term] using h

theorem weightedRow (rows : FactoredRows) (row : Usize) (ws vals : Slice ClaimRows.Coord) (out : ClaimRows.Coord)
    (small : ws.val.length ≤ 4) (fits : rows.shape.matrices.val * row.val + ws.val.length ≤ UScalar.size .Usize)
    (run : rows.weighted_row row ws vals = .ok out) :
    decodeNative out = Verifier.weightedRow (matrix rows) row.val ws.val.length
      (PerClaimTarget.extAt ws.val) (PerClaimTarget.extAt vals.val) :=
  weightedRowReads _ _ _ _ _ _ (fun _ _ h => by simp [PerClaimTarget.extAt, h]) small fits run

#print axioms weightedRow
end Nightstream.PhysicalRows
