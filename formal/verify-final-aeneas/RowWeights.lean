import RowWeightTable
import RowWeightBits
import MatrixGroups
import PhysicalAccumulator

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.RowWeight

abbrev Term := weights.matrix.Term
abbrev Cached := weights.RowTable

def Prepared (t : Term) (c : Cached) : Prop :=
  let xs := t.point.val.map decodeNative
  c.bits.val = t.point.val.length / 2 ∧
  Table c.low (xs.take c.bits.val) 1 ∧ Table c.high (xs.drop c.bits.val) (decodeNative t.coefficient)

private theorem half {p : Slice ClaimRows.Coord} {w : akita.requests.Word} {b : Words}
    (h : weights.RowTable.half p w = .ok b) : Table b (p.val.map decodeNative) (decode w) := by
  unfold weights.RowTable.half at h
  simp only [lift, bind_ok] at h
  exact fill h rfl

private theorem prepare {t : Term} {c : Cached} (h : weights.RowTable.new t = .ok c) : Prepared t c := by
  unfold weights.RowTable.new at h
  obtain ⟨k, div, h⟩ := returned h
  have hk := Usize.div_spec t.point.len (y := 2#usize) (by decide)
  rw [div, WP.spec_ok] at hk
  change k.val = t.point.val.length / 2 at hk
  obtain ⟨⟨lo, hi⟩, sp, h⟩ := returned h
  have le : k.val ≤ t.point.deref.val.length := by simpa only [alloc.vec.Vec.deref, Slice.from_val] using (show k.val ≤ t.point.val.length by omega)
  have parts := core.slice.Slice.split_at.spec t.point.deref k le
  rw [sp, WP.spec_ok] at parts
  obtain ⟨_, _, low, high⟩ := parts
  obtain ⟨l, lh, h⟩ := returned h
  simp only [coordinate_projection, bind_ok] at h
  obtain ⟨r, rh, h⟩ := returned h
  cases Result.ok.injEq.mp h
  have ltab := half lh
  have rtab := half rh
  rw [low, List.map_take] at ltab
  rw [high, List.map_drop] at rtab
  have one : decode akita.requests.Word.ONE = 1 := by unfold akita.requests.Word.ONE; rfl
  exact ⟨hk, by simpa only [alloc.vec.Vec.deref, Slice.from_val, one] using ltab,
    by simpa only [alloc.vec.Vec.deref, Slice.from_val, show decode (coordinateWord t.coefficient) = decodeNative t.coefficient by rfl] using rtab⟩

private theorem prepareLoop (ts : Slice Term) (a b : weights.RowWeights)
    (len : a.val.length ≤ ts.val.length) (old : List.Forall₂ Prepared (ts.val.take a.val.length) a.val)
    (run : weights.RowWeights.from_terms_loop ts a = .ok b) : List.Forall₂ Prepared ts.val b.val := by
  unfold weights.RowWeights.from_terms_loop loop at run
  obtain ⟨_, step, tail⟩ := returned run
  unfold weights.RowWeights.from_terms_loop.body at step
  dsimp only at step
  split at step
  next inside =>
    change a.val.length < ts.val.length at inside
    obtain ⟨t, atT, step⟩ := returned step
    obtain ⟨c, built, step⟩ := returned step
    obtain ⟨a', push, step⟩ := returned step
    cases Result.ok.injEq.mp step
    have val := pushValue push
    have size : a'.val.length = a.val.length + 1 := by simp [val]
    have selected := MatrixDispatch.readSlice atT
    change ts.val[a.val.length]? = some t at selected
    rw [List.getElem?_eq_getElem inside, Option.some.injEq] at selected
    apply prepareLoop ts a' b (by omega) _ tail
    rw [size, List.take_succ_eq_append_getElem inside, val, selected]
    exact List.rel_append old (.cons (prepare built) .nil)
  next done =>
    change ¬a.val.length < ts.val.length at done
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    rwa [List.take_of_length_le (by omega)] at old
termination_by ts.val.length - a.val.length
decreasing_by omega

theorem fromTerms {ts : Slice Term} {b : weights.RowWeights}
    (h : weights.RowWeights.from_terms ts = .ok b) : List.Forall₂ Prepared ts.val b.val := by
  unfold weights.RowWeights.from_terms at h
  obtain ⟨c, built, h⟩ := returned h
  cases Result.ok.injEq.mp h
  exact prepareLoop ts _ _ (Nat.zero_le _) .nil built

def ideal (row : ℕ) (t : Term) : K :=
  decodeNative t.coefficient * Lib.eqAt (t.point.val.map decodeNative) row

private theorem atLoop (src : List Term) (a : weights.RowWeights) (row i : Usize)
    (s out : neo_math.field.ProductSum)
    (align : List.Forall₂ Prepared src a.val) (few : src.length ≤ 3)
    (short : ∀ t ∈ src, t.point.val.length < UScalarTy.Usize.numBits)
    (count : PhysicalRows.counted s (2*i.val))
    (run : weights.RowWeights.at_loop a row i s = .ok out) :
    PhysicalRows.value out = PhysicalRows.value s + ((src.drop i.val).map (ideal row.val)).sum := by
  unfold weights.RowWeights.at_loop loop at run
  obtain ⟨_, step, tail⟩ := returned run
  unfold weights.RowWeights.at_loop.body at step
  dsimp only at step
  have size := align.length_eq
  split at step
  next inside =>
    change i.val < a.val.length at inside
    have srcIn : i.val < src.length := by omega
    obtain ⟨c, sel, step⟩ := returned step
    have entry := MatrixDispatch.readVec sel
    rw [List.getElem?_eq_getElem inside, Option.some.injEq] at entry
    have prep : Prepared src[i.val] a.val[i.val] := align.get srcIn inside
    rw [entry] at prep
    obtain ⟨k, ltab, rtab⟩ := prep
    have width := short src[i.val] (List.getElem_mem srcIn)
    have small : c.bits.val < UScalarTy.Usize.numBits := by omega
    simp only [lift, bind_ok] at step
    obtain ⟨low, lread, step⟩ := returned step
    obtain ⟨high, hread, step⟩ := returned step
    obtain ⟨x, hx, step⟩ := returned step
    obtain ⟨y, hy, step⟩ := returned step
    obtain ⟨s', add, step⟩ := returned step
    cases Result.ok.injEq.mp step
    have l := ltab _ _ (MatrixDispatch.readVec lread)
    have r := rtab _ _ (MatrixDispatch.readVec hread)
    rw [lowIndex row c.bits small, one_mul] at l
    rw [highIndex row c.bits small] at r
    have val : decodeNative x * decodeNative y = ideal row.val src[i.val] := by
      rw [decode_coordinate hx, decode_coordinate hy, l, r, ideal, ← Verifier.eqAt_split c.bits.val _ row.val]
      ring
    have updated := PhysicalRows.added count (by omega) (coordinateCanonical hy) add
    have next := sliceNextIndex a.deref i (by simpa only [alloc.vec.Vec.deref, Slice.from_val] using inside)
    have rest := atLoop src a row _ s' out align few short (by rw [next]; simpa only [Nat.mul_add, Nat.mul_one] using updated.1) tail
    rw [next] at rest
    rw [rest, updated.2, val, List.drop_eq_getElem_cons srcIn, List.map_cons, List.sum_cons, add_assoc]
  next outside =>
    change ¬i.val < a.val.length at outside
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    simp [List.drop_eq_nil_of_le (by omega : src.length ≤ i.val)]
termination_by a.val.length - i.val
decreasing_by rw [sliceNextIndex a.deref i (by simpa only [alloc.vec.Vec.deref, Slice.from_val] using inside)]; omega

theorem atFromTerms {ts : Slice Term} {a : weights.RowWeights} {row : Usize} {x : ClaimRows.Coord}
    (built : weights.RowWeights.from_terms ts = .ok a) (read : weights.RowWeights.at a row = .ok x)
    (few : ts.val.length ≤ 3) (short : ∀ t ∈ ts.val, t.point.val.length < UScalarTy.Usize.numBits) :
    decodeNative x = (ts.val.map (ideal row.val)).sum := by
  unfold weights.RowWeights.at at read
  obtain ⟨s, init, read⟩ := returned read
  obtain ⟨out, loop, val⟩ := returned read
  have start := PhysicalRows.initial init
  have h := atLoop ts.val a row 0#usize s out (fromTerms built) few short start.1 loop
  rw [(PhysicalRows.finished val).1, h, start.2]
  simp

end Nightstream.RowWeight
