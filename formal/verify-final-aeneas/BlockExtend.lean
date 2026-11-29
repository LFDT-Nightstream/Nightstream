import MatrixGroups
import BlockSplit
import BlockTableModel

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.BlockEquality
open SlotEvaluation (canonicalCoordinate)

abbrev Vec := alloc.vec.Vec ClaimRows.Coord

def Canon (t : Vec) : Prop := ∀ a ∈ t.val, canonicalCoordinate a

private theorem overwritten {a : Vec} {i : Usize} {v : ClaimRows.Coord} {back : ClaimRows.Coord → Vec}
    (inTable : i.val < a.val.length)
    (h : a.index_mut (core.slice.index.SliceIndexUsizeSlice ClaimRows.Coord) i = .ok (v, back))
    (z : ClaimRows.Coord) : (back z).val = a.val.set i.val z := by
  rw [alloc.vec.Vec.index_mut_slice_index] at h
  have spec := alloc.vec.Vec.index_mut_usize_spec a i inTable
  rw [h, WP.spec_ok] at spec
  rcases spec with ⟨rfl, rfl⟩
  rw [alloc.vec.Vec.set_val_eq]

private theorem walk (xs : List K) (a b : Vec) (x : ClaimRows.Coord) (n width i : Usize)
    (size : width.val = xs.length) (room : width.val ≤ n.val) (bound : i.val ≤ width.val)
    (cx : canonicalCoordinate x) (ca : Canon a)
    (state : a.val.map decodeNative = partialRows xs (decodeNative x) i.val (n.val - width.val))
    (run : weights.extend_table_loop a x n width i = .ok b) :
    Canon b ∧ b.val.map decodeNative = partialRows xs (decodeNative x) width.val (n.val - width.val) := by
  unfold weights.extend_table_loop loop at run
  obtain ⟨_, step, tail⟩ := returned run
  unfold weights.extend_table_loop.body at step
  dsimp only at step
  split at step
  next active =>
    change i.val < width.val at active
    have fit : i.val < xs.length := by omega
    have len := congrArg List.length state
    rw [List.length_map, partialLength _ _ _ _ fit.le] at len
    have has : i.val < a.val.length := by omega
    obtain ⟨v, iv, step⟩ := returned step
    have indexed := MatrixDispatch.readVec iv
    have vi : decodeNative v = xs[i.val] := by
      have h := congrArg (fun vs : List K => vs[i.val]?) state
      simpa only [List.getElem?_map, indexed, Option.map_some, partialRead _ _ _ _ fit, Option.some.injEq] using h
    obtain ⟨⟨z, o⟩, splitAt, step⟩ := returned step
    obtain ⟨cz, co, hz, ho⟩ := split (ca _ (List.mem_of_getElem? indexed)) cx splitAt
    obtain ⟨⟨_, back⟩, mutable, step⟩ := returned step
    obtain ⟨next, cond, step⟩ := returned step
    simp only [lift, bind_ok] at step
    cases Result.ok.injEq.mp step
    have cells := overwritten has mutable z
    have sizeAfter : (back z).val.length = a.val.length := by simp [cells]
    have cAfter : Canon (back z) := by
      intro d hd
      rw [cells] at hd
      rcases List.mem_or_eq_of_mem_set hd with original | rfl
      · exact ca d original
      · exact cz
    have grown : next.val = (back z).val ++ (if i.val < n.val - width.val then [o] else []) := by
      split at cond
      next add =>
        change (back z).val.length < n.val at add
        rw [ite_eq_left (by omega), pushValue cond]
      next skip =>
        change ¬(back z).val.length < n.val at skip
        cases Result.ok.injEq.mp cond
        rw [ite_eq_right (by omega), List.append_nil]
    have cn : Canon next := by
      intro d hd
      rw [grown, List.mem_append] at hd
      rcases hd with h | h
      · exact cAfter d h
      · split at h <;> simp_all
    have idx := sliceNextIndex a.deref i (by simpa only [alloc.vec.Vec.deref, Slice.from_val] using has)
    apply walk xs next b x n width _ size room (by rw [idx]; omega) cx cn _ tail
    rw [idx, grown, List.map_append, cells, List.map_set, state, hz, vi, ← advance xs (decodeNative x) i.val _ fit]
    split <;> simp [ho,vi]
  next done =>
    change ¬i.val < width.val at done
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    exact ⟨ca, (by simpa only [show i.val = width.val by omega] using state)⟩
termination_by width.val - i.val
decreasing_by rw [sliceNextIndex a.deref i (by simpa only [alloc.vec.Vec.deref, Slice.from_val] using has)]; omega

theorem extend {a b : Vec} {x : ClaimRows.Coord} {n : Usize} (xs : List K)
    (input : a.val.map decodeNative = xs.take n.val) (ca : Canon a) (cx : canonicalCoordinate x)
    (h : weights.extend_table a x n = .ok b) :
    Canon b ∧ b.val.map decodeNative =
      ((xs.map fun t => t-t*decodeNative x) ++ (xs.map fun t => t*decodeNative x)).take n.val := by
  have count := congrArg List.length input
  rw [List.length_map, List.length_take] at count
  have size : a.len.val = (xs.take n.val).length := by simpa using count
  have state : a.val.map decodeNative = partialRows (xs.take n.val) (decodeNative x) (0#usize).val (n.val - a.len.val) := by
    simpa [partialRows] using input
  obtain ⟨c, eq⟩ := walk (xs.take n.val) a b x n a.len 0#usize size (by change a.val.length ≤ n.val; omega)
    (Nat.zero_le _) cx ca state h
  rw [size, complete] at eq
  exact ⟨c,eq⟩

end Nightstream.BlockEquality
