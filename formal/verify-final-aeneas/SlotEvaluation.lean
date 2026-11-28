import PhysicalAccumulator
import PerClaimTarget

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.SlotEvaluation

open PhysicalRows (counted value)
open neo_math.field (ProductSum)
abbrev Row := Array ClaimRows.Coord 64#usize
abbrev Window := alloc.vec.Vec Row

def canonical (w : Window) : Prop :=
  ∀ r ∈ w.val, ∀ x ∈ r.val, x.value.val[1]!.val < fieldModulus

def cell (w : Window) (t l : ℕ) : K :=
  ((w.val[t]? >>= fun r => r.val[l]?).map decodeNative).getD 0

private def partialSum (w : Window) (blocks : Slice ClaimRows.Coord) (l n : ℕ) : K :=
  ∑ t ∈ Finset.range n, PerClaimTarget.extAt blocks.val t * cell w t l

private theorem looped (w : Window) (blocks : Slice ClaimRows.Coord) (l count i : Usize) (s t : ProductSum)
    (canon : canonical w) (small : count.val ≤ 5) (le : i.val ≤ count.val) (n : counted s (2*i.val))
    (ok : weights.slot_value_loop l w blocks count s i = .ok t) :
    value t + partialSum w blocks l.val i.val = value s + partialSum w blocks l.val count.val := by
  unfold weights.slot_value_loop loop at ok
  obtain ⟨_, step, tail⟩ := returned ok
  unfold weights.slot_value_loop.body at step
  dsimp only at step
  split at step
  next more =>
    obtain ⟨weight, wb, step⟩ := returned step
    obtain ⟨row, wr, step⟩ := returned step
    obtain ⟨val, rv, step⟩ := returned step
    obtain ⟨next, update, step⟩ := returned step
    simp only [lift, bind_ok] at step
    cases Result.ok.injEq.mp step
    have hb := MatrixDispatch.readSlice wb
    have hr := MatrixDispatch.readVec wr
    have hv : row.val[l.val]? = some val := by
      unfold Array.index_usize at rv
      cases eq : row.val[l.val]? <;> simp_all
    have inside := (List.getElem?_eq_some_iff.mp hb).1
    have hi := sliceNextIndex blocks i inside
    have hm : i.val < count.val := more
    have cr := canon row (List.mem_of_getElem? hr) val (List.mem_of_getElem? hv)
    obtain ⟨hn, hs⟩ := PhysicalRows.added n (by omega) cr update
    have rest := looped w blocks l count (i.wrapping_add 1#usize) next t canon small
      (by rw [hi]; omega) (by rw [hi]; simpa [Nat.mul_add] using hn) tail
    have stepTerm : PerClaimTarget.extAt blocks.val i.val * cell w i.val l.val = decodeNative weight * decodeNative val := by
      simp [PerClaimTarget.extAt, hb, cell, hr, hv]
    rw [hi, hs] at rest
    unfold partialSum at rest ⊢
    rw [Finset.sum_range_succ, stepTerm] at rest
    linear_combination rest
  next halt =>
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    have h : i.val = count.val := by have nh : ¬i.val < count.val := halt; omega
    rw [h]
termination_by count.val-i.val
decreasing_by rw [sliceNextIndex _ _ inside]; omega

def fromTables (start width : ℕ) (blocks : List ClaimRows.Coord) (w : Window) : K :=
  let lane := start % 64
  let block := start / 64
  ∑ t ∈ Finset.range (min (min ((lane + width + 63) / 64) w.val.length) (blocks.length - block)),
    PerClaimTarget.extAt blocks (block+t) * cell w t lane

private theorem minVal (x y : Usize) :
    (core.cmp.impls.OrdUsize.min x y).val = min x.val y.val := by
  simp [core.cmp.impls.OrdUsize.min]
  split <;> simp_all
  omega

theorem computed (start : U32) (width : U8) (blocks : Slice ClaimRows.Coord) (tables : Slice Window)
    (out : ClaimRows.Coord) (canon : ∀ w ∈ tables.val, canonical w)
    (ok : weights.slot_value start width blocks tables = .ok out) :
    ∃ w, tables.val[width.val]? = some w ∧ decodeNative out = fromTables start.val width.val blocks.val w := by
  unfold weights.slot_value at ok
  simp only [lift, bind_ok] at ok
  obtain ⟨block, div, ok⟩ := returned ok
  obtain ⟨lane, rem, ok⟩ := returned ok
  obtain ⟨w, selected, ok⟩ := returned ok
  obtain ⟨bs, suffix, ok⟩ := returned ok
  obtain ⟨hi, ceil, ok⟩ := returned ok
  obtain ⟨s, init, ok⟩ := returned ok
  obtain ⟨v, loop, finish⟩ := returned ok
  have d64 : neo_math.ring.D = 64#usize := by unfold neo_math.ring.D; rfl
  have d : neo_math.ring.D.val ≠ 0 := by rw [d64]; decide
  have b := Usize.div_spec (UScalar.cast .Usize start) (y := neo_math.ring.D) d
  have l := Usize.rem_spec (UScalar.cast .Usize start) (y := neo_math.ring.D) d
  rw [div, WP.spec_ok, U32.cast_Usize_val_eq, d64] at b
  rw [rem, WP.spec_ok, U32.cast_Usize_val_eq, d64] at l
  change block.val = start.val / 64 at b
  change lane.val = start.val % 64 at l
  have selectVal := MatrixDispatch.readSlice selected
  rw [core.convert.num.FromUsizeU8.from_val_eq] at selectVal
  change core.slice.index.SliceIndexRangeFromUsizeSlice.index ⟨block⟩ blocks = .ok bs at suffix
  unfold core.slice.index.SliceIndexRangeFromUsizeSlice.index at suffix
  split at suffix
  next room =>
    cases Result.ok.injEq.mp suffix
    let wide := Usize.wrapping_add lane (core.convert.num.FromUsizeU8.from width)
    have hb : wide.val = lane.val + width.val := by
      unfold wide
      rw [Usize.wrapping_add_val_eq, core.convert.num.FromUsizeU8.from_val_eq, Nat.mod_eq_of_lt]
      have limit := (319#usize).hSize
      have bw := U8.le_max width
      change width.val ≤ 255 at bw
      change 319 < _ at limit
      omega
    have hc := UScalar.div_ceil.spec wide neo_math.ring.D d
    change UScalar.div_ceil wide neo_math.ring.D = .ok hi at ceil
    rw [ceil, WP.spec_ok, hb, d64] at hc
    have hu : hi.val = (lane.val + width.val + 63) / 64 := by
      change hi.val = ((lane.val + width.val) ⌈/⌉ 64) at hc
      rw [hc]
      rw [Nat.ceilDiv_eq_add_pred_div]
      omega
    have hh : hi.val ≤ 5 := by
      have bw := U8.le_max width; change width.val ≤ 255 at bw
      omega
    let bound := core.cmp.impls.OrdUsize.min (core.cmp.impls.OrdUsize.min hi w.len) (blocks.drop block).len
    have hbnd : bound.val = min (min hi.val w.val.length) (blocks.val.length - block.val) := by
      rw [minVal, minVal]; simp
    have hsmall : bound.val ≤ 5 := by rw [hbnd]; omega
    obtain ⟨zero, hv⟩ := PhysicalRows.initial init
    have h := looped w _ lane bound 0#usize s v (canon w (List.mem_of_getElem? selectVal)) hsmall
      (Nat.zero_le _) zero loop
    obtain ⟨outV, _⟩ := PhysicalRows.finished finish
    refine ⟨w, selectVal, ?_⟩
    rw [outV]
    simp only [show (0#usize).val = 0 by decide, partialSum, Finset.range_zero, Finset.sum_empty, add_zero,
      hv, zero_add, hbnd, hu, b, l] at h
    rw [h]
    unfold fromTables
    apply Finset.sum_congr rfl
    intro t _
    congr 1
    simp [PerClaimTarget.extAt, List.getElem?_drop, b]
  next => simp at suffix

#print axioms computed
end Nightstream.SlotEvaluation
