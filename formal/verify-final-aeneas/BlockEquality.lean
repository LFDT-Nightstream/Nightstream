import BlockExtend
import TerminalPrefix
import PerClaimTarget
import EqualityBits

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.BlockEquality
open TerminalCounts (table expanded)

private theorem rows (p : Slice ClaimRows.Coord) (n i : Usize) (a b : Vec) (scale : K)
    (bound : i.val ≤ p.val.length) (canon : Canon a)
    (state : a.val.map decodeNative = (table ((p.val.take i.val).map decodeNative) scale).take n.val)
    (run : weights.equality_loop n a p i = .ok b) :
    b.val.map decodeNative = (table (p.val.map decodeNative) scale).take n.val := by
  unfold weights.equality_loop loop at run
  obtain ⟨_, body, tail⟩ := returned run
  unfold weights.equality_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change i.val < p.val.length at room
    obtain ⟨v, indexed, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨x, coordinate, body⟩ := returned body
    obtain ⟨next, step, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    have atI := Slice.index_usize_spec p i room
    rw [indexed, WP.spec_ok] at atI
    have val : decodeNative x = decodeNative v := decode_coordinate coordinate
    have vals := extend _ state canon (wordCanonical coordinate) step
    have inc := sliceNextIndex p i room
    apply rows p n _ next b scale (by rw [inc]; omega) vals.1 _ tail
    rw [inc, List.take_succ_eq_append_getElem room, List.map_append, List.map_singleton, expanded, ← atI, ← val]
    exact vals.2
  next done =>
    change ¬i.val < p.val.length at done
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    simpa only [List.take_of_length_le (by omega : p.val.length ≤ i.val)] using state
termination_by p.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ room]; omega

theorem values {p : Slice ClaimRows.Coord} {n : Usize} {out : Vec}
    (h : weights.equality p n = .ok out) :
    out.val.map decodeNative = (List.range n.val).map (Lib.eqAt (p.val.map decodeNative)) := by
  unfold weights.equality at h
  dsimp only at h
  split at h
  next zero =>
    subst n
    cases Result.ok.injEq.mp h
    rfl
  next nz =>
    have positive : 0 < n.val := by rw [UScalar.eq_equiv] at nz; change n.val ≠ 0 at nz; omega
    simp only [lift, bind_ok] at h
    obtain ⟨⟨lo,hi⟩, sp, h⟩ := returned h
    obtain ⟨root, high, h⟩ := returned h
    obtain ⟨native, hw, h⟩ := returned h
    obtain ⟨a, push, run⟩ := returned h
    let k := UScalar.cast .Usize (U32.wrapping_sub core.num.Usize.BITS (core.num.Usize.leading_zeros (core.num.Usize.saturating_sub n 1#usize)))
    change core.slice.Slice.split_at p k = .ok (lo,hi) at sp
    have fit : k.val ≤ p.val.length := by
      by_contra bad
      unfold core.slice.Slice.split_at at sp
      split at sp <;> simp_all
    have parts := core.slice.Slice.split_at.spec p k fit
    rw [sp, WP.spec_ok] at parts
    obtain ⟨width, _, lp, hp⟩ := parts
    change lo.val.length = k.val at width
    have room : n.val ≤ 2^lo.val.length := by rw [width]; exact cube n
    have entry := decode_coordinate hw
    have ca : a.val = [native] := by rw [pushValue push]; rfl
    have ok := rows lo n 0#usize a out (decode root) (Nat.zero_le _)
      (by intro t ht; rw [ca, List.mem_singleton] at ht; exact ht ▸ wordCanonical hw)
      (by simp [ca, table, entry, Lib.eqAt, List.take_of_length_le (by simp; omega : [decode root].length ≤ n.val)]) run
    rw [table, List.length_map, ← List.map_take, List.take_range, Nat.min_eq_left room] at ok
    apply ok.trans
    apply List.map_congr_left
    intro j member
    have small := (List.mem_range.mp member).trans_le (cube n)
    rw [TerminalPrefix.highZero high, lp, hp, List.map_take, List.map_drop,
      ← Verifier.eqAt_split k.val (p.val.map decodeNative) j, Nat.mod_eq_of_lt small, Nat.div_eq_of_lt small, mul_comm]

theorem atBlock {p : Slice ClaimRows.Coord} {n : Usize} {out : Vec}
    (h : weights.equality p n = .ok out) :
    out.val.length = n.val ∧ ∀ i < out.val.length, PerClaimTarget.extAt out.val i = Lib.eqAt (p.val.map decodeNative) i := by
  have eq := values h
  have count : out.val.length = n.val := by simpa using congrArg List.length eq
  refine ⟨count, fun j inside => ?_⟩
  have read := congrArg (fun xs : List K => xs[j]?) eq
  simp only [List.getElem?_map, List.getElem?_eq_getElem (by simpa [← count] using inside : j < (List.range n.val).length), List.getElem_range, Option.map_some] at read
  simp [PerClaimTarget.extAt, read]

end Nightstream.BlockEquality
