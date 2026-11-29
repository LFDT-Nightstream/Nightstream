import TerminalPrefix
import TerminalUseClaims
import NightstreamFPrime.Spec.Compression.Algebra.Key

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.TerminalKey

open CompressionTrace Finset

abbrev Coord := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize
abbrev Form := Aeneas.Std.Array Coord 64#usize
private abbrev W := akita.requests.Word

noncomputable def formAt (f : Form) (i : ℕ) : K := ((f.val[i]?).map decodeNative).getD 0

private theorem lanes (form : Form) (p : Slice Coord) (w : W) (i : Usize) (out : W)
    (h : key.lane_weight_loop form p w i = .ok out) :
    decode out = decode w + ∑ j ∈ Ico i.val 64, Lib.eqAt (p.val.map decodeNative) j * formAt form j := by
  unfold key.lane_weight_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold key.lane_weight_loop.body at body
  dsimp only at body
  split at body
  next hi =>
    have small : i.val < 64 := by unfold neo_math.ring.D at hi; exact hi
    have room : i.val < form.val.length := by simpa using small
    obtain ⟨e, evaluated, body⟩ := returned body
    obtain ⟨v, read, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨m, mul, body⟩ := returned body
    obtain ⟨a, add, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    have ix := Array.index_usize_spec form i room
    rw [read, WP.spec_ok] at ix
    have next := sliceNextIndex form.to_slice i (by simpa only [Array.to_slice, Slice.from_val] using room)
    have dec : 64 - (i.wrapping_add 1#usize).val < 64 - i.val := by omega
    have cv : decodeNative v = formAt form i.val := by simp [formAt, getElem?_pos form.val i.val room, ix]
    have eVal := TerminalPrefix.equalityAt p 0#usize i e evaluated
    change decode e = Lib.eqAt (p.val.map decodeNative) i.val at eVal
    rw [lanes _ _ _ _ _ tail, decode_word_add add, decode_word_mul mul, eVal, next,
      sum_eq_sum_Ico_succ_bot small]
    change _ + Lib.eqAt _ _ * decodeNative v + _ = _
    rw [cv]
    abel
  next hi =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    have large : 64 ≤ i.val := Nat.le_of_not_gt (by unfold neo_math.ring.D at hi; exact hi)
    simp [Finset.Ico_eq_empty_of_le large]
termination_by 64 - i.val
decreasing_by exact dec


private noncomputable def term (p : List K) (u : weights.Use) : K :=
  (useAt u).coefficient * Algebra.prefixEquality (useAt u).point (useAt u).blocks p

private theorem blocks (us : Slice weights.Use) (p : Slice Coord) (w : W) (i : Usize) (out : W)
    (h : key.block_weight_loop us p w i = .ok out) :
    decode out = decode w + ((us.val.drop i.val).map (term (p.val.map decodeNative))).sum := by
  unfold key.block_weight_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold key.block_weight_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change i.val < us.val.length at room
    obtain ⟨u, read, body⟩ := returned body
    obtain ⟨pref, computed, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨prod, mul, body⟩ := returned body
    obtain ⟨a, add, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    have used := Slice.index_usize_spec us i room
    rw [read, WP.spec_ok] at used
    have next := sliceNextIndex us i room
    have dec : us.val.length - (i.wrapping_add 1#usize).val < us.val.length - i.val := by omega
    have prefVal := TerminalPrefix.prefixEquality computed
    have coeff := decode_word_mul mul
    change decode prod = decodeNative u.coefficient * decodeNative pref at coeff
    rw [prefVal] at coeff
    have value : decode prod = term (p.val.map decodeNative) u := by
      simpa only [term, useAt, alloc.vec.Vec.deref, Slice.from_val, alloc.vec.Vec.val] using coeff
    rw [blocks _ _ _ _ _ tail, decode_word_add add, value, next, List.drop_eq_getElem_cons room,
      ← used, List.map_cons, List.sum_cons, add_assoc]
  next room =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬i.val < us.val.length at room
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_lt room)]
termination_by us.val.length - i.val
decreasing_by exact dec

theorem laneCount {n : Usize} (h : layout.LANE_VARS = .ok n) : n = 6#usize := by
  unfold layout.LANE_VARS at h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  exact (Result.ok.injEq.mp h).symm

theorem takePoint {p s : Slice Coord} {n : Usize}
    (h : core.slice.index.SliceIndexRangeToUsizeSlice.index ⟨n⟩ p = .ok s) :
    s.val = p.val.take n.val := by
  unfold core.slice.index.SliceIndexRangeToUsizeSlice.index at h
  split at h
  · cases Result.ok.injEq.mp h
    simp [List.slice]
  · exact (fail_not_ok h).elim

private theorem dropPoint {p s : Slice Coord} {n : Usize}
    (h : core.slice.index.SliceIndexRangeFromUsizeSlice.index ⟨n⟩ p = .ok s) :
    s.val = p.val.drop n.val := by
  unfold core.slice.index.SliceIndexRangeFromUsizeSlice.index at h
  split at h
  · cases Result.ok.injEq.mp h
    simp only [Slice.getElem!_val_drop]
  · exact (fail_not_ok h).elim

set_option maxHeartbeats 1000000 in
theorem weightAt {u : weights.Uses} {p : Slice Coord} {v : Coord}
    (h : key.weight_at u p = .ok v) :
    decodeNative v = Algebra.weightAt 64 6 (formAt u.form)
      (fun i : Fin u.claims.val.length => useAt (u.claims.val.get i)) (p.val.map decodeNative) := by
  unfold key.weight_at at h
  obtain ⟨n, hn, h⟩ := returned h
  obtain rfl := laneCount hn
  obtain ⟨low, lo, h⟩ := returned h
  obtain ⟨high, hi, h⟩ := returned h
  obtain ⟨b, hb, h⟩ := returned h
  obtain ⟨l, hl, h⟩ := returned h
  obtain ⟨w, prod, cv⟩ := returned h
  have eqL := lanes u.form low akita.requests.Word.ZERO 0#usize l hl
  have eqB := blocks u.claims.deref high akita.requests.Word.ZERO 0#usize b hb
  have zero : decode akita.requests.Word.ZERO = 0 := by unfold akita.requests.Word.ZERO; rfl
  rw [zero, zero_add, takePoint lo] at eqL
  rw [zero, zero_add, dropPoint hi] at eqB
  simp only [show (0#usize).val = 0 by rfl, List.drop_zero, alloc.vec.Vec.deref, Slice.from_val] at eqB
  rw [decode_coordinate cv, decode_word_mul prod, eqL, eqB, Algebra.weightAt]
  simp only [List.map_take, List.map_drop, show (6#usize).val = 6 by decide]
  congr 1
  rw [← List.sum_ofFn]
  congr 1
  exact (List.ofFn_getElem_eq_map u.claims.val _).symm

end Nightstream.TerminalKey
