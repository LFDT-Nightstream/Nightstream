import TerminalPrefix
import TerminalLaneModel

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.TerminalKey

open Finset

private abbrev Native := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize
private abbrev W := akita.requests.Word
private abbrev Coeffs := Aeneas.Std.Array W 64#usize
private abbrev Out := Aeneas.Std.Array Native 64#usize

private noncomputable def atIndex {α : Type} (f : α → K) (arr : Aeneas.Std.Array α 64#usize)
    (j : ℕ) : K := ((arr.val[j]?).map f).getD 0

private theorem updatePrefix {α : Type} (f : α → K) (arr next : Aeneas.Std.Array α 64#usize)
    (target : ℕ → K) (i : Usize) (v : α) (h : arr.update i v = .ok next) (small : i.val < 64)
    (atValue : f v = target i.val) (prior : ∀ j < i.val, atIndex f arr j = target j) :
    ∀ j < i.val + 1, atIndex f next j = target j := by
  have room : i.val < arr.val.length := by simpa using small
  have upd := Array.update_spec arr i v room
  rw [h, WP.spec_ok] at upd
  subst next
  intro j hj
  by_cases same : i.val = j
  · subst j
    simpa only [atIndex, Array.set_val_eq, List.getElem?_set_self room, Option.map_some,
      Option.getD_some] using atValue
  · have := prior j (by omega)
    simpa only [atIndex, Array.set_val_eq, List.getElem?_set_ne same] using this

private theorem nextIndex (i : Usize) (hi : i.val < 64) :
    (i.wrapping_add 1#usize).val = i.val + 1 := by
  rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
  · rfl
  · change i.val + 1 < _
    have : 64 < UScalar.size .Usize := (64#usize).hSize
    omega

private noncomputable abbrev basis (p : Slice Native) := Lib.eqAt (p.val.map decodeNative)

private theorem prepare (p : Slice Native) (d : W) (a : Coeffs) (v t : W) (i : Usize)
    (a' : Coeffs) (v' t' : W) (lo : i.val ≤ 64)
    (ha : ∀ j < i.val, atIndex decode a j = basis p j)
    (hv : decode v = ∑ j ∈ range i.val, basis p j * decode d ^ j)
    (ht : decode t = decode d ^ i.val)
    (h : weights.prefix.lane_form_loop0 p d a v t i = .ok (a',v',t')) :
    (∀ j < 64, atIndex decode a' j = basis p j) ∧
    decode v' = Algebra.lanes 64 (decode d) (basis p) 0 ∧ decode t' = decode d ^ 64 := by
  unfold weights.prefix.lane_form_loop0 loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold weights.prefix.lane_form_loop0.body at body
  dsimp only at body
  split at body
  next lt =>
    have sm : i.val < 64 := by unfold neo_math.ring.D at lt; exact lt
    obtain ⟨x, eq, body⟩ := returned body
    obtain ⟨a1, upd, body⟩ := returned body
    obtain ⟨m, mul, body⟩ := returned body
    obtain ⟨v1, add, body⟩ := returned body
    obtain ⟨t1, dt, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    have next := nextIndex i sm
    have dec : 64 - (i.wrapping_add 1#usize).val < 64 - i.val := by omega
    have ex := TerminalPrefix.equalityAt p 0#usize i x eq
    change decode x = basis p i.val at ex
    apply prepare p d a1 v1 t1 _ a' v' t' (by omega) _ _ _ tail
    · rw [next]
      exact updatePrefix decode _ _ _ _ _ upd sm ex ha
    · rw [next, sum_range_succ, decode_word_add add, decode_word_mul mul, ex, ht, hv]
    · rw [next, pow_succ, decode_word_mul dt, ht]
  next large =>
    have hi : i.val = 64 := by unfold neo_math.ring.D at large; change ¬i.val < 64 at large; omega
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    rw [hi] at ha ht hv
    exact ⟨ha, hv.trans (firstLane _ _ _).symm, ht⟩
termination_by 64 - i.val
decreasing_by exact dec

private theorem reverseIndex (i : Usize) (sm : i.val < 64) :
    ((neo_math.ring.D.wrapping_sub 1#usize).wrapping_sub i).val = 63 - i.val := by
  have d : neo_math.ring.D.wrapping_sub 1#usize = 63#usize  := by
    unfold neo_math.ring.D
    rw [UScalar.eq_equiv, Usize.wrapping_sub_val_eq]
    have size : 64 < UScalar.size .Usize := (64#usize).hSize
    change (64 + (UScalar.size .Usize - 1)) % _ = 63
    rw [show 64 + (UScalar.size .Usize - 1) = 63 + UScalar.size .Usize by omega,
      Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  rw [d, Usize.wrapping_sub_val_eq]
  have size : 64 < UScalar.size .Usize := (64#usize).hSize
  change (63 + (UScalar.size .Usize - i.val)) % _ = _
  rw [show 63 + (UScalar.size .Usize - i.val) = (63 - i.val) + UScalar.size .Usize by omega,
    Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]

set_option maxHeartbeats 1000000 in
private theorem assemble (P : ℕ → K) (d : W) (a : Coeffs) (v w : W) (b : Out) (i : Usize)
    (out : Out) (lo : i.val ≤ 64) (ha : ∀ j < 64, atIndex decode a j = P j)
    (hv : decode v = Algebra.lanes 64 (decode d) P i.val) (hw : decode w = 1 + decode d ^ 64)
    (prior : ∀ j < i.val, atIndex decodeNative b j = Algebra.lanes 64 (decode d) P j)
    (h : weights.prefix.lane_form_loop1 d a v w b i = .ok out) :
    ∀ j < 64, atIndex decodeNative out j = Algebra.lanes 64 (decode d) P j := by
  unfold weights.prefix.lane_form_loop1 loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold weights.prefix.lane_form_loop1.body at body
  dsimp only at body
  split at body
  next room =>
    have sm : i.val < 64 := by unfold neo_math.ring.D at room; exact room
    obtain ⟨x, cv, body⟩ := returned body
    obtain ⟨b1, upd, body⟩ := returned body
    obtain ⟨m, mul, body⟩ := returned body
    simp only [lift, bind_ok] at body
    obtain ⟨last, read, body⟩ := returned body
    obtain ⟨neg, wrap, body⟩ := returned body
    obtain ⟨v1, sub, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have next := nextIndex i sm
    have dec : 64 - (i.wrapping_add 1#usize).val < 64 - i.val := by omega
    let idx := (neo_math.ring.D.wrapping_sub 1#usize).wrapping_sub i
    have idxVal : idx.val = 63 - i.val := reverseIndex i sm
    have inside : idx.val < a.val.length := by rw [idxVal]; simp; omega
    have ix := Array.index_usize_spec a idx inside
    rw [read, WP.spec_ok] at ix
    have lh := ha idx.val (by omega)
    simp only [atIndex, getElem?_pos a.val idx.val inside, Option.map_some, Option.getD_some, ← ix] at lh
    apply assemble P d a v1 w b1 _ out (by omega) ha _ hw _ tail
    · rw [next, nextLane _ _ _ _ sm, decode_word_sub sub, decode_word_mul mul, decode_word_mul wrap,
        hw, lh, idxVal, hv]
    · rw [next]
      exact updatePrefix decodeNative _ _ _ _ _ upd sm ((decode_coordinate cv).trans hv) prior
  next large =>
    have hi : i.val = 64 := by unfold neo_math.ring.D at large; change ¬i.val < 64 at large; omega
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    rw [hi] at prior
    exact prior
termination_by 64 - i.val
decreasing_by exact dec

set_option maxHeartbeats 1000000 in
theorem laneForm {d : Native} {p : Slice Native} {out : Out}
    (h : weights.prefix.lane_form d p = .ok out) :
    ∀ j < 64, ((out.val[j]?).map decodeNative).getD 0 =
      Algebra.lanes 64 (decodeNative d) (Lib.eqAt (p.val.map decodeNative)) j := by
  unfold weights.prefix.lane_form at h
  simp only [coordinate_projection, bind_ok] at h
  obtain ⟨⟨cs, v, power⟩, run, h⟩ := returned h
  obtain ⟨w, add, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨init, _, h⟩ := returned h
  have zero : decode akita.requests.Word.ZERO = 0 := by unfold akita.requests.Word.ZERO; rfl
  have one : decode akita.requests.Word.ONE = 1 := by unfold akita.requests.Word.ONE; rfl
  let z := akita.requests.Word.ZERO
  let o := akita.requests.Word.ONE
  let dw := coordinateWord d
  have hv0 : decode z = ∑ j ∈ range (0#usize).val, basis p j * decode dw ^ j := by
    change decode akita.requests.Word.ZERO = ∑ j ∈ range 0, _
    rw [zero, sum_range_zero]
  have ht0 : decode o = decode dw ^ (0#usize).val := by change decode _ = _ ^ 0; rw [one, pow_zero]
  obtain ⟨ha,hv,ht⟩ := prepare p dw (Array.repeat 64#usize z) z o 0#usize cs v power
    (by decide) (by intro j hj; exact False.elim (Nat.not_lt_zero _ hj)) hv0 ht0 run
  have wrap := decode_word_add add
  rw [one,ht] at wrap
  let initial := Array.repeat 64#usize init
  have first : decode v = Algebra.lanes 64 (decode dw) (basis p) (0#usize).val := hv
  have all := assemble (basis p) dw cs v w initial 0#usize out (by decide) ha first wrap
    (by intro j hj; exact False.elim (Nat.not_lt_zero _ hj)) h
  exact all

end Nightstream.TerminalKey
