import TerminalGuards
import ClaimRows

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalFactors

private abbrev Native := ClaimRows.Coord
private abbrev W := akita.requests.Word

private def bitsAt (skip bits : ℕ) (xs : List Native) : K :=
  Lib.eqAt ((xs.drop skip).map decodeNative) (bits / 2 ^ skip)

private theorem selectorLoop (skip : Usize) (point : Slice Native) (bits : Usize) (w : W) (i : Usize)
    (out : W) (h : layout.CellSlice.selector_loop skip point bits w i = .ok out) :
    decode out = decode w * bitsAt (skip.val - i.val) bits.val (point.val.drop i.val) := by
  unfold layout.CellSlice.selector_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold layout.CellSlice.selector_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change i.val < point.val.length at room
    obtain ⟨next, factor, body⟩ := returned body
    obtain ⟨half, divide, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    obtain ⟨half', divide', halfValue⟩ := UScalar.div_spec bits (y := 2#usize) (by decide)
    rw [divide, Result.ok.injEq] at divide'
    subst half'
    change half.val = bits.val / 2 at halfValue
    have nextIndex := sliceNextIndex point i room
    have decreasing : point.val.length - (i.wrapping_add 1#usize).val < point.val.length - i.val := by omega
    rw [selectorLoop skip point half next _ out tail, nextIndex, halfValue]
    split at factor
    next active =>
      change skip.val ≤ i.val at active
      obtain ⟨x, read, factor⟩ := returned factor
      simp only [coordinate_projection, bind_ok] at factor
      obtain ⟨bit, rem, factor⟩ := returned factor
      obtain ⟨f, choose, mult⟩ := returned factor
      have remValue := UScalar.rem_spec bits (y := 2#usize) (by decide)
      rw [rem, WP.spec_ok] at remValue
      change bit.val = bits.val % 2 at remValue
      have ix := Slice.index_usize_spec point i room
      rw [read, WP.spec_ok] at ix
      have chosen : decode f = if bits.val % 2 = 1 then decodeNative x else 1 - decodeNative x := by
        split at choose
        next yes =>
          subst bit
          change 1 = bits.val % 2 at remValue
          rw [ite_eq_left remValue.symm]
          cases Result.ok.injEq.mp choose
          rfl
        next no =>
          have no' : bits.val % 2 ≠ 1 := by
            intro bad
            apply no
            rw [UScalar.eq_equiv]
            exact remValue.trans bad
          rw [ite_eq_right no', decode_word_one_minus choose]
          rfl
      rw [decode_word_mul mult, chosen]
      simp only [bitsAt, Nat.sub_eq_zero_of_le active, Nat.sub_eq_zero_of_le (by omega : skip.val ≤ i.val + 1),
        List.drop_zero, pow_zero, Nat.div_one, List.drop_eq_getElem_cons room, List.map_cons, Lib.eqAt, mul_assoc]
      rw [ix]
    next inactive =>
      change ¬skip.val ≤ i.val at inactive
      cases Result.ok.injEq.mp factor
      have d : skip.val - i.val = (skip.val - (i.val + 1)) + 1 := by omega
      rw [bitsAt, bitsAt, d, List.drop_eq_getElem_cons room, List.drop_succ_cons, pow_succ',
        Nat.div_div_eq_div_mul]
  next done =>
    change ¬ i.val < point.val.length at done
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    simp [bitsAt, List.drop_eq_nil_of_le (Nat.le_of_not_lt done), Lib.eqAt]
termination_by point.val.length - i.val
decreasing_by exact decreasing

theorem selector {s : layout.CellSlice} {point : Slice Native} {out : Native}
    (h : s.selector point = .ok out) :
    decodeNative out = (⟨s.offset.val, s.vars.val⟩ : Verifier.Slice).selector (point.val.map decodeNative) := by
  unfold layout.CellSlice.selector at h
  obtain ⟨w, computed, converted⟩ := returned h
  rw [decode_coordinate converted, selectorLoop _ _ _ _ _ _ computed]
  simp only [bitsAt, Verifier.Slice.selector, show decode akita.requests.Word.ONE = 1 by unfold akita.requests.Word.ONE; rfl,
    show (0#usize).val = 0 by rfl, Nat.sub_zero, List.drop_zero, List.map_drop, one_mul]

private theorem equalityLoop (beta point : Slice Native) (w : W) (i : Usize) (out : W)
    (h : verifier.equality_at_loop beta point w i = .ok out) :
    decode out = decode w * Lib.eqEval ((beta.val.drop i.val).map decodeNative)
      ((point.val.drop i.val).map decodeNative) := by
  unfold verifier.equality_at_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold verifier.equality_at_loop.body at body
  dsimp only at body
  split at body
  next hb =>
    change i.val < beta.val.length at hb
    split at body
    next hp =>
      change i.val < point.val.length at hp
      obtain ⟨b, readB, body⟩ := returned body
      simp only [coordinate_projection, bind_ok] at body
      obtain ⟨x, readX, body⟩ := returned body
      obtain ⟨_, bx, body⟩ := returned body
      obtain ⟨_, nb, body⟩ := returned body
      obtain ⟨_, nx, body⟩ := returned body
      obtain ⟨_, nbnx, body⟩ := returned body
      obtain ⟨_, factor, body⟩ := returned body
      obtain ⟨next, multiplied, body⟩ := returned body
      simp only [lift, bind_ok] at body
      cases Result.ok.injEq.mp body
      have bi := Slice.index_usize_spec beta i hb
      have xi := Slice.index_usize_spec point i hp
      rw [readB, WP.spec_ok] at bi
      rw [readX, WP.spec_ok] at xi
      have step := sliceNextIndex beta i hb
      have dec : beta.val.length - (i.wrapping_add 1#usize).val < beta.val.length - i.val := by omega
      rw [equalityLoop beta point next _ out tail, step, decode_word_mul multiplied, decode_word_add factor,
        decode_word_mul bx, decode_word_mul nbnx, decode_word_one_minus nb, decode_word_one_minus nx,
        List.drop_eq_getElem_cons hb, List.drop_eq_getElem_cons hp, List.map_cons, List.map_cons,
        Lib.eqEval, ← bi, ← xi, mul_assoc]
      rfl
    next hp =>
      cases Result.ok.injEq.mp body
      cases Result.ok.injEq.mp tail
      change ¬ i.val < point.val.length at hp
      rw [List.drop_eq_nil_of_le (Nat.le_of_not_lt hp), List.map_nil]
      cases (beta.val.drop i.val).map decodeNative <;> simp [Lib.eqEval]
  next hb =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬ i.val < beta.val.length at hb
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_lt hb), Lib.eqEval]
termination_by beta.val.length - i.val
decreasing_by exact dec

theorem equality {beta point : Slice Native} {out : W}
    (h : verifier.equality_at beta point = .ok out) :
    decode out = Lib.eqEval (beta.val.map decodeNative) (point.val.map decodeNative) := by
  have eq := equalityLoop beta point _ _ out h
  simpa only [show decode akita.requests.Word.ONE = 1 by unfold akita.requests.Word.ONE; rfl,
    show (0#usize).val = 0 by rfl, List.drop_zero, one_mul] using eq

private theorem eqZero (xs : List K) : Lib.eqAt xs 0 = (xs.map (fun x => 1 - x)).prod := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [Lib.eqAt, ih]

theorem low {e st layout p} (o : TerminalGuards.Operands e layout st p) :
    decodeNative o.low = (((e.rho.val.map decodeNative).drop layout.table_witness_vars.val).map (fun x => 1 - x)).prod := by
  have cut := o.readSuffix
  change core.slice.index.SliceIndexRangeFromUsizeSlice.index _ _ = _ at cut
  unfold core.slice.index.SliceIndexRangeFromUsizeSlice.index at cut
  split at cut
  next =>
    have sx : o.suffix.val = e.rho.val.drop layout.table_witness_vars.val := by
      simpa only [Slice.getElem!_val_drop, alloc.vec.Vec.val] using
        congrArg (fun s : Slice Native => s.val) (Result.ok.injEq.mp cut).symm
    rw [selector o.lowAt]
    simp [Verifier.Slice.selector, sx, eqZero, List.map_drop]
  next => exact (fail_not_ok cut).elim

end Nightstream.TerminalFactors
