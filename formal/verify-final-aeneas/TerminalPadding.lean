import TerminalPrefix

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalPadding

private abbrev Native := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize
private abbrev W := akita.requests.Word
private abbrev Form := Aeneas.Std.Array Native 64#usize

def formAt (form : Form) (i : ℕ) : K := ((form.val[i]?).map decodeNative).getD 0

def laneTerm (form : Form) (low : List K) (i : ℕ) : K :=
  formAt form i * Algebra.conjugate 64 (Lib.eqAt low) i

private theorem lane_read {form : Form} {i : Usize} {v : Native} (hi : i.val < 64)
    (ix : form.index_usize i = .ok v) : formAt form i.val = decodeNative v := by
  have room : i.val < form.val.length := by simpa using hi
  have val := Aeneas.Std.Array.index_usize_spec form i (by simpa using hi)
  rw [ix, WP.spec_ok] at val
  simp [formAt, getElem?_pos form.val i.val room, val]

private theorem difference (i : Usize) (hi : i.val ≤ 64) :
    (neo_math.ring.D.wrapping_sub i).val = 64 - i.val := by
  rw [Usize.wrapping_sub_val_eq, show neo_math.ring.D.val = 64 by simp [neo_math.ring.D]]
  have size := (64#usize).hSize
  change 64 < UScalar.size .Usize at size
  have small := i.hSize
  rw [show 64 + (UScalar.size .Usize - i.val) = (64 - i.val) + UScalar.size .Usize by omega,
    Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]

private theorem lanes_loop (form : Form) (low : Slice Native) (sum : W) (i : Usize) (out : W)
    (bound : i.val ≤ 64)
    (ok : weights.padding.lanes_loop form low sum i = .ok out) :
    decode out + ∑ h ∈ Finset.range i.val, laneTerm form (low.val.map decodeNative) h =
      decode sum + ∑ h ∈ Finset.range 64, laneTerm form (low.val.map decodeNative) h := by
  unfold weights.padding.lanes_loop loop at ok
  obtain ⟨_, body, tail⟩ := returned ok
  unfold weights.padding.lanes_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change i.val < neo_math.ring.D.val at room
    rw [show neo_math.ring.D.val = 64 by simp [neo_math.ring.D]] at room
    obtain ⟨x, ix, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    have lane := lane_read room ix
    have next := sliceNextIndex form.to_slice i (by simpa [Array.to_slice, Slice.from_val] using room)
    have dec : 64 - (i.wrapping_add 1#usize).val < 64 - i.val := by omega
    obtain ⟨w, step, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    split at step
    next even =>
      obtain ⟨e, he, step⟩ := returned step
      obtain ⟨p, hp, step⟩ := returned step
      have hw := step
      have tailEq := lanes_loop form low w _ out (by omega) tail
      have ew := TerminalPrefix.equalityAt low 0#usize 0#usize e he
      have zi : i.val = 0 := congrArg UScalar.val even
      rw [next, Finset.sum_range_succ, decode_word_add hw, decode_word_mul hp] at tailEq
      have term : laneTerm form (low.val.map decodeNative) i.val =
          decode (coordinateWord x) * decode e := by
        rw [laneTerm, lane, Algebra.conjugate, zi, ew]
        simp only [ite_true, show (0#usize).val = 0 by rfl, List.drop_zero]
        rfl
      rw [← term] at tailEq
      linear_combination tailEq
    next nonzero =>
      simp only [lift, bind_ok] at step
      obtain ⟨e, he, step⟩ := returned step
      obtain ⟨p, hp, step⟩ := returned step
      have hw := step
      have tailEq := lanes_loop form low w _ out (by omega) tail
      have ew := TerminalPrefix.equalityAt low 0#usize (neo_math.ring.D.wrapping_sub i) e he
      have nz : i.val ≠ 0 := fun h => nonzero ((UScalar.eq_equiv _ _).mpr h)
      rw [next, Finset.sum_range_succ, decode_word_sub hw, decode_word_mul hp] at tailEq
      have term : laneTerm form (low.val.map decodeNative) i.val =
          -(decode (coordinateWord x) * decode e) := by
        simp only [laneTerm, lane, Algebra.conjugate, nz, ite_false, ew, difference i bound, mul_neg]
        rfl
      rw [term] at tailEq
      linear_combination tailEq
  next stop =>
    change ¬i.val < neo_math.ring.D.val at stop
    rw [show neo_math.ring.D.val = 64 by simp [neo_math.ring.D]] at stop
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    simp [show i.val = 64 by omega]
termination_by 64 - i.val
decreasing_by all_goals assumption

private theorem lanes {form : Form} {low : Slice Native} {w : W}
    (ok : weights.padding.lanes form low = .ok w) :
    decode w = ∑ h ∈ Finset.range 64, laneTerm form (low.val.map decodeNative) h := by
  simpa only [show (0#usize).val = 0 by rfl, Finset.range_zero, Finset.sum_empty, add_zero,
    show decode akita.requests.Word.ZERO = 0 by unfold akita.requests.Word.ZERO; rfl, zero_add] using
    lanes_loop form low _ 0#usize w (by decide) ok

private theorem lane_count {n : Usize} (h : layout.LANE_VARS = .ok n) : n.val = 6 := by
  unfold layout.LANE_VARS at h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  cases Result.ok.injEq.mp h
  rfl

theorem kappa : weights.KAPPA = .ok 18#usize := by
  unfold weights.KAPPA neo_ajtai.nightstream_fprime_setup.PRODUCTION_VERIFIER_ROWS
    neo_params.nightstream_p64_k14.KAPPA
  simp only [bind_ok, Result.ok.injEq, UScalar.eq_equiv, UScalar.cast_val_eq]
  have sz := (18#usize).hSize
  rw [UScalar.size_def] at sz
  change 18 < 2 ^ UScalarTy.Usize.numBits at sz
  change (18 % 2^64) % 2^UScalarTy.Usize.numBits = 18
  exact Nat.mod_eq_of_lt sz

def padding (form : Form) (beta : List K) (blocks : ℕ) (point : List K) (ω : K) : K :=
  (∑ h ∈ Finset.range 64, formAt form h *
      (ω ^ 18 * Algebra.conjugate 64 (Lib.eqAt (point.take 6)) h)) *
    Algebra.prefixEquality beta blocks (point.drop 6)

theorem value {form : Form} {beta point : Slice Native} {blocks : Usize} {omega out : W}
    (h : weights.padding.value form beta blocks point omega = .ok out) :
    decode out = padding form (beta.val.map decodeNative) blocks.val (point.val.map decodeNative) (decode omega) := by
  unfold weights.padding.value at h
  obtain ⟨n, hn, h⟩ := returned h
  obtain ⟨⟨lo, hi⟩, splitPoint, h⟩ := returned h
  obtain ⟨b, hb, h⟩ := returned h
  simp only [coordinate_projection, bind_ok] at h
  obtain ⟨l, hl, h⟩ := returned h
  simp only [kappa, bind_ok, lift] at h
  obtain ⟨p, power, h⟩ := returned h
  obtain ⟨product, mul, h⟩ := returned h
  have nv := lane_count hn
  have halves : lo.val = point.val.take n.val ∧ hi.val = point.val.drop n.val := by
    unfold core.slice.Slice.split_at at splitPoint
    split at splitPoint
    · cases Result.ok.injEq.mp splitPoint
      simp [List.splitAt_eq]
    · exact (fail_not_ok splitPoint).elim
  rw [decode_word_mul h, decode_word_mul mul, decode_word_pow power, lanes hl]
  have bp := TerminalPrefix.prefixEquality hb
  change _ * decodeNative b = _
  rw [bp, halves.1, halves.2, nv, List.map_take, List.map_drop]
  unfold padding
  apply congrArg (· * _)
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro h _
  have cast18 : (UScalar.cast .U128 18#usize).val = 18 := by rw [UScalar.cast_val_eq]; decide
  rw [cast18]
  unfold laneTerm
  ring

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``value
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let extra := deps.toList.filter (!allowed.contains ·)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in padding: {extra}"

end Nightstream.TerminalPadding
