import TerminalPrefixModel
import AkitaOpeningRequests

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.TerminalPrefix

open CompressionTrace Lib Algebra

private abbrev Native := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize
private abbrev W := akita.requests.Word

private theorem highLoop (at' : Slice Native) (i : Usize) (w out : W)
    (h : weights.prefix.high_loop at' i w = .ok out) :
    decode out = decode w * eqAt ((at'.val.drop i.val).map decodeNative) 0 := by
  unfold weights.prefix.high_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold weights.prefix.high_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change i.val < at'.val.length at room
    obtain ⟨a, idx, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨z, minus, body⟩ := returned body
    obtain ⟨next, mul, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    have iv := Slice.index_usize_spec at' i room
    rw [idx, WP.spec_ok] at iv
    have succ := sliceNextIndex at' i room
    rw [highLoop at' _ next out tail, decode_word_mul mul, decode_word_one_minus minus,
      succ, List.drop_eq_getElem_cons room, ← iv]
    simp only [List.map_cons, eqAt, Nat.zero_mod, Nat.zero_div, mul_assoc]
    rfl
  next room =>
    change ¬i.val < at'.val.length at room
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_lt room), eqAt]
termination_by at'.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ room]; omega

theorem highZero {p : Slice Native} {out : W} (run : weights.prefix.high p 0#usize = .ok out) :
    decode out = eqAt (p.val.map decodeNative) 0 := by
  have ok := highLoop p 0#usize weights.prefix.ONE out run
  have one : decode weights.prefix.ONE = 1 := by unfold weights.prefix.ONE; rfl
  simpa only [show (0#usize).val = 0 by rfl, List.drop_zero, one, one_mul] using ok

private theorem indexed {α : Type} (s : Slice α) (i : Usize) (v : α)
    (h : Slice.index_usize s i = .ok v) :
    ∃ room : i.val < s.val.length, s.val[i.val] = v := by
  by_cases room : i.val < s.val.length
  · have ix := Slice.index_usize_spec s i room
    rw [h, WP.spec_ok] at ix
    exact ⟨room, ix.symm⟩
  · simp [Slice.index_usize, List.getElem?_eq_none (by omega : s.val.length ≤ i.val)] at h

set_option maxHeartbeats 1000000 in
private theorem pair (ps xs : Slice Native) (i n : Usize) (a b : W)
    (h : weights.prefix.weight ps xs i n = .ok (a, b)) :
    let p := (ps.val.drop i.val).map decodeNative
    let x := (xs.val.drop i.val).map decodeNative
    p.length ≤ x.length ∧ decode a = below p x n.val ∧ decode b = equal p x n.val := by
  dsimp only
  rw [weights.prefix.weight.eq_1] at h
  split at h
  next last =>
    have hi : i.val = ps.val.length := congrArg UScalar.val last
    obtain ⟨v, run, h⟩ := returned h
    have hv := highLoop xs i weights.prefix.ONE v run
    have one : decode weights.prefix.ONE = 1 := by unfold weights.prefix.ONE; rfl
    have zero : decode weights.prefix.ZERO = 0 := by unfold weights.prefix.ZERO; rfl
    rw [one, one_mul] at hv
    rw [List.drop_eq_nil_of_le hi.ge, List.map_nil]
    have baseEq := base ((xs.val.drop i.val).map decodeNative) n.val
    split at h
    next hn =>
      cases Result.ok.injEq.mp h
      have hn' : n.val = 0 := by rw [hn]; rfl
      simp [hn', zero, hv] at baseEq ⊢
      exact ⟨baseEq.1.symm, baseEq.2.symm⟩
    next hn =>
      cases Result.ok.injEq.mp h
      have hn' : n.val ≠ 0 := by rw [UScalar.eq_equiv] at hn; exact hn
      simp [hn', zero, hv] at baseEq ⊢
      exact ⟨baseEq.1.symm, baseEq.2.symm⟩
  next _ =>
    obtain ⟨p, readP, h⟩ := returned h
    simp only [coordinate_projection, bind_ok] at h
    obtain ⟨x, readX, h⟩ := returned h
    obtain ⟨pm, pmRun, h⟩ := returned h
    obtain ⟨xm, xmRun, h⟩ := returned h
    obtain ⟨z, zRun, h⟩ := returned h
    obtain ⟨o, oRun, h⟩ := returned h
    simp only [lift, bind_ok] at h
    obtain ⟨j, div, h⟩ := returned h
    obtain ⟨⟨u,v⟩, tail, h⟩ := returned h
    obtain ⟨zo, zoRun, h⟩ := returned h
    obtain ⟨s, sRun, h⟩ := returned h
    obtain ⟨r, rem, h⟩ := returned h
    obtain ⟨j', div', jVal⟩ := UScalar.div_spec n (y := 2#usize) (by decide)
    rw [div] at div'
    cases Result.ok.injEq.mp div'
    change j.val = n.val / 2 at jVal
    have rVal := UScalar.rem_spec n (y := 2#usize) (by decide)
    rw [rem, WP.spec_ok] at rVal
    change r.val = n.val % 2 at rVal
    obtain ⟨pRoom, pVal⟩ := indexed ps i p readP
    obtain ⟨xRoom, xVal⟩ := indexed xs i x readX
    have next := sliceNextIndex ps i pRoom
    have dec : ps.val.length - (i.wrapping_add 1#usize).val < ps.val.length - i.val := by omega
    obtain ⟨long, hu, hv⟩ := pair ps xs _ j u v tail
    rw [next, jVal] at hu hv
    rw [next] at long
    rw [List.drop_eq_getElem_cons pRoom, List.drop_eq_getElem_cons xRoom, pVal, xVal,
      List.map_cons, List.map_cons]
    refine ⟨by simpa using long, ?_⟩
    let p' := (ps.val.drop (i.val + 1)).map decodeNative
    let x' := (xs.val.drop (i.val + 1)).map decodeNative
    obtain ⟨ha, hb⟩ := step (decodeNative p) (decodeNative x) p' x' n.val
    rw [ha, hb]
    have dz : decode z = (1 - decodeNative p) * (1 - decodeNative x) := by
      rw [decode_word_mul zRun, decode_word_one_minus pmRun, decode_word_one_minus xmRun]; rfl
    have od := decode_word_mul oRun
    change decode o = decodeNative p * decodeNative x at od
    split at h
    next bit =>
      have odd : n.val % 2 = 1 := rVal.symm.trans (congrArg UScalar.val bit)
      obtain ⟨m, hm, h⟩ := returned h
      obtain ⟨_, leftRun, h⟩ := returned h
      obtain ⟨_, rightRun, h⟩ := returned h
      cases Result.ok.injEq.mp h
      simp only [odd, ite_true, decode_word_mul rightRun, decode_word_add leftRun,
        decode_word_mul hm, decode_word_mul sRun, decode_word_add zoRun, dz, od, hu, hv]
      exact ⟨rfl, rfl⟩
    next bit =>
      have even : n.val % 2 ≠ 1 := fun hy => bit (by rw [UScalar.eq_equiv]; exact rVal.trans hy)
      obtain ⟨_, rightRun, h⟩ := returned h
      cases Result.ok.injEq.mp h
      simp only [even, ite_false, add_zero, decode_word_mul rightRun, decode_word_mul sRun,
        decode_word_add zoRun, dz, od, hu, hv]
      exact ⟨rfl, rfl⟩
termination_by ps.val.length - i.val
decreasing_by exact dec

theorem prefixEquality {p x : Slice Native} {n : Usize} {v : Native}
    (h : weights.prefix_equality p n x = .ok v) :
    decodeNative v = Algebra.prefixEquality (p.val.map decodeNative) n.val (x.val.map decodeNative) := by
  unfold weights.prefix_equality at h
  obtain ⟨⟨a,b⟩, run, converted⟩ := returned h
  obtain ⟨long, eq, _⟩ := pair p x 0#usize n a b run
  rw [decode_coordinate converted]
  exact eq.trans (below_spec _ _ _ long)

set_option maxHeartbeats 1000000 in
theorem equalityAt (point : Slice Native) (i n : Usize) (v : W)
    (h : weights.prefix.equality_at point i n = .ok v) :
    decode v = eqAt ((point.val.drop i.val).map decodeNative) n.val := by
  rw [weights.prefix.equality_at.eq_1] at h
  split at h
  next last =>
    have hi : i.val = point.val.length := congrArg UScalar.val last
    cases Result.ok.injEq.mp h
    rw [List.drop_eq_nil_of_le hi.ge]
    unfold weights.prefix.ONE
    rfl
  next _ =>
    obtain ⟨x, indexedX, h⟩ := returned h
    simp only [coordinate_projection, bind_ok] at h
    obtain ⟨r, rem, h⟩ := returned h
    obtain ⟨f, factor, h⟩ := returned h
    simp only [lift, bind_ok] at h
    obtain ⟨j, div, h⟩ := returned h
    obtain ⟨w, tail, mul⟩ := returned h
    have rVal := UScalar.rem_spec n (y := 2#usize) (by decide)
    rw [rem, WP.spec_ok] at rVal
    change r.val = n.val % 2 at rVal
    obtain ⟨j', div', jVal⟩ := UScalar.div_spec n (y := 2#usize) (by decide)
    rw [div] at div'
    cases Result.ok.injEq.mp div'
    change j.val = n.val / 2 at jVal
    obtain ⟨room, indexEq⟩ := indexed point i x indexedX
    have next := sliceNextIndex point i room
    have dec : point.val.length - (i.wrapping_add 1#usize).val < point.val.length - i.val := by omega
    rw [decode_word_mul mul, equalityAt _ _ _ _ tail, next, jVal, List.drop_eq_getElem_cons room,
      indexEq, List.map_cons, eqAt]
    congr 1
    split at factor
    next bit =>
      cases Result.ok.injEq.mp factor
      have odd : n.val % 2 = 1 := rVal.symm.trans (congrArg UScalar.val bit)
      rw [ite_eq_left odd]
      rfl
    next bit =>
      have even : n.val % 2 ≠ 1 := fun hy => bit (by rw [UScalar.eq_equiv]; exact rVal.trans hy)
      rw [ite_eq_right even]
      exact decode_word_one_minus factor
termination_by point.val.length - i.val
decreasing_by exact dec

end Nightstream.TerminalPrefix
