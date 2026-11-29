import AkitaOpeningRequests
import NightstreamFPrime.Spec.Compression.Lib.SumCheck

open Aeneas Aeneas.Std Result ControlFlow Error nightstream
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace CompressionTrace

open ns_compress

private abbrev Native := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize
private abbrev W := akita.requests.Word

def roundMessage {n : Usize} (r : Aeneas.Std.Array Native n) (i : Fin n.val) : K :=
  decodeNative (r.val[i.val]'(by simp))

private theorem messageList {n : Usize} (r : Aeneas.Std.Array Native n) :
    List.ofFn (roundMessage r) = r.val.map decodeNative := by
  apply List.ext_getElem <;> simp [roundMessage]

private def horner (cs : List K) (x z : K) : K :=
  cs.foldr (fun a b => b * x + a) z

private theorem message_eval {n : Nat} (m : Fin n → K) (x : K) :
    (Lib.coeffPoly m).eval x = horner (List.ofFn m) x 0 := by
  rw [Lib.coeffPoly_eval]
  induction n with
  | zero => simp [horner]
  | succ n ih =>
    rw [List.ofFn_succ, Fin.sum_univ_succ]
    change _ = horner (List.ofFn (fun i => m i.succ)) x 0 * x + m 0
    rw [← ih, Finset.sum_mul]
    simp [pow_succ, mul_assoc, add_comm]

private theorem horner_one (cs : List K) : horner cs 1 0 = cs.sum := by
  induction cs with
  | nil => rfl
  | cons a cs ih =>
    change horner cs 1 0 * 1 + a = a + cs.sum
    rw [ih, mul_one, add_comm]

private theorem agrees_sum {n : Usize} (r : Aeneas.Std.Array Native n) (w : W) (i : Usize)
    (out : W) (h : sumcheck.agrees_loop r w i = .ok out) :
    decode out = decode w + ((r.val.drop i.val).map decodeNative).sum := by
  unfold sumcheck.agrees_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold sumcheck.agrees_loop.body at body
  simp only [lift, bind_ok] at body
  split at body
  next guard =>
    simp only [UScalar.lt_equiv, Slice.len_val, Slice.length, Array.to_slice, Slice.from_val] at guard
    obtain ⟨v, hindex, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨w', added, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have ix := Array.index_usize_spec r i guard
    rw [hindex, WP.spec_ok] at ix
    have next := sliceNextIndex r.to_slice i (by simpa only [Array.to_slice, Slice.from_val] using guard)
    have decreasing : r.val.length - (i.wrapping_add 1#usize).val < r.val.length - i.val := by omega
    rw [agrees_sum r w' _ out tail, decode_word_add added, ix,
      next, List.drop_eq_getElem_cons guard]
    simp only [List.map_cons, List.sum_cons, add_assoc]
    rfl
  next guard =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    simp only [UScalar.lt_equiv, Slice.len_val, Slice.length, Array.to_slice, Slice.from_val] at guard
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_lt guard)]
termination_by r.val.length - i.val
decreasing_by exact decreasing

theorem agrees_check {n : Usize} (r : Aeneas.Std.Array Native n) (claim : Native)
    (h : sumcheck.agrees r claim = .ok true) :
    (Lib.coeffPoly (roundMessage r)).eval 0 + (Lib.coeffPoly (roundMessage r)).eval 1 =
      decodeNative claim := by
  unfold sumcheck.agrees at h
  obtain ⟨first, indexed, h⟩ := returned h
  simp only [coordinate_projection, bind_ok] at h
  obtain ⟨last, summed, h⟩ := returned h
  split at h
  next re =>
    have im : last.c1 = (coordinateWord claim).c1 := by simpa using h
    have same : last = coordinateWord claim := by cases last; simp_all [coordinateWord]
    have total := agrees_sum r (coordinateWord first) 0#usize last summed
    rw [same] at total
    change decodeNative claim = decodeNative first + (r.val.map decodeNative).sum at total
    rw [message_eval, message_eval, messageList, horner_one, total]
    cases l : r.val with
    | nil => simp [Array.index_usize, l] at indexed
    | cons a xs =>
      have eq : a = first := by simpa [Array.index_usize, l] using indexed
      simp [horner, eq]
  next re => simp at h

private theorem evaluate_prefix (cs : Slice Native) (x w : W) (i : Usize) (out : W)
    (bound : i.val ≤ cs.val.length) (h : sumcheck.evaluate_loop cs x w i = .ok out) :
    decode out = horner ((cs.val.take i.val).map decodeNative) (decode x) (decode w) := by
  unfold sumcheck.evaluate_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold sumcheck.evaluate_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change 0 < i.val at guard
    let j := i.wrapping_sub 1#usize
    have next : j.val + 1 = i.val := by
      change (i.wrapping_sub 1#usize).val + 1 = _
      rw [Usize.wrapping_sub_val_eq]
      have sz := i.hSize
      rw [show (1#usize).val = 1 by rfl,
        show i.val + (UScalar.size .Usize - 1) = (i.val - 1) + UScalar.size .Usize by omega,
        Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
      omega
    have room : j.val < cs.val.length := by omega
    have decreasing : j.val < i.val := by omega
    simp only [lift, bind_ok] at body
    obtain ⟨prod, multiplied, body⟩ := returned body
    obtain ⟨v, indexed, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨w', added, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have ix := Slice.index_usize_spec cs j room
    rw [indexed, WP.spec_ok] at ix
    rw [evaluate_prefix cs x w' j out (by omega) tail, decode_word_add added, decode_word_mul multiplied, ix,
      ← next, List.take_succ_eq_append_getElem room]
    simp only [horner, List.map_append, List.foldr_append, List.map_cons, List.map_nil, List.foldr_cons, List.foldr_nil]
    rfl
  next guard =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬ 0 < i.val at guard
    simp [show i.val = 0 by omega, horner]
termination_by i.val
decreasing_by exact decreasing

theorem evaluate_claim {n : Usize} (r : Aeneas.Std.Array Native n) (x v : Native)
    (h : sumcheck.evaluate r.to_slice x = .ok v) :
    (Lib.coeffPoly (roundMessage r)).eval (decodeNative x) = decodeNative v := by
  unfold sumcheck.evaluate at h
  simp only [coordinate_projection, bind_ok] at h
  obtain ⟨w, computed, converted⟩ := returned h
  have hor := evaluate_prefix r.to_slice (coordinateWord x) _ _ w (by rfl) computed
  rw [decode_coordinate converted, hor, message_eval, messageList]
  simp only [Slice.len_val, Slice.length, Array.to_slice, Slice.from_val, List.take_length]
  rfl

end CompressionTrace

open Lean Elab Command in
run_cmd do
  let proofs := [``CompressionTrace.agrees_check, ``CompressionTrace.evaluate_claim]
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for decl in proofs do
    let axioms ← liftCoreM <| collectAxioms decl
    let extra := axioms.toList.filter (fun decl => !allowed.contains decl)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {decl}: {extra}"
