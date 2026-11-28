import AkitaOpeningRequests
import Mathlib.Data.List.Forall2

open Aeneas Aeneas.Std Result ControlFlow Error nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.StartingClaim

open CompressionTrace

private abbrev Native := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize
private abbrev W := akita.requests.Word

private def horner (cs : List K) (mu z : K) : K := cs.foldr (fun a b => b * mu + a) z

private theorem horner_eq (cs : List K) (mu : K) :
    horner cs mu 0 = ∑ i : Fin cs.length, mu ^ i.val * cs[i.val] := by
  induction cs with
  | nil => simp [horner]
  | cons a cs ih =>
    simp only [List.length_cons]
    rw [Fin.sum_univ_succ]
    change (horner cs mu 0) * mu + a = _
    rw [ih, Finset.sum_mul]
    simp only [Fin.val_zero, pow_zero, one_mul, List.getElem_cons_zero, Fin.val_succ,
      List.getElem_cons_succ, pow_succ]
    rw [add_comm]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    ring

private theorem before (i : Usize) (h : 0 < i.val) :
    (i.wrapping_sub 1#usize).val + 1 = i.val := by
  rw [Usize.wrapping_sub_val_eq]
  have sz := i.hSize
  rw [show (1#usize).val = 1 by rfl,
    show i.val + (UScalar.size .Usize - 1) = (i.val - 1) + UScalar.size .Usize by omega,
    Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  omega

private theorem sum_loop (cs : Slice Native) (w : W) (i : Usize) (out : W)
    (h : sum_coordinates_loop cs w i = .ok out) :
    decode out = decode w + ((cs.val.drop i.val).map decodeNative).sum := by
  unfold sum_coordinates_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold sum_coordinates_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change i.val < cs.val.length at guard
    obtain ⟨v, index, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨w', added, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    have ix := Slice.index_usize_spec cs i guard
    rw [index, WP.spec_ok] at ix
    have next := sliceNextIndex cs i guard
    have decreasing : cs.val.length - (i.wrapping_add 1#usize).val < cs.val.length - i.val := by omega
    rw [sum_loop cs w' _ out tail, decode_word_add added, next, List.drop_eq_getElem_cons guard, ← ix]
    simp only [List.map_cons, List.sum_cons, add_assoc]
    rfl
  next guard =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬ i.val < cs.val.length at guard
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_lt guard)]
termination_by cs.val.length - i.val
decreasing_by exact decreasing

private theorem coordinate_sum (cs : Slice Native) (out : W) (h : sum_coordinates cs = .ok out) :
    decode out = (cs.val.map decodeNative).sum := by
  have eq := sum_loop cs _ 0#usize out h
  simpa only [show decode ⟨0#u64, 0#u64⟩ = 0 by rfl, show (0#usize).val = 0 by rfl, zero_add, List.drop_zero] using eq

def TargetValue (ch : weights.Challenges) (s : Statement) (v : K) : Prop :=
  ∃ w, weights.target.claim s (coordinateWord ch.omega) (coordinateWord ch.delta) (coordinateWord ch.gamma) = .ok w ∧
    decode w = v

private theorem targets_loop (st : Slice Statement) (ch : weights.Challenges) (w : W) (i : Usize) (out : W)
    (bound : i.val ≤ st.val.length)
    (h : target_sum_loop Statement.Insts.Ns_compressClaimTarget st (coordinateWord ch.omega)
      (coordinateWord ch.delta) (coordinateWord ch.gamma) (coordinateWord ch.mu) w i = .ok out) :
    ∃ values, List.Forall₂ (TargetValue ch) (st.val.take i.val) values ∧
      decode out = horner values (decodeNative ch.mu) (decode w) := by
  unfold target_sum_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold target_sum_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change 0 < i.val at guard
    let j := i.wrapping_sub 1#usize
    have next : j.val + 1 = i.val := before _ guard
    have room : j.val < st.val.length := by omega
    have smaller : j.val < i.val := by omega
    simp only [lift, bind_ok] at body
    obtain ⟨s, read, body⟩ := returned body
    obtain ⟨target, value, body⟩ := returned body
    obtain ⟨prod, mul, body⟩ := returned body
    obtain ⟨w', add, body⟩ := returned body
    cases Result.ok.injEq.mp body
    obtain ⟨vs, rel, eval⟩ := targets_loop st ch w' j out (by omega) tail
    have ix := Slice.index_usize_spec st j room
    rw [read, WP.spec_ok] at ix
    refine ⟨vs ++ [decode target], ?_, ?_⟩
    · rw [← next, List.take_succ_eq_append_getElem room, ← ix]
      exact List.rel_append rel (.cons ⟨target, value, rfl⟩ .nil)
    · rw [eval, decode_word_add add, decode_word_mul mul]
      simp only [horner, List.foldr_append, List.foldr_cons, List.foldr_nil]
      rfl
  next guard =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬ 0 < i.val at guard
    exact ⟨[], by simp [show i.val = 0 by omega], rfl⟩
termination_by i.val
decreasing_by exact smaller

theorem of_success {st : Slice Statement} {ch : weights.Challenges} {initial : Native}
    (h : claimed_sum st ch = .ok initial) :
    ∃ values, List.Forall₂ (TargetValue ch) st.val values ∧ decodeNative initial =
      (∑ i : Fin values.length, decodeNative ch.mu ^ i.val * values[i.val]) +
        (ch.psi.val.map decodeNative).sum * (ch.xi.val.map decodeNative).sum := by
  unfold claimed_sum at h
  simp only [coordinate_projection, lift, bind_ok] at h
  obtain ⟨targets, batched, h⟩ := returned h
  obtain ⟨ps, psi, h⟩ := returned h
  obtain ⟨xs, xi, h⟩ := returned h
  obtain ⟨lookup, mul, h⟩ := returned h
  obtain ⟨total, add, converted⟩ := returned h
  obtain ⟨vs, rel, eq⟩ := targets_loop st ch _ st.len targets (by rfl) batched
  simp only [Slice.len_val, Slice.length, List.take_length] at rel
  refine ⟨vs, rel, ?_⟩
  rw [decode_coordinate converted, decode_word_add add, decode_word_mul mul, coordinate_sum _ _ psi,
    coordinate_sum _ _ xi, eq]
  change horner vs (decodeNative ch.mu) 0 + _ = _
  rw [horner_eq]
  simp only [Array.to_slice, alloc.vec.Vec.deref, Slice.from_val]

private theorem transfer {α : Type} {rows : List α} {values : List K} {R : α → K → Prop}
    (rel : List.Forall₂ R rows values) (mu : K) (f : Fin rows.length → K)
    (each : ∀ i v, R (rows.get i) v → v = f i) :
    (∑ i : Fin values.length, mu ^ i.val * values[i.val]) = ∑ i : Fin rows.length, mu ^ i.val * f i := by
  rw [← Fin.sum_congr' _ rel.length_eq]
  apply Finset.sum_congr rfl
  intro i _
  apply congrArg (mu ^ i.val * ·)
  exact each i _ (rel.get i.isLt (rel.length_eq ▸ i.isLt))

theorem sum_eq {st : Slice Statement} {ch : weights.Challenges} {initial : Native}
    (h : claimed_sum st ch = .ok initial) (f : Fin st.val.length → K)
    (each : ∀ i v, TargetValue ch (st.val.get i) v → v = f i) :
    decodeNative initial = (∑ i : Fin st.val.length, decodeNative ch.mu ^ i.val * f i) +
      (ch.psi.val.map decodeNative).sum * (ch.xi.val.map decodeNative).sum := by
  obtain ⟨_, ordered, value⟩ := of_success h
  rw [value, transfer ordered _ f each]

open Lean Elab Command in
run_cmd do
  let found ← liftCoreM <| collectAxioms ``sum_eq
  let projection ← liftCoreM <| collectAxioms ``Statement.impl.claim
  let matrix ← liftCoreM <| collectAxioms ``neo_ccs.matrix.Mat.to_dense_vec
  let foundations := [``propext, ``Classical.choice, ``Quot.sound]
  let extra := found.toList.filter fun n => !(foundations.contains n || projection.contains n || matrix.contains n)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in sum_eq: {extra}"

end Nightstream.StartingClaim
