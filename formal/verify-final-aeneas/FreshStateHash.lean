import FreshStateFields
import ClaimRows

open Aeneas Aeneas.Std Result ControlFlow nightstream CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.BoundedDepth nightstream_fprime.bounded_depth.words

namespace Nightstream.FreshStateHash

private abbrev Vec := alloc.vec.Vec U64
private abbrev A (n : Usize) := Aeneas.Std.Array U64 n
private abbrev cloneF := neo_math.field.Fq.Insts.CoreCloneClone

private theorem copied {s : Slice U64} {out : Vec}
    (h : alloc.slice.Slice.to_vec cloneF s = .ok out) : out.val = s.val := by
  have copy := alloc.slice.Slice.to_vec_spec cloneF s (by intros; rfl)
  rw [h, WP.spec_ok] at copy
  exact (congrArg Slice.val copy).symm

private theorem atIndex {α : Type} {n : Usize} {a : Aeneas.Std.Array α n}
    {i : Usize} {v : α} (bounds : i.val < n.val) (h : a.index_usize i = .ok v) :
    v = a.val[i.val]'(by simpa using bounds) := by
  have index := Array.index_usize_spec a i (by simpa using bounds)
  rw [h, WP.spec_ok] at index
  exact index

private theorem encodeDecode (raw : List U64) (canonical : SpongeAbsorb.Canonical raw) :
    (SpongeAbsorb.decode raw).map PoseidonReplay.word = raw := by
  rw [SpongeAbsorb.decode, List.map_map]
  conv_rhs => rw [← List.map_id raw]
  apply List.map_congr_left
  intro x hx
  apply UScalar.eq_of_val_eq
  exact Nat.mod_eq_of_lt (canonical x hx)

theorem decodeWords (xs : List F) : SpongeAbsorb.decode (xs.map PoseidonReplay.word) = xs := by
  rw [SpongeAbsorb.decode, List.map_map]
  conv_rhs => rw [← List.map_id xs]
  apply List.map_congr_left
  intro x _
  exact Fin.ext (Nat.mod_eq_of_lt x.isLt)

private theorem canonicalNat {x y : U64} (h : neo_math.field.Fq.new x = .ok y) :
    Poseidon2.ofNat y.val = Poseidon2.ofNat x.val := by
  apply Fin.ext
  change y.val % fieldModulus = x.val % fieldModulus
  rw [NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust.fq_new_value h, Nat.mod_mod]

private theorem firstFour (a : A 16#usize) :
    [a.val[0], a.val[1], a.val[2], a.val[3]] = a.val.take 4 := by
  apply List.ext_getElem (by simp)
  intro i h _
  have inside : i < 4 := by simpa only [List.length_cons, List.length_nil] using h
  interval_cases i <;> simp

private theorem cloned {v out : Vec} (h : alloc.vec.CloneVec.clone cloneF v = .ok out) :
    out.val = v.val := by
  unfold alloc.vec.CloneVec.clone at h
  obtain ⟨s, copy, h⟩ := returned h
  have identity := Slice.clone_spec (s := v.slice) (clone := neo_math.field.Fq.Insts.CoreCloneClone.clone)
    (fun _ _ => rfl)
  rw [copy, WP.spec_ok] at identity
  subst s
  cases Result.ok.injEq.mp h
  rfl

private theorem pairsLoop (v : Vec) (pairs : Slice (A 2#usize)) (i : Usize) {out : Vec}
    (h : append_pairs_loop v pairs i = .ok out) :
    out.val = v.val ++ (pairs.val.drop i.val).flatMap (·.val) := by
  unfold append_pairs_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold append_pairs_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change i.val < pairs.val.length at room
    obtain ⟨p, hp, body⟩ := returned body
    simp only [lift, bind_ok] at body
    obtain ⟨next, pushed, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have index := Slice.index_usize_spec pairs i room
    rw [hp, WP.spec_ok] at index
    rw [pairsLoop next pairs _ tail, ClaimRows.extended _ _ _ pushed, sliceNextIndex _ _ room,
      List.drop_eq_getElem_cons room, ← index]
    simp [Array.to_slice, Slice.from_val]
  next stop =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬ i.val < pairs.val.length at stop
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt stop)]
termination_by pairs.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ room]; omega

private theorem pairs {v out : Vec} {ps : Slice (A 2#usize)} (h : append_pairs v ps = .ok out) :
    out.val = v.val ++ ps.val.flatMap (·.val) := by simpa using pairsLoop v ps 0#usize h

private theorem hashWords {v : Vec} {out : A 4#usize} (h : hash_words v = .ok out) :
    out.val = (Poseidon2.hash (SpongeAbsorb.decode v.val)).map PoseidonReplay.word := by
  unfold hash_words at h
  obtain ⟨one, hone, h⟩ := returned h
  obtain ⟨paddedWords, pushed, h⟩ := returned h
  rw [SpongeAbsorb.new_zero, bind_ok] at h
  obtain ⟨final, ran, h⟩ := returned h
  simp only [neo_transcript.poseidon2.Poseidon2Transcript.state, bind_ok] at h
  obtain ⟨a, ha, h⟩ := returned h
  obtain ⟨b, hb, h⟩ := returned h
  obtain ⟨c, hc, h⟩ := returned h
  obtain ⟨d, hd, h⟩ := returned h
  cases Result.ok.injEq.mp h
  obtain ⟨_, canon, agreed, _⟩ := SpongeAbsorb.absorb _ _ _ SpongeAbsorb.zero_canonical ran
  have joined : SpongeAbsorb.decode paddedWords.deref.val = SpongeAbsorb.decode v.val ++ [1] := by
    simp only [alloc.vec.Vec.deref, Slice.from_val, SpongeAbsorb.decode, pushValue pushed, List.map_append,
      List.map_cons, List.map_nil, canonicalNat hone]
    rfl
  rw [SpongeAbsorb.zero_denotes_initial, joined] at agreed
  rw [← padded, ← agreed, List.map_take, encodeDecode _ canon]
  change [a,b,c,d] = final.st.val.take 4
  rw [atIndex (by decide) ha, atIndex (by decide) hb, atIndex (by decide) hc, atIndex (by decide) hd]
  exact firstFour _

private theorem words {s : Slot} {out : Vec} (h : s.words = .ok out) :
    SpongeAbsorb.decode out.val = slotFields s := by
  unfold Slot.words at h
  obtain ⟨_, cp, h⟩ := returned h
  obtain ⟨_, es, h⟩ := returned h
  obtain ⟨_, ps, h⟩ := returned h
  obtain ⟨_, xs, h⟩ := returned h
  obtain ⟨_, hd, h⟩ := returned h
  rw [pushValue h, ClaimRows.extended _ _ _ xs, pairs ps, pairs es, cloned cp]
  simp only [slotFields, alloc.vec.Vec.deref, Slice.from_val, SpongeAbsorb.decode,
    List.map_append, List.map_flatMap, List.map_cons, List.map_nil, canonicalNat hd]

private theorem slot {s : Slot} {out : A 4#usize} (h : s.digest = .ok out) :
    SpongeAbsorb.decode out.val = inner s := by
  unfold Slot.digest at h
  simp only [lift, bind_ok] at h
  obtain ⟨_, tag, h⟩ := returned h
  obtain ⟨_, ws, h⟩ := returned h
  obtain ⟨_, ext, h⟩ := returned h
  rw [hashWords h, decodeWords, ClaimRows.extended _ _ _ ext, copied tag]
  unfold inner
  rw [show ∀ a b, SpongeAbsorb.decode (a ++ b) = SpongeAbsorb.decode a ++ SpongeAbsorb.decode b from
    fun a b => List.map_append ..]
  rw [← words ws]
  simp only [Array.to_slice, alloc.vec.Vec.deref, Slice.from_val, SpongeAbsorb.decode]
  rfl

theorem state {s : nightstream_fprime.bounded_depth.words.State} {out : A 4#usize}
    (h : s.hash = .ok out) : out.val = (Poseidon2.hash (stateFields s)).map PoseidonReplay.word := by
  unfold nightstream_fprime.bounded_depth.words.State.hash at h
  simp only [lift, bind_ok] at h
  obtain ⟨_, tag, h⟩ := returned h
  obtain ⟨_, key0, h⟩ := returned h
  obtain ⟨_, firstKey, h⟩ := returned h
  obtain ⟨_, key1, h⟩ := returned h
  obtain ⟨_, secondKey, h⟩ := returned h
  obtain ⟨_, iter, h⟩ := returned h
  obtain ⟨_, iterPushed, h⟩ := returned h
  obtain ⟨_, z0, h⟩ := returned h
  obtain ⟨_, current, h⟩ := returned h
  obtain ⟨_, pc, h⟩ := returned h
  obtain ⟨_, pcPushed, h⟩ := returned h
  obtain ⟨_, s0, h⟩ := returned h
  obtain ⟨_, d0, h⟩ := returned h
  obtain ⟨_, p0, h⟩ := returned h
  obtain ⟨_, s1, h⟩ := returned h
  obtain ⟨_, d1, h⟩ := returned h
  obtain ⟨_, p1, h⟩ := returned h
  rw [hashWords h, ClaimRows.extended _ _ _ p1, ClaimRows.extended _ _ _ p0, pushValue pcPushed,
    ClaimRows.extended _ _ _ current, ClaimRows.extended _ _ _ z0, pushValue iterPushed,
    ClaimRows.extended _ _ _ secondKey, ClaimRows.extended _ _ _ firstKey, copied tag]
  have hd0 := slot d0
  have hd1 := slot d1
  rw [atIndex (by decide) s0] at hd0
  rw [atIndex (by decide) s1] at hd1
  simp only [stateFields, SpongeAbsorb.decode, Array.to_slice, Slice.from_val, List.map_append,
    List.map_cons, List.map_nil, canonicalNat iter, canonicalNat pc, atIndex (by decide) key0,
    atIndex (by decide) key1, getElem!_pos s.keys.val 0 (show 0 < s.keys.val.length by simp),
    getElem!_pos s.keys.val 1 (show 1 < s.keys.val.length by simp)]
  change (Poseidon2.hash (_ ++ SpongeAbsorb.decode _ ++ SpongeAbsorb.decode _)).map _ = _
  rw [hd0, hd1]
  rfl

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``state
  let extra := deps.toList.filter fun n => !([``propext, ``Classical.choice, ``Quot.sound].contains n)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in the native state hash: {extra}"

end Nightstream.FreshStateHash
