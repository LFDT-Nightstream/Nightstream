import FreshSlotEncoding
import FreshStateFields

open Aeneas Aeneas.Std Result ControlFlow nightstream CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust (decodeNative)
open lifecycle.bounded_depth.words

namespace Nightstream.FreshSlotReads

abbrev Pair := Aeneas.Std.Array U64 2#usize
abbrev Pairs := alloc.vec.Vec Pair
open ClaimRows (CE Coord Family)

private theorem pairWords (c : Coord) :
    SpongeAbsorb.decode c.value.val = serializeK (decodeNative c) := by
  have size : c.value.val.length = 2 := by simp
  apply List.ext_getElem (by simp [SpongeAbsorb.decode, size, serializeK])
  intro i bound _
  have small : i < 2 := by simpa [SpongeAbsorb.decode, size] using bound
  interval_cases i <;> simp [SpongeAbsorb.decode, serializeK, decodeNative] <;> rfl

private theorem coordinate {v : Coord} {a : Pair} (run : neo_math.field.coefficients v = .ok a) :
    a = v.value := by
  have size := v.value.property
  simp [neo_math.field.coefficients, Array.index_usize, size] at run
  subst a
  apply Aeneas.Std.Array.ext
  apply List.ext_getElem (by simp)
  intro n valid _
  have two : n < 2 := by simpa using valid
  interval_cases n <;> rfl

private theorem coordsLoop {xs : Slice Coord} {out next : Pairs} {i : Usize}
    (run : append_coords_loop out xs i = .ok next) :
    next.val = out.val ++ (xs.val.drop i.val).map (·.value) := by
  unfold append_coords_loop loop at run
  obtain ⟨_, body, go⟩ := returned run
  unfold append_coords_loop.body at body
  dsimp only at body
  split at body
  next more =>
    change i.val < xs.val.length at more
    obtain ⟨v, read, body⟩ := returned body
    obtain ⟨a, encoded, body⟩ := returned body
    obtain ⟨newOut, push, body⟩ := returned body
    simp only [lift, bind_ok, Result.ok.injEq] at body
    subst_vars
    have read' := Slice.index_usize_spec xs i more
    rw [read, WP.spec_ok] at read'
    rw [coordsLoop go, pushValue push, coordinate encoded, read', sliceNextIndex _ _ more]
    have tailEq := congrArg (List.map (fun (c : Coord) => c.value)) (List.drop_eq_getElem_cons more)
    exact (List.append_assoc _ _ _).trans (congrArg (out.val ++ ·) tailEq.symm)
  next stop =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬i.val < xs.val.length at stop
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt stop)]
termination_by xs.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ more]; omega

private theorem coords {xs : Slice Coord} {out next : Pairs} (run : append_coords out xs = .ok next) :
    next.val = out.val ++ xs.val.map (·.value) := by
  simpa using coordsLoop (i := 0#usize) run

private theorem sliced (family : Family) (s : Slice Coord)
    (h : alloc.vec.Vec.index (core.slice.index.SliceIndexRangeToUsizeSlice Coord) family
      ⟨neo_math.ring.D⟩ = .ok s) : s.val = family.val.take 64 ∧ 64 ≤ family.val.length := by
  change core.slice.index.SliceIndexRangeToUsizeSlice.index ⟨neo_math.ring.D⟩ family.slice = _ at h
  unfold core.slice.index.SliceIndexRangeToUsizeSlice.index at h
  split at h
  next ok =>
    cases Result.ok.injEq.mp h
    exact ⟨by simp [List.slice, alloc.vec.Vec.val, neo_math.ring.D], by simpa [neo_math.ring.D, alloc.vec.Vec.val] using ok⟩
  · exact (fail_not_ok h).elim

theorem pubSize {w : Usize} (h : nightstream_fprime.package.v1_2.PUBLIC_WORDS = .ok w) :
    w.val = 320 := by
  unfold nightstream_fprime.package.v1_2.PUBLIC_WORDS nightstream_fprime.package.v1_2.PUBLIC_RING_COLUMNS
    nightstream_fprime.package.v1_2.RING_DEGREE at h
  have spec := UScalar.mul_spec (x := 5#usize) (y := 64#usize) (by scalar_tac)
  rw [h, WP.spec_ok] at spec
  simpa using spec

private theorem indexed {α : Type} {xs : alloc.vec.Vec α} {i : Usize} {v : α}
    (run : xs.index_usize i = .ok v) : xs.val[i.val]? = some v := by
  unfold alloc.vec.Vec.index_usize at run
  change (match xs.val[i.val]? with | none => Result.fail .arrayOutOfBounds | some w => Result.ok w) = Result.ok v at run
  cases h : xs.val[i.val]? <;> simp_all

private theorem expected {α : Type} {w : α} {x : Option α} {msg}
    (run : core.option.Option.expect x msg = .ok w) : x = some w := by
  cases x <;> simp_all [core.option.Option.expect, Result.ofOption]

private theorem cellIndex {y cols r b a j : Usize}
    (rem : y % neo_math.ring.D = Result.ok r) (mul : r.checked_mul cols = some a)
    (div : y / neo_math.ring.D = Result.ok b) (add : a.checked_add b = some j) :
    j.val = (y.val % 64) * cols.val + y.val / 64 := by
  have hr := UScalar.rem_spec y (y := neo_math.ring.D) (by unfold neo_math.ring.D; decide)
  rw [rem, WP.spec_ok] at hr
  obtain ⟨q, hq, vq⟩ := UScalar.div_spec y (y := neo_math.ring.D) (by unfold neo_math.ring.D; decide)
  rw [div] at hq
  cases Result.ok.injEq.mp hq
  have hm := Usize.checked_mul_bv_spec r cols
  rw [mul] at hm
  have ha := Usize.checked_add_bv_spec a b
  rw [add] at ha
  rw [ha.2.1, hm.2.1, hr, vq]
  unfold neo_math.ring.D
  rfl

private theorem evalLoop (v : alloc.vec.Vec Family) (out next : Pairs) (i : Usize)
    (run : evaluations_loop v out i = .ok next) :
    next.val = out.val ++ ((v.val.drop i.val).flatMap fun row => row.val.take 64).map (·.value) ∧
    ∀ row ∈ v.val.drop i.val, 64 ≤ row.val.length := by
  unfold evaluations_loop loop at run
  obtain ⟨_, body, go⟩ := returned run
  unfold evaluations_loop.body at body
  dsimp only at body
  split at body
  next more =>
    change i.val < v.val.length at more
    obtain ⟨row, read, body⟩ := returned body
    obtain ⟨s, slice, body⟩ := returned body
    obtain ⟨newOut, appended, body⟩ := returned body
    simp only [lift, bind_ok, Result.ok.injEq] at body
    subst_vars
    have ix := alloc.vec.Vec.index_usize_spec v i more
    change v.index_usize i = .ok row at read
    rw [read, WP.spec_ok] at ix
    have inc := sliceNextIndex v.slice i more
    obtain ⟨eq, sizes⟩ := evalLoop v newOut next _ go
    rw [inc] at eq sizes
    rw [List.drop_eq_getElem_cons more, ← ix]
    exact ⟨by simp only [eq, coords appended, (sliced _ _ slice).1, List.flatMap_cons, List.map_append,
      List.append_assoc], by simpa using And.intro (sliced _ _ slice).2 sizes⟩
  next stop =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬i.val < v.val.length at stop
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt stop)]
termination_by v.val.length - i.val
decreasing_by rw [inc]; omega

private theorem evals (c : CE) {out : Pairs} (run : evaluations c = .ok out) :
    out.val = (FreshSlotEncoding.evalCoords c).map (·.value) ∧ 64 ≤ c.eval_k.val.length ∧
    ∀ row ∈ c.eval_a.val, 64 ≤ row.val.length := by
  unfold evaluations at run
  obtain ⟨_, _, run⟩ := returned run
  obtain ⟨s, slicedK, run⟩ := returned run
  obtain ⟨start, push, rest⟩ := returned run
  obtain ⟨result, sizes⟩ := evalLoop c.eval_a start out 0#usize rest
  have pad := sliced _ _ slicedK
  exact ⟨by simpa [FreshSlotEncoding.evalCoords, coords push, pad.1, alloc.vec.Vec.with_capacity,
    alloc.vec.Vec.new, List.map_append] using result, pad.2, by simpa using sizes⟩

private def publicCell (v : alloc.vec.Vec U64) (cols i : ℕ) :=
  PerClaimTarget.baseAt v.val ((i%64)*cols+i/64)

private theorem publicLoop (limit : Usize) (v : alloc.vec.Vec U64) (cols : Usize) (out done : alloc.vec.Vec U64)
    (room : out.val.length ≤ limit.val)
    (prefixEq : SpongeAbsorb.decode out.val = (List.range out.val.length).map (publicCell v cols.val))
    (run : dense_public_input_loop limit v cols out = .ok done) :
    SpongeAbsorb.decode done.val = (List.range limit.val).map (publicCell v cols.val) := by
  unfold dense_public_input_loop loop at run
  obtain ⟨_, body, go⟩ := returned run
  unfold dense_public_input_loop.body at body
  dsimp only at body
  split at body
  next more =>
    change out.val.length < limit.val at more
    obtain ⟨r, rem, body⟩ := returned body
    simp only [lift, bind_ok] at body
    obtain ⟨off, mul, body⟩ := returned body
    obtain ⟨b, div, body⟩ := returned body
    obtain ⟨j, add, body⟩ := returned body
    obtain ⟨f, read, body⟩ := returned body
    obtain ⟨y, push, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have addr := cellIndex rem (expected mul) div (expected add)
    change v.index_usize j = .ok f at read
    have item := indexed read
    change j.val = (out.val.length % 64) * cols.val + out.val.length / 64 at addr
    have cell : publicCell v cols.val out.val.length = ClaimRows.lane f := by
      simp only [publicCell, PerClaimTarget.baseAt, ← addr, item, Option.map_some, Option.getD_some]
    have size : y.val.length = out.val.length + 1 := by simp [pushValue push]
    exact publicLoop limit v cols y done (by omega) (by
      rw [size, List.range_succ, List.map_append, List.map_singleton, cell, ← prefixEq, pushValue push]
      simp [SpongeAbsorb.decode]; rfl) go
  next stop =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬out.val.length < limit.val at stop
    simpa [show limit.val = out.val.length by omega] using prefixEq
termination_by limit.val - out.val.length
decreasing_by omega

private theorem publicCells (c : CE) {v out : alloc.vec.Vec U64}
    (dense : neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone c.X = .ok v)
    (run : dense_public_input c = .ok out) :
    SpongeAbsorb.decode out.val = FreshSlotEncoding.publicWords c v.val := by
  unfold dense_public_input at run
  simp only [dense, neo_ccs.matrix.Mat.impl.cols, bind_ok] at run
  obtain ⟨limit, width, run⟩ := returned run
  have h := publicLoop limit v c.X.cols _ out (Nat.zero_le _) rfl run
  rw [pubSize width] at h
  exact h

theorem slotWords {c : CE} {d : U64} {v : alloc.vec.Vec U64} {s}
    (dense : neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone c.X = .ok v)
    (made : final_slot c d = .ok s) (commit : s.commitment.val.length = 1152) (families : c.eval_a.val.length = 4) :
    FreshStateHash.slotFields s = FreshSlotEncoding.fromValues (PerClaimTarget.values c v.val) d.val := by
  unfold final_slot at made
  obtain ⟨pub, pubOk, made⟩ := returned made
  unfold claim_slot at made
  obtain ⟨pt, point, made⟩ := returned made
  simp only [neo_ajtai.types.Commitment.impl.data, bind_ok] at made
  obtain ⟨cm, copied, made⟩ := returned made
  obtain ⟨ev, evalsOk, made⟩ := returned made
  cases Result.ok.injEq.mp made
  have clone := alloc.slice.Slice.to_vec_spec neo_math.field.Fq.Insts.CoreCloneClone c.c.data.deref (by intros; rfl)
  rw [copied, WP.spec_ok] at clone
  have cmEq : cm.val = c.c.data.val := by simpa [alloc.vec.Vec.deref, alloc.vec.Vec.val] using (congrArg Slice.val clone).symm
  obtain ⟨evEq, pad, lanes⟩ := evals c evalsOk
  have pointEq : pt.val = c.r.val.map (·.value) := by simpa [alloc.vec.Vec.deref, Slice.from_val,
    alloc.vec.Vec.with_capacity, alloc.vec.Vec.new, List.nil_append] using coords point
  rw [FreshSlotEncoding.ofSource c d.val v.val (cmEq ▸ commit) families pad lanes]
  simp [FreshStateHash.slotFields, cmEq, evEq, pointEq, publicCells c dense pubOk, List.flatMap_map,
    Function.comp_def, pairWords, natWord]

end Nightstream.FreshSlotReads
