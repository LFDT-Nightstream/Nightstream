import AkitaOpeningRequests
import Mathlib.Algebra.BigOperators.Intervals

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress Finset CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.MatrixChunk

private theorem clipped (count first : Usize) :
    (core.cmp.impls.OrdUsize.min count (core.num.Usize.saturating_add first 4096#usize)).val =
      min count.val (first.val + 4096) := by
  have upper : UScalar.max .Usize < 2 ^ UScalarTy.Usize.numBits := by
    rw [UScalar.max]
    have := (0#usize).hBounds
    omega
  have sat : (core.num.Usize.saturating_add first 4096#usize).val =
      min (UScalar.max .Usize) (first.val + 4096) := by
    change (BitVec.ofNat _ (min (UScalar.max .Usize) (first.val + 4096))).toNat = _
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (lt_of_le_of_lt (min_le_left _ _) upper)]
  have countBound : count.val ≤ UScalar.max .Usize := by
    rw [UScalar.max]
    have := count.hBounds
    omega
  have inner := min_assoc count.val (UScalar.max .Usize) (first.val + 4096)
  simp only [core.cmp.impls.OrdUsize.min]
  split <;> simp_all
  omega

private theorem cover {M : Type} [AddCommMonoid M] (f : Nat → M) (count chunks : Nat) :
    (∑ j ∈ range chunks, ∑ i ∈ Ico (min count (j * 4096)) (min count ((j + 1) * 4096)), f i) =
      ∑ i ∈ range (min count (chunks * 4096)), f i := by
  induction chunks with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ih, range_eq_Ico, range_eq_Ico, sum_Ico_consecutive _ (Nat.zero_le _)]
    exact min_le_min_left _ (by omega)

theorem coverage {M : Type} [AddCommMonoid M] (f : Nat → M) {count chunks : Usize}
    (number : core.num.Usize.div_ceil count 4096#usize = .ok chunks) :
    (∑ j ∈ range chunks.val, ∑ i ∈ Ico (min count.val (j * 4096)) (min count.val ((j + 1) * 4096)), f i) =
      ∑ i ∈ range count.val, f i := by
  have info := core.num.Usize.div_ceil.spec_bounds count 4096#usize (by decide)
  rw [number, WP.spec_ok] at info
  change count.val ≤ chunks.val * 4096 ∧ _ at info
  rw [cover, min_eq_left info.1]

abbrev Word := akita.requests.Word
abbrev Product (T : Type) := core.ops.function.Fn T Usize Word

structure RowTrace {T : Type} (op : Product T) (p : T) (start length : Nat) (sum : K) where
  values : List (Usize × Word)
  indices : values.map (·.1.val) = List.range' start length
  products : ∀ item ∈ values, op.call p item.1 = .ok item.2
  total : sum = (values.map (fun item => decode item.2)).sum

theorem RowTrace.bounds {T : Type} {op : Product T} {p : T} {start length : Nat} {out : K}
    (trace : RowTrace op p start length out) {item : Usize × Word} (mem : item ∈ trace.values) :
    start ≤ item.1.val ∧ item.1.val < start + length := by
  have member : item.1.val ∈ trace.values.map (·.1.val) := List.mem_map_of_mem mem
  rw [trace.indices] at member
  exact List.mem_range'_1.mp member

theorem RowTrace.sum {T : Type} {op : Product T} {p : T} {start length : Nat} {out : K}
    (trace : RowTrace op p start length out) (f : Nat → K)
    (each : ∀ row word, op.call p row = .ok word → decode word = f row.val) :
    out = ∑ i ∈ Ico start (start + length), f i := by
  have products : trace.values.map (fun item => decode item.2) =
      (trace.values.map (·.1.val)).map f := by
    rw [List.map_map]
    apply List.map_congr_left
    intro item mem
    exact each item.1 item.2 (trace.products item mem)
  rw [trace.total, products, trace.indices, ← List.toFinset_range'_1, List.sum_toFinset _ List.nodup_range']

private theorem loop_rows {T : Type} (op : Product T) (p : T) (first last : Usize) (a out : Word)
    (run : weights.matrix.chunk_sum_loop op p first last a = .ok out) :
    ∃ words : List (Usize × Word), words.map (·.1.val) = List.range' first.val (last.val - first.val) ∧
      (∀ item ∈ words, op.call p item.1 = .ok item.2) ∧
      decode out = decode a + (words.map (fun item => decode item.2)).sum := by
  unfold weights.matrix.chunk_sum_loop loop at run
  obtain ⟨_, tested, tail⟩ := returned run
  unfold weights.matrix.chunk_sum_loop.body at tested
  dsimp only at tested
  split at tested
  next room =>
    change first.val < last.val at room
    obtain ⟨word, evaluated, tested⟩ := returned tested
    obtain ⟨b, added, tested⟩ := returned tested
    simp only [lift, bind_ok] at tested
    cases Result.ok.injEq.mp tested
    have advance : (first.wrapping_add 1#usize).val = first.val + 1 := by
      rw [Usize.wrapping_add_val_eq]
      exact Nat.mod_eq_of_lt (lt_of_le_of_lt room last.hSize)
    obtain ⟨words, order, reads, sum⟩ := loop_rows op p _ last b out tail
    refine ⟨(first,word) :: words, ?_, ?_, ?_⟩
    · simp only [List.map_cons, order, advance]
      rw [show last.val - first.val = (last.val - (first.val + 1)) + 1 by omega, List.range'_succ]
    · intro item mem
      rcases List.mem_cons.mp mem with rfl | rest
      · exact evaluated
      · exact reads item rest
    · rw [sum, decode_word_add added, add_assoc]
      rfl
  next done =>
    change ¬ first.val < last.val at done
    cases Result.ok.injEq.mp tested
    cases Result.ok.injEq.mp tail
    exact ⟨[], by simp [Nat.sub_eq_zero_of_le (Nat.le_of_not_gt done)], by simp, by simp⟩
termination_by last.val - first.val
decreasing_by omega

theorem chunk_rows {T : Type} (op : Product T) (p : T) {count chunks j : Usize} {out : Word}
    (number : core.num.Usize.div_ceil count 4096#usize = .ok chunks) (inRange : j.val < chunks.val)
    (run : weights.matrix.chunk_sum op count j p = .ok out) :
    Nonempty (RowTrace op p (j.val * 4096) (min count.val ((j.val + 1) * 4096) - j.val * 4096) (decode out)) := by
  have info := core.num.Usize.div_ceil.spec_bounds count 4096#usize (by decide)
  rw [number, WP.spec_ok] at info
  change count.val ≤ chunks.val * 4096 ∧ chunks.val * 4096 < count.val + 4096 at info
  have inside : j.val * 4096 < count.val := by omega
  have start : (j.wrapping_mul 4096#usize).val = j.val * 4096 := by
    rw [Usize.wrapping_mul_val_eq]
    exact Nat.mod_eq_of_lt (lt_trans inside count.hSize)
  unfold weights.matrix.chunk_sum at run
  simp only [weights.matrix.CHUNK_ROWS, bind_ok, lift] at run
  obtain ⟨words, order, each, total⟩ := loop_rows _ _ _ _ _ _ run
  rw [clipped, start] at order
  rw [show j.val * 4096 + 4096 = (j.val + 1) * 4096 by omega] at order
  have zero : decode akita.requests.Word.ZERO = 0 := by unfold akita.requests.Word.ZERO; rfl
  exact ⟨⟨words, order, each, by simpa only [zero, zero_add] using total⟩⟩

noncomputable abbrev rowOp := weights.matrix.weighted_sum.closure.Insts.CoreOpsFunctionFnTupleUsizeWord

theorem row_factors {rows w omega slots j value}
    (run : rowOp.call (w, rows, omega, slots) j = .ok value) :
    ∃ weight evaluation, weights.RowWeights.at w j = .ok weight ∧
      neo_reductions.superneo_eval.factored.FactoredRows.weighted_row rows j omega slots = .ok evaluation ∧
      decode value = decodeNative weight * decodeNative evaluation := by
  simp only [weights.matrix.weighted_sum.closure.Insts.CoreOpsFunctionFnTupleUsizeWord.call] at run
  obtain ⟨weight, weighted, run⟩ := returned run
  simp only [coordinate_projection, bind_ok] at run
  obtain ⟨evaluation, evaluated, run⟩ := returned run
  refine ⟨weight, evaluation, weighted, evaluated, ?_⟩
  have product := decode_word_mul (x := coordinateWord weight) (y := coordinateWord evaluation) (out := value) run
  simpa only [show decode (coordinateWord weight) = decodeNative weight by rfl,
    show decode (coordinateWord evaluation) = decodeNative evaluation by rfl] using product

theorem mapped_chunk {rows w omega slots} {count chunks j : Usize} {out : Word}
    (number : core.num.Usize.div_ceil count 4096#usize = .ok chunks) (inside : j.val < chunks.val)
    (run : weights.matrix.sum_chunks.closure.Insts.CoreOpsFunctionFnTupleUsizeWord.call rowOp
      (count, (w, rows, omega, slots)) j = .ok out) :
    Nonempty (RowTrace rowOp (w, rows, omega, slots) (j.val * 4096)
      (min count.val ((j.val + 1) * 4096) - j.val * 4096) (decode out)) := by
  change weights.matrix.chunk_sum (Shared0F.Insts.CoreOpsFunctionFn rowOp) count j _ = _ at run
  obtain ⟨trace⟩ := chunk_rows _ _ number inside run
  exact ⟨⟨trace.values, trace.indices, trace.products, trace.total⟩⟩

theorem physical_factors {rows w omega slots} {count chunks j : Usize} {out : Word}
    (number : core.num.Usize.div_ceil count 4096#usize = .ok chunks) (inside : j.val < chunks.val)
    (run : weights.matrix.sum_chunks.closure.Insts.CoreOpsFunctionFnTupleUsizeWord.call rowOp
      (count, (w, rows, omega, slots)) j = .ok out) :
    ∃ trace : RowTrace rowOp (w, rows, omega, slots) (j.val * 4096)
        (min count.val ((j.val + 1) * 4096) - j.val * 4096) (decode out),
      ∀ item ∈ trace.values, item.1.val < count.val ∧
        ∃ weight evaluation, weights.RowWeights.at w item.1 = .ok weight ∧
        neo_reductions.superneo_eval.factored.FactoredRows.weighted_row rows item.1 omega slots = .ok evaluation ∧
        decode item.2 = decodeNative weight * decodeNative evaluation := by
  obtain ⟨trace⟩ := mapped_chunk number inside run
  refine ⟨trace, fun item mem => ⟨?_, row_factors (trace.products item mem)⟩⟩
  have h := trace.bounds mem
  have endBound := min_le_left count.val ((j.val + 1) * 4096)
  omega

theorem merge_words {left right out}
    (run : weights.matrix.sum_chunks.closure_2.Insts.CoreOpsFunctionFnPairWordWordWord.call
      rowOp () (left,right) = .ok out) : decode out = decode left + decode right :=
  decode_word_add run

theorem initial_word {out}
    (run : weights.matrix.sum_chunks.closure_1.Insts.CoreOpsFunctionFnTupleWord.call rowOp () () = .ok out) :
    decode out = 0 := by
  cases Result.ok.injEq.mp run
  unfold akita.requests.Word.ZERO
  rfl

theorem dispatch {T : Type} (op : Product T) {product : T} {count : Usize} {out : Word}
    (run : weights.matrix.sum_chunks op count product = .ok out) :
    ∃ n, core.num.Usize.div_ceil count 4096#usize = .ok n ∧
      weights.matrix.map_reduce
        (weights.matrix.sum_chunks.closure.Insts.CoreOpsFunctionFnTupleUsizeWord op)
        (weights.matrix.sum_chunks.closure_1.Insts.CoreOpsFunctionFnTupleWord op)
        (weights.matrix.sum_chunks.closure_2.Insts.CoreOpsFunctionFnPairWordWordWord op)
        n (count, product) () () = .ok out := by
  unfold weights.matrix.sum_chunks weights.matrix.CHUNK_ROWS at run
  obtain ⟨n, number, reduced⟩ := returned run
  exact ⟨n, number, reduced⟩

theorem weighted_call {rows w omega slots out}
    (run : weights.matrix.weighted_sum rows w omega slots = .ok out) :
    ∃ shape word, neo_reductions.superneo_eval.factored.FactoredRows.impl.shape rows = .ok shape ∧
      weights.matrix.sum_chunks rowOp shape.rows (w, rows, omega, slots) = .ok word ∧
      decodeNative out = decode word := by
  unfold weights.matrix.weighted_sum at run
  obtain ⟨shape, sized, run⟩ := returned run
  obtain ⟨word, summed, converted⟩ := returned run
  exact ⟨shape, word, sized, summed, decode_coordinate converted⟩

open Lean Elab Command in
run_cmd
  let logic := [``propext, ``Classical.choice, ``Quot.sound]
  let rows ← liftCoreM <| collectAxioms ``rowOp
  let driver ← liftCoreM <| collectAxioms ``weights.matrix.sum_chunks
  let caller ← liftCoreM <| collectAxioms ``weights.matrix.weighted_sum
  let obligations := [
    (``coverage, logic), (``RowTrace.bounds, logic), (``RowTrace.sum, logic), (``chunk_rows, logic),
    (``row_factors, logic ++ rows.toList), (``mapped_chunk, logic ++ rows.toList),
    (``physical_factors, logic ++ rows.toList), (``initial_word, logic ++ rows.toList), (``merge_words, logic ++ rows.toList),
    (``dispatch, logic ++ driver.toList), (``weighted_call, logic ++ caller.toList)]
  for (decl, allowed) in obligations do
    let deps ← liftCoreM <| collectAxioms decl
    let bad := deps.toList.filter (fun dep => !allowed.contains dep)
    unless bad.isEmpty do throwError "{decl} depends on unexpected axioms {bad}"

end Nightstream.MatrixChunk
