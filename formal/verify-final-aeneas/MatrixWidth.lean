import VerifyFinal
import SourceResult

open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open nightstream neo_ccs.matrix

namespace Nightstream.MatrixWidth

private abbrev cloneF := neo_math.field.Fq.Insts.CoreCloneClone

private theorem packedLength (count : Usize) (packed : alloc.rcs.arc.Arc (PackedSignedUnit U64))
    (cells out : alloc.vec.Vec U64) (bound : cells.val.length ≤ count.val)
    (h : Mat.to_dense_vec_loop cloneF count packed cells = .ok out) :
    out.val.length = count.val := by
  unfold Mat.to_dense_vec_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold Mat.to_dense_vec_loop.body at body
  dsimp only at body
  split at body
  next hi =>
    change cells.val.length < count.val at hi
    obtain ⟨_, _, body⟩ := returned body
    obtain ⟨v, _, body⟩ := returned body
    simp only [neo_math.field.Fq.Insts.CoreCloneClone.clone, bind_ok] at body
    obtain ⟨next, pushed, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have length : next.val.length = cells.val.length + 1 := by simp [pushValue pushed]
    exact packedLength count packed next out (by omega) go
  next done =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬ cells.val.length < count.val at done
    omega
termination_by count.val - cells.val.length
decreasing_by omega

private theorem densePrefix (count : Usize) (data : alloc.vec.Vec U64) (s : Slice U64)
    (h : alloc.vec.Vec.index (core.slice.index.SliceIndexRangeToUsizeSlice U64)
      data ⟨count⟩ = .ok s) :
    s.val = data.val.take count.val ∧ count.val ≤ data.val.length := by
  change core.slice.index.SliceIndexRangeToUsizeSlice.index ⟨count⟩ data.slice = _ at h
  unfold core.slice.index.SliceIndexRangeToUsizeSlice.index at h
  split at h
  next ok =>
    cases Result.ok.injEq.mp h
    exact ⟨by simp [List.slice, alloc.vec.Vec.val], ok⟩
  · exact (fail_not_ok h).elim

private theorem copied (s : Slice U64) (out : alloc.vec.Vec U64)
    (h : alloc.slice.Slice.to_vec cloneF s = .ok out) : s.val = out.val := by
  have copy := alloc.slice.Slice.to_vec_spec cloneF s (by intros; rfl)
  rw [h, WP.spec_ok] at copy
  exact congrArg Slice.val copy

theorem denseLength (x : Mat U64) (out : alloc.vec.Vec U64)
    (h : Mat.to_dense_vec cloneF x = .ok out) :
    out.val.length = (x.rows.wrapping_mul x.cols).val := by
  unfold Mat.to_dense_vec at h
  simp only [lift, bind_ok] at h
  cases kind : x.storage with
  | Dense data _ =>
    rw [kind] at h
    obtain ⟨s, hs, ho⟩ := returned h
    obtain ⟨eq, bound⟩ := densePrefix _ _ _ hs
    rw [← copied _ _ ho, eq, List.length_take, Nat.min_eq_left bound]
  | Constant value =>
    rw [kind] at h
    simp only [neo_math.field.Fq.Insts.CoreCloneClone.clone, bind_ok] at h
    unfold alloc.vec.from_elem_global at h
    have rep := alloc.vec.from_elem_spec cloneF value (x.rows.wrapping_mul x.cols) rfl
    rw [h, WP.spec_ok] at rep
    exact rep.2
  | Packed p =>
    rw [kind] at h
    exact packedLength _ _ _ _ (Nat.zero_le _) h

private theorem denseCopy (rows cols : Usize) (data : alloc.vec.Vec U64) (identity : Bool)
    (width : (rows.wrapping_mul cols).val = data.val.length) :
    Mat.to_dense_vec cloneF ⟨rows, cols, .Dense data identity⟩ = .ok data := by
  let count := rows.wrapping_mul cols
  have bound : count.val ≤ data.val.length := Nat.le_of_eq width
  have run : alloc.vec.Vec.index (core.slice.index.SliceIndexRangeToUsizeSlice U64) data ⟨count⟩ =
      .ok data.slice := by
    change core.slice.index.SliceIndexRangeToUsizeSlice.index ⟨count⟩ data.slice = _
    unfold core.slice.index.SliceIndexRangeToUsizeSlice.index
    split
    · congr 1
      apply Slice.ext
      simp [List.slice, show count.val = data.val.length from width, alloc.vec.Vec.val]
    next invalid => exact (invalid bound).elim
  unfold Mat.to_dense_vec
  simp only [lift, bind_ok]
  rw [run, bind_ok]
  have copy := alloc.slice.Slice.to_vec_spec cloneF data.slice (by intros; rfl)
  cases result : alloc.slice.Slice.to_vec cloneF data.slice with
  | ret value =>
    rw [result, WP.spec_ok] at copy
    congr 1
    exact alloc.vec.Vec.ext _ _ (congrArg Slice.val copy.symm)
  | div => simp [result] at copy
  | vis e k => simp [result] at copy

private theorem checkedWidth (rows cols n : Usize) (h : rows.checked_mul cols = some n) :
    (rows.wrapping_mul cols).val = n.val := by
  have product := Usize.checked_mul_bv_spec rows cols
  rw [h] at product
  rw [Usize.wrapping_mul_val_eq, Nat.mod_eq_of_lt, product.2.1]
  have room := UScalar.hSize n
  omega

theorem fromRowMajor (rows cols : Usize) (data : alloc.vec.Vec U64) (x : Mat U64)
    (built : Mat.from_row_major cloneF rows cols data = .ok x) :
    Mat.to_dense_vec cloneF x = .ok data := by
  unfold Mat.from_row_major at built
  simp only [lift, bind_ok] at built
  cases checked : rows.checked_mul cols with
  | none => simp [checked, core.option.Option.expect] at built
  | some count =>
    simp only [checked, core.option.Option.expect, Result.ofOption, bind_ok] at built
    unfold massert at built
    split at built
    next same =>
      simp only [bind_ok, Result.ok.injEq] at built
      subst x
      apply denseCopy
      rw [checkedWidth _ _ _ checked, same]
      rfl
    · simp at built

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound, ``alloc.rcs.arc.Arc,
    ``alloc.rcs.arc.Arc.Insts.CoreOpsDerefDeref.deref, ``PackedSignedUnit.value]
  for thm in [``denseLength, ``fromRowMajor] do
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter (!allowed.contains ·)
    unless extra.isEmpty do
      throwError m!"Unexpected assumptions in {thm}: {extra}"

end Nightstream.MatrixWidth
