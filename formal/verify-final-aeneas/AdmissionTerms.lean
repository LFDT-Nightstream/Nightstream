import VerifyFinal
import SourceResult
import TerminalUseClaims
import TerminalPadding

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression

namespace Nightstream.Admission

private theorem arrayBound {T : Type} {n i : Usize} {xs : Array T n} {v : T}
    (read : xs.index_usize i = .ok v) : i.val < n.val := by
  by_contra! far
  have outside : xs.val[i.val]? = none := List.getElem?_eq_none (xs.property ▸ far)
  simp [Array.index_usize, outside] at read

private abbrev Rows := alloc.vec.Vec (Usize × Norm)

private theorem claimLoop (self : BoundedDepth) (depths : Slice U64) (rows : Rows)
    {out : Rows} {finish : BoundedDepth} (small : rows.val.length ≤ 2)
    (run : BoundedDepth.compression_claims_loop self depths rows = .ok (finish, out)) : out.val.length ≤ 2 := by
  unfold BoundedDepth.compression_claims_loop loop at run
  obtain ⟨_, body, next⟩ := returned run
  unfold BoundedDepth.compression_claims_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change rows.val.length < depths.val.length at room
    obtain ⟨_, _, body⟩ := returned body
    obtain ⟨_, _, body⟩ := returned body
    obtain ⟨_, read, body⟩ := returned body
    obtain ⟨_, _, body⟩ := returned body
    obtain ⟨rows', pushed, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have bound : rows.val.length < 2 := arrayBound read
    have progress : rows'.val.length = rows.val.length + 1 := by simp [pushValue pushed]
    exact claimLoop self depths rows' (by omega) next
  next =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp next
    exact small
termination_by depths.val.length - rows.val.length

theorem claimCount {self : BoundedDepth} {pc depths rows}
    (run : BoundedDepth.compression_claims self pc depths = .ok rows) : rows.val.length ≤ 3 := by
  unfold BoundedDepth.compression_claims at run
  obtain ⟨⟨finish, batch⟩, built, run⟩ := returned run
  simp only [lift, bind_ok] at run
  obtain ⟨_, _, run⟩ := returned run
  obtain ⟨_, _, added⟩ := returned run
  have small := claimLoop self depths (alloc.vec.Vec.with_capacity _ depths.len) (by change 0 ≤ 2; decide) built
  simp only [pushValue added, List.length_append, List.length_singleton]
  omega

private theorem keyBlock {l : layout.Layout} {b : Usize} (key : l.key_vars.val = 30)
    (run : layout.Layout.key_block_vars l = .ok b) : b.val = 19 := by
  unfold layout.Layout.key_block_vars at run
  obtain ⟨lane, read, end_⟩ := returned run
  simp only [lift, bind_ok] at end_
  cases Result.ok.injEq.mp end_
  rw [TerminalKey.six read]
  unfold ns_compress.key.ROW_VARS
  change ((l.key_vars.wrapping_sub 6#usize).wrapping_sub 5#usize).val = 19
  rcases System.Platform.numBits_eq with p | p <;> simp [UScalar.size_def, p, key]

private theorem termFloor (tables cells witness blocks : Usize)
    (ts : tables.val ≤ 3) (cs : cells.val ≤ 3) (ks : blocks.val = 19)
    (ws : witness.val = 26 ∨ witness.val = 27) :
    let batch := ((18#usize).wrapping_add 4#usize).wrapping_add cells
    let key := (2#usize).wrapping_mul ((6#usize).wrapping_add blocks)
    let raw := (((tables.wrapping_add batch).wrapping_add 2#usize).wrapping_add witness).wrapping_add
      ((6#usize).wrapping_mul witness)
    193 ≤ (raw.wrapping_add key).val := by
  dsimp only
  rcases System.Platform.numBits_eq with p | p <;> simp [UScalar.size_def, p, ks] <;> omega

private theorem termsLoop (l : layout.Layout) (tables i out : Usize)
    (cells : l.cells.val.length ≤ 3) (indexed : i.val ≤ l.cells.val.length)
    (count : tables.val ≤ i.val) (key : l.key_vars.val = 30)
    (witness : l.witness_vars.val = 26 ∨ l.witness_vars.val = 27)
    (run : error_terms_loop l MATRICES tables i = .ok (some out)) : 193 ≤ out.val := by
  unfold error_terms_loop loop at run
  obtain ⟨_, body, next⟩ := returned run
  unfold error_terms_loop.body at body
  dsimp only at body
  split at body
  next more =>
    change i.val < l.cells.val.length at more
    have later : (i.wrapping_add 1#usize).val = i.val + 1 :=
      sliceNextIndex l.cells.slice i more
    have extra : (tables.wrapping_add 1#usize).val = tables.val + 1 :=
      sliceNextIndex l.cells.slice tables (lt_of_le_of_lt count more)
    obtain ⟨cell, _, body⟩ := returned body
    cases tag : cell.table with
    | none =>
      simp only [tag, lift, bind_ok] at body
      cases Result.ok.injEq.mp body
      exact termsLoop l _ _ out cells (by omega) (by omega) key witness next
    | some p =>
      rcases p with ⟨bound, fraction⟩
      rw [tag] at body
      obtain ⟨passed, _, body⟩ := returned body
      split at body
      · simp only [lift, bind_ok] at body
        cases Result.ok.injEq.mp body
        exact termsLoop l _ _ out cells (by omega) (by omega) key witness next
      · cases Result.ok.injEq.mp body
        cases Result.ok.injEq.mp next
  next stopped =>
    simp only [TerminalPadding.kappa, lift, bind_ok] at body
    obtain ⟨b, read, body⟩ := returned body
    obtain ⟨lanes, readLanes, body⟩ := returned body
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp next
    have bk := keyBlock key read
    rw [TerminalKey.six readLanes]
    unfold MATRICES nightstream_fprime.package.v1_2.PI_CCS_V1_2_MATRIX_COUNT
    exact termFloor tables l.cells.len l.witness_vars b (by omega) cells bk witness
termination_by l.cells.val.length - i.val
decreasing_by all_goals omega

theorem key30Terms {l : layout.Layout} {out : Usize}
    (cells : l.cells.val.length ≤ 3) (key : l.key_vars.val = 30)
    (witness : l.witness_vars.val = 26 ∨ l.witness_vars.val = 27)
    (run : error_terms l MATRICES = .ok (some out)) : 193 ≤ out.val := by
  exact termsLoop l 0#usize 0#usize out cells (Nat.zero_le _) (by decide) key witness run

end Nightstream.Admission
