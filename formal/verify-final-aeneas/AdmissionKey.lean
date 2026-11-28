import SourceResult
import VerifyFinal

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace

namespace Nightstream.Admission

private theorem lanes : layout.LANE_VARS = .ok 6#usize := by
  unfold layout.LANE_VARS neo_math.ring.D
  have shift : (1#usize <<< 6#usize : Result Usize) = .ok 64#usize := by
    change UScalar.shiftLeft 1#usize (6#usize).val = _
    unfold UScalar.shiftLeft
    rw [ite_eq_left (by have h := System.Platform.numBits_eq; change 6 < System.Platform.numBits; omega)]
    apply congrArg Result.ok
    apply UScalar.eq_of_val_eq
    change 64 % 2^System.Platform.numBits = 64
    rcases System.Platform.numBits_eq with p | p <;> simp [p]
  rw [shift]
  simp [massert]

private theorem scheduledBlocks (vars blocks : Usize)
    (row : (vars = 20#usize ∧ blocks = 512#usize) ∨ (vars = 30#usize ∧ blocks = 524288#usize)) :
    akita.blocks_for_key_vars vars = .ok blocks := by
  unfold akita.blocks_for_key_vars
  rw [lanes]
  simp only [lift, bind_ok, key.ROW_VARS, Result.ok.injEq]
  apply UScalar.eq_of_val_eq
  rcases row with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  all_goals
    change (Usize.wrapping_shl _ _).bv.toNat = _
    rw [Usize.wrapping_shl_bv_eq]
    change ((1#usize).bv <<< ((UScalar.cast .U32 _).val % UScalarTy.Usize.numBits)).toNat = _
    rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
    simp only [UScalar.cast_val_eq, Usize.wrapping_sub_val_eq,
      UScalar.size_def, UScalarTy.Usize_numBits_eq, UScalarTy.U32_numBits_eq]
    rcases System.Platform.numBits_eq with p | p <;> simp [p]

theorem key30Blocks {key : key.VerificationKey} (key30 : key.schedules.key_vars.val = 30) :
    key.blocks = .ok 524288#usize := by
  unfold ns_compress.key.VerificationKey.blocks akita.Schedules.blocks
  apply scheduledBlocks
  exact Or.inr ⟨UScalar.eq_of_val_eq (by simpa using key30), rfl⟩

private theorem smallRow : akita.blocks_for_key_vars 20#usize = .ok 512#usize :=
  scheduledBlocks _ _ (Or.inl ⟨rfl, rfl⟩)

private theorem largeRow : akita.blocks_for_key_vars 30#usize = .ok 524288#usize :=
  scheduledBlocks _ _ (Or.inr ⟨rfl, rfl⟩)

private theorem rowCount : akita.KEY_VARS.to_slice.len = 2#usize := by
  apply UScalar.eq_of_val_eq
  simp [akita.KEY_VARS, Array.to_slice, Slice.len, Array.make]

private theorem indexZero : akita.KEY_VARS.index_usize 0#usize = .ok 20#usize := by
  simp [akita.KEY_VARS, Array.index_usize, Array.make]

private theorem indexOne : akita.KEY_VARS.index_usize 1#usize = .ok 30#usize := by
  simp [akita.KEY_VARS, Array.index_usize, Array.make]

private theorem first (w : Usize) : key.schedule_index_loop.body w 0#usize =
    (if w ≤ 512#usize then .ok (.done (.Ok 0#usize)) else .ok (.cont 1#usize)) := by
  unfold key.schedule_index_loop.body
  simp only [lift, bind_ok, rowCount, show 0#usize < 2#usize by decide, ite_true, indexZero, smallRow]
  split <;> simp
  apply UScalar.eq_of_val_eq
  rw [Usize.wrapping_add_val_eq]
  simp
  exact Nat.mod_eq_of_lt (by simpa using (1#usize).hSize)

private theorem second (w : Usize) : key.schedule_index_loop.body w 1#usize =
    (if w ≤ 524288#usize then .ok (.done (.Ok 1#usize)) else .ok (.cont 2#usize)) := by
  unfold key.schedule_index_loop.body
  simp only [lift, bind_ok, rowCount, show 1#usize < 2#usize by decide, ite_true, indexOne, largeRow]
  split <;> simp
  apply UScalar.eq_of_val_eq
  rw [Usize.wrapping_add_val_eq]
  simp
  exact Nat.mod_eq_of_lt (by simpa using (2#usize).hSize)

private theorem last (w : Usize) : ∃ e, key.schedule_index_loop.body w 2#usize = .ok (.done (.Err e)) := by
  unfold key.schedule_index_loop.body
  simp only [lift, bind_ok, rowCount, lt_irrefl, ite_false]
  exact ⟨_, rfl⟩

theorem sourceKey30 {w : Usize} (run : key.key_blocks w = .ok (.Ok 524288#usize)) :
    512 < w.val ∧ w.val ≤ 524288 := by
  unfold key.key_blocks key.schedule_index key.schedule_index_loop at run
  rw [loop, first] at run
  by_cases low : w ≤ 512#usize
  · simp [low, core.result.Result.Insts.CoreOpsTry.branch, indexZero, smallRow] at run
  · simp only [ite_eq_right low, bind_ok] at run
    rw [loop, second] at run
    by_cases high : w ≤ 524288#usize
    · exact ⟨Nat.lt_of_not_ge (by simpa using low), by simpa using high⟩
    · obtain ⟨e, exhausted⟩ := last w
      simp only [ite_eq_right high, bind_ok] at run
      rw [loop, exhausted] at run
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at run

end Nightstream.Admission
