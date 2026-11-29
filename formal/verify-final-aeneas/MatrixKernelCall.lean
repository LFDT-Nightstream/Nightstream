import TerminalPadding
import ClaimRows

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open neo_reductions.superneo_eval.factored
open NightstreamFPrime.Spec

namespace Nightstream.MatrixKernel

private abbrev Native := ClaimRows.Coord

structure Inputs (s : Statement) (c : weights.Use) (ch : weights.Challenges) (form : Array Native 64#usize)
    (terms : Slice weights.matrix.Term) (out : Native) where
  rows : FactoredRows
  powers : alloc.vec.Vec Native
  omega : Slice Native
  blockWeights : alloc.vec.Vec Native
  laneWeights : Array Native 64#usize
  slots : alloc.vec.Vec Native
  rowWeights : weights.RowWeights
  readRows : weights.matrix.factored s.rows = .ok (.Ok rows)
  readPowers : weights.omega_powers s ch.omega = .ok powers
  matrixPowers : omega.val = (powers.val.drop 19).take s.claim.eval_a.val.length ∧
    omega.val.length = s.claim.eval_a.val.length
  blockTable : weights.equality c.point.deref c.blocks = .ok blockWeights
  lanes : ring.conjugate form = .ok laneWeights
  slotTable : weights.slot_values rows.slots blockWeights.deref laneWeights = .ok slots
  termTable : weights.RowWeights.from_terms terms = .ok rowWeights
  sum : weights.matrix.weighted_sum rows rowWeights omega slots.deref = .ok out

abbrev Call (s : Statement) (c : weights.Use) (ch : weights.Challenges) (form : Array Native 64#usize)
    (terms : Slice weights.matrix.Term) (out : Native) := Nonempty (Inputs s c ch form terms out)

theorem source {s c ch form terms out} (h : weights.matrix.sum_rows s c ch form terms = .ok (.Ok out)) :
    Call s c ch form terms out := by
  unfold weights.matrix.sum_rows at h
  obtain ⟨res, get, h⟩ := returned h
  cases res with
  | Err _ => simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
  | Ok fr =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    obtain ⟨v, hv, h⟩ := returned h
    simp only [TerminalPadding.kappa, lift, bind_ok] at h
    obtain ⟨tail, cut, h⟩ := returned h
    obtain ⟨sub, take, h⟩ := returned h
    simp only [FactoredRows.impl.slots, bind_ok] at h
    obtain ⟨b, hb, h⟩ := returned h
    obtain ⟨a, ha, h⟩ := returned h
    obtain ⟨x, hx, h⟩ := returned h
    obtain ⟨w, hw, h⟩ := returned h
    obtain ⟨value, computed, h⟩ := returned h
    cases core.result.Result.Ok.inj (Result.ok.injEq.mp h)
    refine ⟨⟨fr, v, sub, b, a, x, w, get, hv, ?_, hb, ha, hx, hw, computed⟩⟩
    change core.slice.index.SliceIndexRangeFromUsizeSlice.index _ _ = _ at cut
    unfold core.slice.index.SliceIndexRangeFromUsizeSlice.index at cut
    change core.slice.index.SliceIndexRangeToUsizeSlice.index _ _ = _ at take
    unfold core.slice.index.SliceIndexRangeToUsizeSlice.index at take
    split at cut
    next =>
      cases Result.ok.injEq.mp cut
      split at take
      next size =>
        cases Result.ok.injEq.mp take
        have room : 19 < Usize.size := by scalar_tac
        constructor
        · simp [Slice.getElem!_val_drop, alloc.vec.Vec.val, Nat.mod_eq_of_lt room]
        · simp [List.slice]
          simpa using size
      next => exact (fail_not_ok take).elim
    next => exact (fail_not_ok cut).elim

end Nightstream.MatrixKernel
