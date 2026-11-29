import DeliverySource
import OutputStateModel
import SourceResult

open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open compiler_delivery compiler_delivery.nightstream_fprime bounded_depth
open Nightstream.OutputStateModel

namespace Nightstream.OutputLane

private theorem mod4 {x r : Usize} (h : (x % 4#usize : Result Usize) = Result.ok r) : r.val = x.val % 4 := by
  have v := UScalar.rem_spec x (y := 4#usize) (by decide)
  rw [h, WP.spec_ok] at v
  exact v

private theorem div4 {x r : Usize} (h : (x / 4#usize : Result Usize) = Result.ok r) : r.val = x.val / 4 := by
  obtain ⟨q, hq, v⟩ := UScalar.div_spec x (y := 4#usize) (by decide)
  rw [h] at hq
  cases Result.ok.injEq.mp hq
  exact v

private theorem weight {lane input : Usize} {raw word : U64}
    (computed : output_lane.coefficient lane input = .ok raw)
    (new : neo_math.field.Fq.new raw = .ok word) : word.val = coefficient lane.val input.val := by
  unfold output_lane.coefficient at computed
  obtain ⟨lo, modL, computed⟩ := returned computed
  obtain ⟨ci, modI, computed⟩ := returned computed
  obtain ⟨w, base, computed⟩ := returned computed
  obtain ⟨lq, lDiv, computed⟩ := returned computed
  obtain ⟨iq, iDiv, computed⟩ := returned computed
  let k := if input.val % 4 = lane.val % 4 then 2 else if input.val % 4 = (lane.val + 1) % 4 then 3 else 1
  have val : w.val = k := by
    simp only [UScalar.eq_equiv, mod4 modI, mod4 modL, lift, bind_ok] at base
    dsimp only [k]
    split at base
    next same =>
      cases Result.ok.injEq.mp base
      rw [ite_eq_left same]
      rfl
    next diff =>
      obtain ⟨r, step, base⟩ := returned base
      have loNext : (Usize.wrapping_add lo 1#usize).val = lo.val + 1 := by
        rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
        · rfl
        · have small := mod4 modL
          exact lt_of_le_of_lt (show lo.val + 1 ≤ 4 by omega) (4#usize).hSize
      have rem : r.val = (lane.val+1) % 4 := by
        rw [mod4 step, loNext, mod4 modL]
        omega
      simp only [rem] at base
      rw [ite_eq_right diff]
      split at base <;> rename_i eq <;> cases Result.ok.injEq.mp base <;> simp [eq]
  have small : k ≤ 3 := by dsimp [k]; split <;> (try split) <;> omega
  have value : raw.val = coefficient lane.val input.val := by
    simp only [UScalar.eq_equiv, div4 lDiv, div4 iDiv] at computed
    unfold coefficient
    change raw.val = k * _
    split at computed
    next same =>
      cases Result.ok.injEq.mp computed
      rw [ite_eq_left same.symm, U64.wrapping_add_val_eq, Nat.mod_eq_of_lt, val]
      · omega
      · exact lt_of_le_of_lt (show w.val + w.val ≤ 6 by omega) (6#u64).hSize
    next diff =>
      cases Result.ok.injEq.mp computed
      rw [ite_eq_right (Ne.symm diff), Nat.mul_one, val]
  have low : ¬ raw ≥ neo_math.field.Q := by
    unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q
    change ¬ raw.val ≥ 18446744073709551557
    rw [value]; unfold coefficient; change ¬ k * _ ≥ _
    split <;> omega
  simp only [neo_math.field.Fq.new, ite_eq_right low, Result.ok.injEq] at new
  exact new ▸ value

private abbrev Entries := alloc.vec.Vec (Usize × U64)

private def cellsOf (v : Entries) := v.val.map fun e => (e.1.val, e.2.val)

private def expected (first lane count : Nat) :=
  (List.range count).map fun i => (first + i, coefficient lane i)

private theorem fill (first lane width input : Usize) (buf out : Entries)
    (bound : first.val + 16 ≤ width.val) (ix : input.val ≤ 16)
    (prior : cellsOf buf = expected first.val lane.val input.val)
    (run : output_lane.output_lane_loop first lane buf input = .ok out) :
    cellsOf out = expected first.val lane.val 16 := by
  unfold output_lane.output_lane_loop loop at run
  obtain ⟨r, tick, rest⟩ := returned run
  change output_lane.output_lane_loop.body first lane buf input = .ok r at tick
  unfold output_lane.output_lane_loop.body output_lane.WIDTH at tick
  split at tick
  next inside =>
    change input.val < 16 at inside
    simp only [lift, bind_ok] at tick
    obtain ⟨c, computed, tick⟩ := returned tick
    obtain ⟨w, word, tick⟩ := returned tick
    obtain ⟨buf', push, tick⟩ := returned tick
    cases Result.ok.injEq.mp tick
    have pos : (Usize.wrapping_add first input).val = first.val + input.val := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      have := width.hSize
      omega
    have next : (Usize.wrapping_add input 1#usize).val = input.val + 1 := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      · rfl
      · exact lt_of_le_of_lt (show input.val + 1 ≤ 16 by omega) (16#usize).hSize
    apply fill first lane width _ buf' out bound (by rw [next]; omega) _ rest
    rw [next]
    simp only [cellsOf, pushValue push, expected, List.range_succ, List.map_append, List.map_singleton,
      pos, weight computed word]
    exact congrArg (· ++ [(first.val + input.val, coefficient lane.val input.val)]) prior
  next ended =>
    change ¬ input.val < 16 at ended
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp rest
    exact (show input.val = 16 by omega) ▸ prior
termination_by 16 - input.val
decreasing_by omega

theorem cells {first lane width : Usize} {out : alloc.vec.Vec (Usize × U64)}
    (run : output_lane.output_lane first lane width = .ok (.Ok out)) :
    (out.val.map (fun e => (e.1.val, e.2.val))) =
      (List.range 16).map (fun i => (first.val + i, coefficient lane.val i)) ∧
      first.val + 16 ≤ width.val := by
  unfold output_lane.output_lane output_lane.WIDTH at run
  split at run
  · cases Result.ok.injEq.mp run
  split at run
  · cases Result.ok.injEq.mp run
  rename_i room
  simp only [lift, bind_ok] at run
  split at run
  · cases Result.ok.injEq.mp run
  rename_i fits
  have sz := width.hSize
  change ¬ width.val < 16 at room
  change ¬ (width.wrapping_sub 16#usize).val < first.val at fits
  rw [Usize.wrapping_sub_val_eq, show (16#usize).val = 16 by rfl,
    show width.val + (UScalar.size .Usize - 16) = (width.val - 16) + UScalar.size .Usize by omega,
    Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)] at fits
  have covered : first.val + 16 ≤ width.val := by omega
  obtain ⟨v, loopRun, run⟩ := returned run
  cases Result.ok.injEq.mp run
  exact ⟨fill first lane width 0#usize _ out covered (by decide) (by rfl) loopRun, covered⟩

open Lean Elab Command in
run_cmd do
  let checked ← liftCoreM <| collectAxioms ``cells
  let rust ← liftCoreM <| collectAxioms ``output_lane.output_lane
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let extra := checked.toList.filter fun d => !rust.contains d && !allowed.contains d
  unless extra.isEmpty do throwError "unexpected output lane assumptions {extra}"

end Nightstream.OutputLane
