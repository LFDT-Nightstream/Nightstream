import VerifyFinal
import SourceResult

open Aeneas Aeneas.Std Result ControlFlow Error nightstream
open CompressionTrace lifecycle.bounded_depth lifecycle.bounded_depth.compression
open lifecycle.bounded_depth.compression.BoundedDepth

namespace Nightstream.FinalClaimDimensions

private abbrev Native := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize
private abbrev CE := neo_ccs.relations.CeClaim neo_ajtai.types.Commitment neo_math.field.Fq Native

def Dimensions (c : CE) : Prop := c.m_in.val = 320 ∧ c.eval_a.val.length = 4

private theorem width {w : Usize} (h : nightstream_fprime.package.v1_2.PUBLIC_WORDS = .ok w) : w.val = 320 := by
  unfold nightstream_fprime.package.v1_2.PUBLIC_WORDS nightstream_fprime.package.v1_2.PUBLIC_RING_COLUMNS
    nightstream_fprime.package.v1_2.RING_DEGREE at h
  have mul := UScalar.mul_spec (x := 5#usize) (y := 64#usize) (by scalar_tac)
  rw [h, WP.spec_ok] at mul
  simpa using mul

theorem fresh {f : Fresh} {x : Slice neo_math.field.Fq} {c : CE}
    (h : Fresh.claim f x = .ok c) : Dimensions c := by
  unfold Fresh.claim at h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  simp only [lift, bind_ok] at h
  obtain ⟨families, copied, h⟩ := returned h
  obtain ⟨w, hw, h⟩ := returned h
  cases Result.ok.injEq.mp h
  unfold alloc.slice.Slice.to_vec at copied
  obtain ⟨s, cloned, copied⟩ := returned copied
  cases Result.ok.injEq.mp copied
  have length := Slice.clone_length cloned
  exact ⟨width hw, by change s.val.length = 4; exact length.trans (by simp [Array.to_slice, Slice.length, Slice.from_val])⟩

private theorem shape {r : relation.Relation} {c : CE} (h : relation.Relation.shape r c = .ok (.Ok ())) :
    Dimensions c ∧ c.r.val.length = 28 := by
  unfold relation.Relation.shape at h
  obtain ⟨w, hw, h⟩ := returned h
  split at h
  · cases Result.ok.injEq.mp h
  rename_i matchWidth
  dsimp only at h
  split at h
  · cases Result.ok.injEq.mp h
  rename_i matchPoint
  obtain ⟨b, _, h⟩ := returned h
  cases b
  · cases Result.ok.injEq.mp h
  obtain ⟨b, sized, h⟩ := returned h
  cases b with
  | false => cases Result.ok.injEq.mp h
  | true =>
    unfold folding.claims.has_canonical_evaluations at sized
    dsimp only at sized
    split at sized
    next size =>
      have mw : c.m_in.val = w.val := by simpa using matchWidth
      refine ⟨⟨mw.trans (width hw), by simpa [relation.MATRICES] using congrArg UScalar.val size⟩, ?_⟩
      simpa [nightstream_fprime.package.v1_2.PI_CCS_V1_2_ROUND_COUNT] using matchPoint
    next => cases Result.ok.injEq.mp sized

private abbrev Slots := alloc.vec.Vec (CE × U64)

private theorem loop_slots (self : BoundedDepth) (source prev out : Slots)
    (bound : prev.val.length ≤ source.val.length) (prefixEq : prev.val = source.val.take prev.val.length)
    (known : ∀ s ∈ prev.val, (Dimensions s.1 ∧ s.1.r.val.length = 28) ∧ s.2.val ≤ 64) (h : final_slots_loop self source prev = .ok (.Ok out)) :
    out.val = source.val ∧ ∀ s ∈ out.val, (Dimensions s.1 ∧ s.1.r.val.length = 28) ∧ s.2.val ≤ 64 := by
  unfold final_slots_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold final_slots_loop.body at body
  dsimp only at body
  split at body
  next more =>
    change prev.val.length < source.val.length at more
    obtain ⟨⟨c,d⟩, indexed, body⟩ := returned body
    obtain ⟨r, _, body⟩ := returned body
    obtain ⟨tested, hr, body⟩ := returned body
    cases tested with
    | Err e =>
      obtain ⟨_, mapped, body⟩ := returned body
      unfold core.result.Result.map_err at mapped
      obtain ⟨_, _, mapped⟩ := returned mapped
      cases Result.ok.injEq.mp mapped
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, bind_ok] at body
      cases body
      cases Result.ok.injEq.mp tail
    | Ok u =>
      cases u
      simp only [core.result.Result.map_err, bind_ok, core.result.Result.Insts.CoreOpsTry.branch] at body
      split at body
      · obtain ⟨_, _, body⟩ := returned body
        cases Result.ok.injEq.mp body
        cases Result.ok.injEq.mp tail
      · rename_i within
        obtain ⟨next, push, body⟩ := returned body
        cases Result.ok.injEq.mp body
        have pushed := pushValue push
        have index := alloc.vec.Vec.index_usize_spec source prev.len more
        have access : alloc.vec.Vec.index_usize source prev.len = .ok (c,d) := indexed
        rw [access, WP.spec_ok] at index
        have count : next.val.length = prev.val.length + 1 := by simp [pushed]
        have decreasing : source.val.length - next.val.length < source.val.length - prev.val.length := by omega
        exact loop_slots self source next out (by omega) (by
          rw [count, List.take_succ_eq_append_getElem more, pushed]
          exact congrArg₂ List.append prefixEq (congrArg List.singleton index)) (by
          intro slot mem
          rw [pushed, List.mem_append] at mem
          rcases mem with prevMem | thisOne
          · exact known _ prevMem
          · obtain rfl := List.mem_singleton.mp thisOne
            exact ⟨shape hr, by simpa [LIGHT_FOLD_CAP] using Nat.le_of_not_lt within⟩) tail
  next done =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬ prev.val.length < source.val.length at done
    exact ⟨by simpa [show prev.val.length = source.val.length by omega] using prefixEq, known⟩
termination_by source.val.length - prev.val.length
decreasing_by exact decreasing

theorem slotDetails {self : BoundedDepth} {iteration : U64} {steps : Steps} {output : Slots}
    (h : final_slots self iteration steps = .ok (.Ok output)) :
    output.val = steps.slots.val ∧ ∀ s ∈ output.val, (Dimensions s.1 ∧ s.1.r.val.length = 28) ∧ s.2.val ≤ 64 := by
  unfold final_slots at h
  split at h
  · cases Result.ok.injEq.mp h
  obtain ⟨b, _, h⟩ := returned h
  cases b with
  | false => cases Result.ok.injEq.mp h
  | true =>
    obtain ⟨mode, _, h⟩ := returned h
    cases mode with
    | Err e => simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
    | Ok u =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
      exact loop_slots self steps.slots _ output (by exact Nat.zero_le _) rfl (by simp [alloc.vec.Vec.new]) h

theorem slots {self : BoundedDepth} {iteration : U64} {steps : Steps} {output : Slots}
    (h : final_slots self iteration steps = .ok (.Ok output)) :
    output.val = steps.slots.val ∧ ∀ s ∈ output.val, Dimensions s.1 ∧ s.2.val ≤ 64 := by
  obtain ⟨order, each⟩ := slotDetails h
  exact ⟨order, fun s mem => ⟨(each s mem).1.1, (each s mem).2⟩⟩

open Lean Elab Command in
run_cmd do
  let foundations := [``propext, ``Classical.choice, ``Quot.sound]
  for (thm, source) in [(``fresh, ``Fresh.claim), (``slotDetails, ``final_slots), (``slots, ``final_slots)] do
    let found ← liftCoreM <| collectAxioms thm
    let rust ← liftCoreM <| collectAxioms source
    let extra := found.toList.filter fun n => !(foundations.contains n || rust.contains n)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {thm}: {extra}"

end Nightstream.FinalClaimDimensions
