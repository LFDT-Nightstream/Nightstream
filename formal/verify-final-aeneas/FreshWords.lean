import FreshEvents

open Aeneas Aeneas.Std Result ControlFlow Error nightstream CompressionTrace
open neo_reductions.engines neo_reductions.engines.pi_ccs_joint_protocol
set_option autoImplicit false
namespace FreshReplay

def inputWords (claim : Input) := claim.c.data.val ++ claim.x.val

def familyWords (family : alloc.vec.Vec K) := (family.val.take 64).flatMap (fun x => x.value.val)

def outputWords (output : Output) := familyWords output.eval_k ++ output.eval_a.val.flatMap familyWords

private theorem extended (v out : alloc.vec.Vec F) (s : Slice F)
    (h : v.extend_from_slice neo_math.field.Fq.Insts.CoreCloneClone s = .ok out) :
    out.val = v.val ++ s.val := by
  unfold alloc.vec.Vec.extend_from_slice at h
  split at h
  · obtain ⟨copied, hc, h⟩ := returned h
    have eq := List.clone_spec (clone := neo_math.field.Fq.Insts.CoreCloneClone.clone) (l := s.val) (by intros; rfl)
    rw [hc, WP.spec_ok] at eq
    cases Result.ok.injEq.mp h
    simp [eq.1]
  · simp at h

private theorem statementLoop (params : neo_params.NeoParams) (fresh : Slice Input) (children : Slice F)
    (v out : alloc.vec.Vec F) (i : Usize)
    (h : statement_fields_loop params fresh children v i = .ok (.Ok out)) :
    out.val = v.val ++ (fresh.val.drop i.val).flatMap inputWords ++ children.val := by
  unfold statement_fields_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold statement_fields_loop.body at body
  dsimp only at body
  split at body
  next inside =>
    change i.val < fresh.val.length at inside
    obtain ⟨c, hc, body⟩ := returned body
    have idx := Slice.index_usize_spec fresh i inside
    rw [hc, WP.spec_ok] at idx
    obtain ⟨r, _, body⟩ := returned body
    cases r
    case Err e =>
      simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at body
      cases body
      cases Result.ok.injEq.mp tail
    simp [core.result.Result.Insts.CoreOpsTry.branch, neo_ajtai.types.Commitment.impl.data, Std.bind_ok, lift] at body
    obtain ⟨v1,h1,body⟩ := returned body
    obtain ⟨v2,h2,body⟩ := returned body
    cases Result.ok.injEq.mp body
    have next := sliceNextIndex fresh i inside
    have ih := statementLoop params fresh children v2 out (i.wrapping_add 1#usize) tail
    rw [ih, next, extended _ _ _ h2, extended _ _ _ h1, List.drop_eq_getElem_cons inside, ← idx]
    simp [inputWords, alloc.vec.Vec.deref, List.append_assoc]
  next outside =>
    obtain ⟨v1, h1, body⟩ := returned body
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬i.val < fresh.val.length at outside
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt outside), extended _ _ _ h1]
termination_by fresh.val.length - i.val
decreasing_by omega

theorem statement_words (params : neo_params.NeoParams) (fresh : Slice Input) (children : Slice F)
    (out : alloc.vec.Vec F) (h : statement_fields params fresh children = .ok (.Ok out)) :
    ∃ first digest, fresh.val.head? = some first ∧ neo_transcript.prior_digest_v1_2 first.x.deref = .ok digest ∧
      out.val = digest.val ++ fresh.val.flatMap inputWords ++ children.val := by
  unfold statement_fields at h
  obtain ⟨first, indexed, h⟩ := returned h
  obtain ⟨digest, hd, h⟩ := returned h
  simp only [lift, Std.bind_ok] at h
  obtain ⟨v, hv, h⟩ := returned h
  have copied := alloc.slice.Slice.to_vec_spec neo_math.field.Fq.Insts.CoreCloneClone digest.to_slice (by intros; rfl)
  rw [hv, WP.spec_ok] at copied
  have vEq : v.val = digest.val := by simpa [alloc.vec.Vec.val, Array.to_slice] using congrArg Slice.val copied.symm
  refine ⟨first,digest,?_,hd,by simpa [vEq] using statementLoop params fresh children v out 0#usize h⟩
  rw [List.head?_eq_getElem?]
  unfold Slice.index_usize at indexed
  cases z : fresh.val[0]? with
  | none => simp [z] at indexed
  | some x => simpa [z] using congrArg some (Result.ok.injEq.mp (by simpa [z] using indexed : ok x = ok first))

private theorem familyLoop (xs : Slice K) (v out : alloc.vec.Vec F) (i : Usize)
    (room : 64 ≤ xs.val.length)
    (h : append_family_loop v xs i = .ok out) :
    out.val = v.val ++ ((xs.val.take 64).drop i.val).flatMap (fun x => x.value.val) := by
  unfold append_family_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold append_family_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change i.val < neo_math.ring.D.val at guard
    rw [show neo_math.ring.D.val = 64 by simp [neo_math.ring.D]] at guard
    have inside : i.val < xs.val.length := by omega
    obtain ⟨x, index, body⟩ := returned body
    have idx := Slice.index_usize_spec xs i inside
    rw [index, WP.spec_ok] at idx
    have sz := x.value.property
    obtain ⟨a, coeff, body⟩ := returned body
    simp [neo_math.field.coefficients, Std.Array.index_usize, sz] at coeff
    subst a
    simp [Std.Array.index_usize, lift] at body
    obtain ⟨p', hp, body⟩ := returned body
    obtain ⟨p'', hp', body⟩ := returned body
    cases Result.ok.injEq.mp body
    have iNext := sliceNextIndex xs i inside
    have ih := familyLoop xs p'' out (i.wrapping_add 1#usize) room tail
    have takeBound : i.val < (xs.val.take 64).length := by simp; omega
    rw [ih, pushValue hp', pushValue hp, iNext, List.drop_eq_getElem_cons takeBound]
    simp only [List.getElem_take, ← idx, List.flatMap_cons, List.append_assoc, List.cons_append, List.nil_append]
    have xv : x.value.val = [x.value.val[0], x.value.val[1]] := by
      apply List.ext_getElem (by simp)
      intro n valid _
      have two : n < 2 := by simpa using valid
      interval_cases n <;> rfl
    exact congrArg (v.val ++ ·) (congrArg (· ++ _) xv.symm)
  next guard =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬i.val < neo_math.ring.D.val at guard
    rw [show neo_math.ring.D.val = 64 by simp [neo_math.ring.D]] at guard
    have empty : (xs.val.take 64).length ≤ i.val := (List.length_take_le ..).trans (Nat.le_of_not_gt guard)
    simp [List.drop_eq_nil_of_le empty]
termination_by 64 - i.val
decreasing_by
  have : neo_math.ring.D.val = 64 := by simp [neo_math.ring.D]
  omega

private theorem appendedFamily (v out : alloc.vec.Vec F) (family : alloc.vec.Vec K)
    (room : 64 ≤ family.val.length)
    (h : append_family v family.deref = .ok out) : out.val = v.val ++ familyWords family := by
  simpa [alloc.vec.Vec.deref, familyWords] using familyLoop family.deref v out 0#usize (by simpa [alloc.vec.Vec.deref] using room) h

private theorem matrixLoop (v out : alloc.vec.Vec F) (matrices : alloc.vec.Vec (alloc.vec.Vec K))
    (count i : Usize) (n : count.val = matrices.val.length)
    (h : append_output_loop v matrices count i = .ok (.Ok (),out)) :
    out.val = v.val ++ (matrices.val.drop i.val).flatMap familyWords := by
  unfold append_output_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold append_output_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change i.val < count.val at guard
    have inside : i.val < matrices.val.length := by omega
    obtain ⟨family, indexed, body⟩ := returned body
    have idx := alloc.vec.Vec.index_usize_spec matrices i inside
    change matrices.index_usize i = .ok family at indexed
    rw [indexed, WP.spec_ok] at idx
    split at body
    next small =>
      obtain ⟨_, _, body⟩ := returned body
      cases Result.ok.injEq.mp body
      cases Result.ok.injEq.mp tail
    next enough =>
      have room : 64 ≤ family.val.length := by simpa [neo_math.ring.D] using enough
      obtain ⟨v', app, body⟩ := returned body
      simp only [lift, Std.bind_ok] at body
      cases Result.ok.injEq.mp body
      have iNext := sliceNextIndex matrices.deref i (by simpa [alloc.vec.Vec.deref] using inside)
      have ih := matrixLoop v' out matrices count (i.wrapping_add 1#usize) n tail
      rw [ih, appendedFamily _ _ _ room app, iNext, List.drop_eq_getElem_cons inside, ← idx]
      simp [List.append_assoc]
  next guard =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬ i.val < count.val at guard
    simp [List.drop_eq_nil_of_le (show matrices.val.length ≤ i.val by omega)]
termination_by count.val - i.val
decreasing_by omega

private theorem appendedOutput (v out : alloc.vec.Vec F) (c : Output) (count : Usize)
    (h : append_output v c count = .ok (.Ok (),out)) :
    out.val = v.val ++ outputWords c := by
  unfold append_output at h
  dsimp only at h
  split at h
  next =>
    obtain ⟨_, _, h⟩ := returned h
    cases Result.ok.injEq.mp h
  next enough =>
    split at h
    next =>
      obtain ⟨_, _, h⟩ := returned h
      cases Result.ok.injEq.mp h
    next same =>
      obtain ⟨v', h1, h⟩ := returned h
      have countEq : c.eval_a.val.length = count.val := by simpa using same
      have room : 64 ≤ c.eval_k.val.length := by simpa [neo_math.ring.D] using enough
      have ih := matrixLoop v' out c.eval_a count 0#usize countEq.symm h
      simpa [appendedFamily _ _ _ room h1, outputWords, List.append_assoc] using ih

private theorem outputLoop (outputs : Slice Output) (count : Usize) (v out : alloc.vec.Vec F) (i : Usize)
    (h : output_message_fields_loop outputs count v i = .ok (.Ok out)) :
    out.val = v.val ++ (outputs.val.drop i.val).flatMap outputWords := by
  unfold output_message_fields_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold output_message_fields_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change i.val < outputs.val.length at guard
    obtain ⟨c, hc, body⟩ := returned body
    have idx := Slice.index_usize_spec outputs i guard
    rw [hc, WP.spec_ok] at idx
    obtain ⟨⟨r,v'⟩, app, body⟩ := returned body
    cases r
    case Err err =>
      simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Std.bind_ok, Bind.bind] at body
      cases body
      cases Result.ok.injEq.mp tail
    simp [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok, lift] at body
    cases body
    have iNext := sliceNextIndex outputs i guard
    have ih := outputLoop outputs count v' out (i.wrapping_add 1#usize) tail
    rw [ih, appendedOutput _ _ _ _ app, iNext, List.drop_eq_getElem_cons guard, ← idx]
    simp [List.append_assoc]
  next outside =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬i.val < outputs.val.length at outside
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt outside)]
termination_by outputs.val.length - i.val
decreasing_by omega

theorem output_words (outputs : Slice Output) (dims : pi_ccs_joint.JointDims)
    (out : alloc.vec.Vec F) (h : output_message_fields outputs dims = .ok (.Ok out)) :
    out.val = outputs.val.flatMap outputWords := by
  unfold output_message_fields at h
  simp only [lift, Std.bind_ok] at h
  simpa [alloc.vec.Vec.with_capacity] using outputLoop outputs dims.matrix_count _ out 0#usize h

end FreshReplay
