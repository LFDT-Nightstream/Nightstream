import AtomFrames

open Aeneas Aeneas.Std Result compiler_delivery nightstream_fprime bounded_depth atoms CompressionTrace
open NightstreamFPrime.Export.Codec Nightstream.ReferencePackage

namespace Nightstream.AtomParser

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

theorem opened {r out : Reader} {s : State} (m : Matches r s) (h : r.open = .ok out) :
    Matches out {s with frames := []::s.frames} := by
  unfold Reader.open at h
  obtain ⟨next,update,h⟩ := returned h
  simp only [lift,bind_ok] at h
  cases Result.ok.injEq.mp h
  obtain ⟨depth,⟨room,store⟩,num,done⟩ := m
  have size := congrArg List.length store
  simp only [List.length_map,List.length_append,List.length_reverse,List.length_replicate] at size
  split at update
  next same =>
    have full : r.depth.val = r.stack.val.length := congrArg UScalar.val same
    have zero : room = 0 := by omega
    subst room
    have more := pushValue update
    have lt : r.depth.val < next.val.length := by simp [more,full]
    refine ⟨?_,⟨0,?_⟩,num,done⟩
    · rw [sliceNextIndex next.slice _ lt,depth]; rfl
    · simp only [List.replicate_zero,List.append_nil] at *
      rw [more,List.map_append,store,List.reverse_cons]
      rfl
  next spare =>
    cases Result.ok.injEq.mp update
    have ne : r.depth.val ≠ r.stack.val.length := fun e => spare (UScalar.eq_of_val_eq e)
    cases room with
    | zero => omega
    | succ room =>
      have lt : r.depth.val < r.stack.val.length := by omega
      refine ⟨?_,⟨room,?_⟩,num,done⟩
      · rw [sliceNextIndex r.stack.slice _ lt,depth]; rfl
      · rw [store, List.replicate_succ,List.reverse_cons,List.append_assoc,List.singleton_append]

theorem closed {r out : Reader} {s : State} (m : Matches r s) (empty : s.number = none)
    (h : r.close = .ok (.Ok (),out)) : Matches out (close s) := by
  unfold Reader.close at h
  split at h
  next => cases Result.ok.injEq.mp h
  next valid =>
    have pos : 0 < r.depth.val := Nat.pos_of_ne_zero (fun e => valid (UScalar.eq_of_val_eq e))
    have depth := m.depth
    obtain ⟨room,storage⟩ := m.storage
    cases frames : s.frames with
    | nil => simp [frames] at depth; omega
    | cons head tail =>
      rw [frames,List.length_cons] at depth
      simp only [frames,List.reverse_cons,List.append_assoc,List.singleton_append] at storage
      simp only [lift,bind_ok] at h
      obtain ⟨⟨entry,back⟩,indexed,h⟩ := returned h
      have idx : (r.depth.wrapping_sub 1#usize).val = tail.length := by rw [before pos,depth]; omega
      have obs := top idx storage indexed
      have val : value (.List entry) = .array head := by
        rw [value, List.attach_map_val, ←obs.read]; rfl
      have low : Matches {r with stack := back (alloc.vec.Vec.new _),depth := r.depth.wrapping_sub 1#usize}
          {s with frames := tail} := by
        refine ⟨idx,⟨room+1,?_⟩,m.number,m.done⟩
        rw [obs.replace,List.replicate_succ]; rfl
      simp only [core.mem.swap] at h
      split at h
      next =>
        obtain ⟨⟨res,t⟩,ok,h⟩ := returned h
        cases res with
        | Err e => simp at h
        | Ok u =>
          cases u
          simp at h
          subst out
          simp only [close,frames]
          rw [←val]
          exact appended low empty _ ok
      next root =>
        have z : (r.depth.wrapping_sub 1#usize).val = 0 := by simpa using root
        have nil : tail = [] := List.length_eq_zero_iff.mp (idx.symm.trans z)
        split at h
        next =>
          cases Result.ok.injEq.mp h
          simp only [close,frames,nil,emit]
          exact ⟨by simpa [nil] using idx,by simpa [nil] using low.storage,m.number.trans empty,congrArg some val⟩
        next => cases Result.ok.injEq.mp h

end Nightstream.AtomParser
