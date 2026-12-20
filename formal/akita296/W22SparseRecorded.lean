import W22SparseCouplingScript
import W22NativeCheckpoints
import W22Levels
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinSlots

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.W22.Native.Sparse

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link.Work (state)

noncomputable section

variable {pub : Public} {proof : ByteArray} {messages : Array Message}

def squeezeIndex (j : Fin 7) (g : Fin (count j)) := index (start j) + 1 + g.val

private theorem first (j : Fin 7) (g : Fin (count j)) :
    squeezeOf j g ((skeleton (layout22 0 0)).zipIdx.take (squeezeIndex j g)) = none := by
  fin_cases j <;> fin_cases g <;> decide +kernel

variable (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof messages).1 = none)

include layout scripted replayed in
theorem sparseDraw {j : Fin 7} {cs : Fin (count j) → List Replay.Sparse}
    (recorded : Recorded pub proof messages j cs) (g : Fin (count j)) {cut : ℕ}
    (later : squeezeIndex j g + 1 ≤ cut) :
    drawnIn (state pub proof messages cut) j g = (cs g).map (ambient (group j g)) ∧
      (cs g).length = (group j g).coordinates := by
  let i := squeezeIndex j g
  let s := state pub proof messages i
  have erased : pub.ops.toList.map Op.erase = skeleton (layout22 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have quiet : squeezeOf j g (pub.ops.zipIdx.toList.take i) = none := by
    rw [← squeezeOf_erase, take_erase erased]
    exact first j g
  have ok := runFrom_take_ok pub proof messages _ cut _
    ((replay_none_iff pub pub.ops proof messages).mp replayed)
  obtain ⟨ok', _, eq⟩ := stateBefore_le pub proof messages pub.ops later ok
  obtain ⟨stepOk, next⟩ := stateBefore_succ pub proof messages pub.ops
    (squeezeOp layout scripted j g) ok'
  have missing : s.derived.drawn.find? (fun x => x.1 == j.val && x.2.1 == g.val) = none :=
    find_drawn_none pub proof messages _ _ _ _ (by simp [channelStart]) quiet
      (replay_step_ok pub proof messages replayed (squeezeOp layout scripted j g)).1
  have push := recorded g
  dsimp only at push
  constructor
  · have seen : (stateBefore pub proof messages pub.ops (i + 1)).derived.drawn.find?
        (fun x => x.1 == j.val && x.2.1 == g.val) =
      some (j.val,g.val,(cs g).map (ambient (group j g))) := by
      dsimp only [i, squeezeIndex, s, state] at *
      rw [next, push, Array.find?_push, missing]
      simp
    unfold state drawnIn
    rw [eq, find_drawn_grows (runFrom_grows pub proof messages _ _).drawn seen]
    rfl
  · obtain ⟨drawn, result, written⟩ := step_squeeze_values pub proof messages _ _ _ _ _ stepOk
    unfold foldChallenges at result
    obtain ⟨actual, sampled, rfl⟩ := Option.map_eq_some_iff.mp result
    unfold state at push
    have same := written.symm.trans push
    have lengths := congrArg (fun a => a.back?.map (fun x => x.2.2.length)) same
    have : NeZero (group j g).degree := ⟨by fin_cases j <;> fin_cases g <;> decide⟩
    simpa [(sample_mem sampled).1] using lengths.symm

def cutAt (pub : Public) (j : Fin 7) :=
  if j.val < 6 then fusedIndex pub.layout j.val else pub.ops.size - 1

include layout scripted in
theorem cutAfter (j : Fin 7) (g : Fin (count j)) : squeezeIndex j g + 1 ≤ cutAt pub j := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout22 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have size : pub.ops.size = (skeleton (layout22 0 0)).length := by
    rw [← erased, List.length_map, Array.length_toList]
  unfold cutAt
  rw [layout, size]
  change _ ≤ if j.val < 6 then fusedIndex (layout22 0 0) j.val else
    (skeleton (layout22 0 0)).length - 1
  fin_cases j <;> fin_cases g <;> decide +kernel

variable {E Wire : Type} {p : Path E Wire}

def DrawsAt (p : Path E Wire) (folds : Fin 6 → Replayer) (last : Replayer) : Prop :=
  ∀ j : Fin 7, ∃ reply cs, p.reply (start j) = some reply ∧
    (draws j).decoded reply (samples j cs) ∧
    let s := if h : j.val < 6 then folds ⟨j.val, h⟩ else last
    drawnIn s j 0 = (cs 0).map (ambient (group j 0)) ∧ (cs 0).length = (group j 0).coordinates

include layout scripted replayed in
theorem drawsAt (complete : p.rest.length = 507)
    (decoded : ∀ j : Fin 7, ∀ reply, p.reply (start j) = some reply →
      ∃ cs, (draws j).decoded reply (samples j cs) ∧ Recorded pub proof messages j cs) :
    DrawsAt p (foldState pub proof messages) (lastState pub proof messages) := by
  intro j
  have inside : start j < p.rest.length := by rw [complete]; fin_cases j <;> decide
  have got : p.reply (start j) = some p.rest[start j].1 := by simp [Extract.Prefix.reply, inside]
  obtain ⟨cs, read, recd⟩ := decoded j _ got
  refine ⟨_, cs, got, read, ?_⟩
  have h := sparseDraw layout scripted replayed recd 0 (cutAfter layout scripted j 0)
  fin_cases j <;> exact h

end
end ProtogaLattice.Akita.W22.Native.Sparse

#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.sparseDraw
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.cutAfter
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.drawsAt
