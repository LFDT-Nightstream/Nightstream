import W22FieldSchedule
import Fresh24Framing

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.W22.Native.FieldDraw

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.Framing

attribute [local irreducible] step

private theorem beforeBound (pub : Public) (proof : ByteArray) (ms : Array Message)
    (xs : List (Op × ℕ)) (s : Replayer) (h : ∀ x ∈ xs, kind x.1 ≠ .bounded) :
    framedRun pub proof ms xs s = runFrom pub proof ms xs s := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨op, i⟩ := x
    have before : kind op ≠ .bounded := h _ List.mem_cons_self
    have eq : framedStep pub proof ms i op = step pub proof ms i op := by
      cases op <;> first | exact False.elim (before rfl) | rfl
    rw [framedRun, runFrom_cons, eq]
    dsimp only [Prod.fst, Prod.snd]
    cases hr : ((step pub proof ms i op).run).run s with
    | mk res next => cases res with
      | ok _ => exact ih next (fun y hy => h y (List.mem_cons_of_mem _ hy))
      | error _ => rfl

private theorem ordinary :
    ((skeleton Registered.layout).take 1396).all (fun op => kind op != .bounded) = true := by
  decide +kernel

variable {pub : Public} (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)

include layout scripted

theorem before_payload (proof : ByteArray) (ms : Array Message) (cut : ℕ) (limit : cut ≤ 1396)
    (s : Replayer) :
    framedRun pub proof ms (pub.ops.zipIdx.toList.take cut) s =
      runFrom pub proof ms (pub.ops.zipIdx.toList.take cut) s := by
  apply beforeBound
  intro pair member
  have erased : pub.ops.toList.map Op.erase = skeleton Registered.layout :=
    script_erase (layout ▸ scripted)
  have inside : pair.1.erase ∈ (skeleton Registered.layout).take 1396 := by
    rw [← erased, ← List.map_take]
    apply List.mem_map_of_mem
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp member
    simp only [List.length_take, Array.length_toList, Array.size_zipIdx, lt_min_iff] at hi
    simp only [List.getElem_take, Array.getElem_toList, Array.getElem_zipIdx]
    have bound : i < (pub.ops.toList.take 1396).length := by
      rw [List.length_take, Array.length_toList]
      exact lt_min (hi.1.trans_le limit) hi.2
    exact List.mem_iff_getElem.mpr ⟨i, bound, by rw [List.getElem_take, Array.getElem_toList]⟩
  have h := List.all_eq_true.mp ordinary _ inside
  have same : kind pair.1.erase = kind pair.1 := by cases pair.1 <;> rfl
  simpa only [same, bne_iff_ne] using h

theorem framed {k : ℕ} (lo : 71 ≤ k) (hi : k < 507) (field : IsField k)
    (proof : ByteArray) (messages : Array Message) (s : Replayer) :
    framedRun pub proof messages (pub.ops.zipIdx.toList.take (index k + 2)) s =
      runFrom pub proof messages (pub.ops.zipIdx.toList.take (index k + 2)) s :=
  before_payload layout scripted proof messages _ (atIndex lo hi field).1 s

#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.before_payload
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.framed

end ProtogaLattice.Akita.W22.Native.FieldDraw
