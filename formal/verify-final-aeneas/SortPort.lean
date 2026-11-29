import DeliverySource
import SourceResult

open compiler_delivery
open Aeneas Aeneas.Std Result ControlFlow
open Aeneas.Data.Coinductive Lean.Order
open CompressionTrace
open nightstream_fprime.bounded_depth.expand

namespace Nightstream.PortSort

unseal Result

private abbrev Entry := Usize × U64
private abbrev Port := Slice Entry
private abbrev State := Port × Usize

private def allowFailure : EffectWP RustEffect where
  State := Unit
  wp _ _ _ := True

private instance : allowFailure.Monotonic where
  wp_monotonic _ _ _ := trivial

private instance : allowFailure.Conjunctive where
  wp_conj _ _ _ := trivial

private theorem onReturn {α : Type} (m : Result α) (post : α → Prop) :
    DWLP allowFailure m (fun x _ => post x) () ↔ ∀ x, m = .ok x → post x := by
  cases m with
  | ret x =>
    simp only [Result.ok.injEq, forall_eq']
    exact DWLP.ret_iff (θ := allowFailure) (value := x) (Q := fun x _ => post x) (s := ())
  | div => exact ⟨fun _ _ h => by simp at h, fun _ => DWLP.div⟩
  | vis e k => exact ⟨fun _ _ h => by simp at h, fun _ => DWLP.vis (by trivial)⟩

theorem loopOfSuccess {α β : Type} (body : α → Result (ControlFlow α β))
    (inv : α → Prop) (post : β → Prop)
    (tick : ∀ s r, inv s → body s = .ok r →
      match r with
      | .cont t => inv t
      | .done t => post t)
    (s : α) (p : β) (initial : inv s) (run : loop body s = .ok p) : post p := by
  have all := loop.fixpoint_induct body
    (fun f => ∀ s, inv s → DWLP allowFailure (f s) (fun t _ => post t) ())
    (admissible_pi _ fun s => admissible_pi _ fun _ => admissible_apply
      (fun (_ : α) (m : Result β) => DWLP allowFailure m (fun t _ => post t) ())
      s (DWLP.admissible allowFailure (fun t _ => post t) ())) (by
      intro f ih s invS
      apply (onReturn ..).2
      intro out run
      obtain ⟨r, step, tail⟩ := returned run
      have next := tick s r invS step
      cases r with
      | done t => cases Result.ok.injEq.mp tail; exact next
      | cont t => exact (onReturn ..).1 (ih t next) out tail)
  exact (onReturn ..).1 (all s initial) p run

private theorem loopPerm (body : State → Result (ControlFlow State Port))
    (tick : ∀ s r, body s = .ok r →
      match r with
      | .cont t => t.1.val.Perm s.1.val
      | .done t => t.val.Perm s.1.val) (s : State) (p : Port)
    (run : loop body s = .ok p) : p.val.Perm s.1.val := by
  apply loopOfSuccess body (fun t => t.1.val.Perm s.1.val) (fun t => t.val.Perm s.1.val) _ s p (.refl _) run
  intro t r prior step
  have next := tick t r step
  cases r <;> exact next.trans prior

private theorem swapped {s out : Port} {a b : Usize}
    (run : core.slice.Slice.swap s a b = .ok out) : out.val.Perm s.val := by
  unfold core.slice.Slice.swap at run
  obtain ⟨x, readX, run⟩ := returned run
  obtain ⟨y, readY, run⟩ := returned run
  obtain ⟨mid, written, run⟩ := returned run
  have valid {c : Usize} {v : Entry} (read : s.index_usize c = .ok v) :
      c.val < s.val.length := by
    by_contra! h
    simp [Slice.index_usize, List.getElem?_eq_none h] at read
  have aOk := valid readX
  have bOk := valid readY
  have ax := Slice.index_usize_spec s a aOk
  have by' := Slice.index_usize_spec s b bOk
  have ay := Slice.update_spec s a y aOk
  rw [readX, WP.spec_ok] at ax
  rw [readY, WP.spec_ok] at by'
  rw [written, WP.spec_ok] at ay
  subst mid
  have bx := Slice.update_spec (s.set a y) b x (by simpa using bOk)
  rw [run, WP.spec_ok] at bx
  subst out x y
  simpa only [Slice.set_val_eq] using List.set_set_perm aOk bOk

private theorem sift {p out : Port} {root limit : Usize} (run : sift_down p root limit = .ok out) :
    out.val.Perm p.val := by
  apply loopPerm (fun (port,r) => sift_down_loop.body limit port r) _ (p,root) out run
  rintro ⟨port,r⟩ action step
  change sift_down_loop.body limit port r = .ok action at step
  unfold sift_down_loop.body at step
  obtain ⟨bound, _, step⟩ := returned step
  split at step
  · simp only [lift, bind_ok] at step
    obtain ⟨child, _, step⟩ := returned step
    obtain ⟨⟨parent,_⟩, _, step⟩ := returned step
    obtain ⟨⟨descendant,_⟩, _, step⟩ := returned step
    change (if parent ≥ descendant then Result.ok (ControlFlow.done port) else do
      let moved ← core.slice.Slice.swap port r child
      Result.ok (ControlFlow.cont (moved,child))) = .ok action at step
    split at step
    · cases Result.ok.injEq.mp step; exact .refl _
    · obtain ⟨next, moved, step⟩ := returned step
      cases Result.ok.injEq.mp step
      exact swapped moved
  · cases Result.ok.injEq.mp step; exact .refl _

private theorem heapify {p out : Port} {limit root : Usize}
    (run : sort_port_loop0 p limit root = .ok out) : out.val.Perm p.val := by
  apply loopPerm (fun (port,r) => sort_port_loop0.body limit port r) _ (p,root) out run
  rintro ⟨port,r⟩ action step
  change sort_port_loop0.body limit port r = .ok action at step
  unfold sort_port_loop0.body at step
  split at step
  · simp only [lift, bind_ok] at step
    obtain ⟨next, moved, step⟩ := returned step
    cases Result.ok.injEq.mp step
    exact sift moved
  · cases Result.ok.injEq.mp step; exact .refl _

private theorem drainHeap {p out : Port} {limit : Usize}
    (run : sort_port_loop1 p limit = .ok out) : out.val.Perm p.val := by
  apply loopPerm (fun (port,e) => sort_port_loop1.body port e) _ (p,limit) out run
  rintro ⟨port,r⟩ action step
  change sort_port_loop1.body port r = .ok action at step
  unfold sort_port_loop1.body at step
  split at step
  · simp only [lift, bind_ok] at step
    obtain ⟨next, moved, step⟩ := returned step
    obtain ⟨finished, sorted, step⟩ := returned step
    cases Result.ok.injEq.mp step
    exact (sift sorted).trans (swapped moved)
  · cases Result.ok.injEq.mp step; exact .refl _

theorem permutation {p out : Port} (run : sort_port p = .ok out) : out.val.Perm p.val := by
  unfold sort_port at run
  obtain ⟨root, _, run⟩ := returned run
  obtain ⟨heap, made, drained⟩ := returned run
  exact (drainHeap drained).trans (heapify made)

end Nightstream.PortSort
