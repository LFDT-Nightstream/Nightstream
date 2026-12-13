import W24TimelineWidth
import W24TimelineCapture

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24Link.Timeline

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

theorem script_zip (pub : Public) : pub.ops.zipIdx.toList.map Prod.fst = pub.ops.toList := by
  simp

private theorem charged_index {ops : List Op} {n : ℕ} {op : Op}
    (found : (ops.filter fun x => decide (charge x = 1))[n]? = some op) :
    ∃ k, ops[k]? = some op ∧ charge op = 1 ∧ ((ops.take k).map charge).sum = n := by
  induction ops generalizing n with
  | nil => simp at found
  | cons x xs ih =>
    by_cases charged : charge x = 1
    · simp only [List.filter_cons, charged, decide_true, ite_true] at found
      cases n with
      | zero =>
        have same : x = op := Option.some.inj found
        subst op
        exact ⟨0, rfl, charged, rfl⟩
      | succ n =>
        obtain ⟨k, read, cost, count⟩ := ih (n := n) found
        exact ⟨k + 1, read, cost, by simp [-List.map_take, charged, count, Nat.add_comm]⟩
    · have free : charge x = 0 := by cases x <;> simp [charge] at charged ⊢
      simp [free] at found
      obtain ⟨k, read, cost, count⟩ := ih found
      exact ⟨k + 1, read, cost, by simp [-List.map_take, free, count]⟩

theorem recorded_width {pub : Public} {zMax rice : ℕ}
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (bs : List ByteArray)
    (sizes : bs.map ByteArray.size =
      (pub.ops.toList.filter (fun op => decide (charge op = 1))).map requestSize) :
    ∀ n b, bs[n]? = some b → n < 987 ∧ (atIndex (Classical.arbitrary Coupling.Y) n).size = b.size := by
  intro n b read
  have width := congrArg (fun xs => xs[n]?) sizes
  simp only [List.getElem?_map, read, Option.map_some] at width
  obtain ⟨op, found, size⟩ := Option.map_eq_some_iff.mp width.symm
  obtain ⟨k, here, charged, count⟩ := charged_index found
  have bound := size_at layout scripted (Classical.arbitrary Coupling.Y) k op here charged
  dsimp only at bound
  rw [count] at bound
  exact ⟨bound.1, bound.2.trans size⟩

theorem recorded {pub : Public} {zMax rice : ℕ}
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (bs : List ByteArray)
    (sizes : bs.map ByteArray.size =
      (pub.ops.toList.filter (fun op => decide (charge op = 1))).map requestSize) :
    ∀ n b, bs[n]? = some b → atIndex (capture (fun i => bs[i]?.getD ByteArray.empty)) n = b := by
  intro n b read
  have bound := recorded_width layout scripted bs sizes n b read
  rw [capture_at _ n bound.1] <;> simp [read, bound.2]

end ProtogaLattice.Akita.Fresh24.W24Link.Timeline

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.script_zip
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.recorded_width
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.recorded
