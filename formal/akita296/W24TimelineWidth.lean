import W24Offsets
import W24TimelineSponge

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24Link.Timeline

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Work.Law (Stage stage)
open Replayer

def requestSize : Op → ℕ
  | .work .. => 8
  | .challenge _ n => poolBytes (2 * n)
  | .squeeze _ _ group => group.messageBytes
  | _ => 0

private theorem charged_lt {ops : List Op} {k j : ℕ} {op : Op} (read : ops[k]? = some op)
    (charged : charge op = 1) (lt : k < j) :
    ((ops.take k).map charge).sum < ((ops.take j).map charge).sum := by
  obtain ⟨inside, eq⟩ := List.getElem?_eq_some_iff.mp read
  have split := congrArg (fun xs => (xs.map charge).sum)
    (List.take_append_drop (k + 1) (ops.take j))
  rw [List.map_append, List.sum_append, List.take_take, min_eq_left lt,
    List.take_succ_eq_append_getElem inside, eq, List.map_append, List.sum_append,
    List.map_singleton, List.sum_singleton, charged] at split
  omega

private theorem erase_sum (ops : List Op) :
    ((ops.map Op.erase).map charge).sum = (ops.map charge).sum := by
  simp [List.map_map, Function.comp_def, erase_charge]

variable {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)

include layout scripted

private theorem scheduled (i : Stage) (d : ℕ) (valid : Valid i d)
    (c : Coupling.Kind) (u : c.Bytes) (pos : c.position = stage i) :
    ∃ op, pub.ops[Work.index (stage i) + d]? = some op ∧
      charge op = 1 ∧ (payload c u d).size = requestSize op := by
  rw [← pos]
  cases c with
  | field k lo hi only =>
    obtain ⟨_, _, _, site, level, key, work, draw⟩ := FieldCoupling.operations layout scripted lo hi only
    have small : d ≤ 1 := valid.resolve_right fun extra =>
      only 1 (pos.trans extra.1)
    interval_cases d
    · exact ⟨_, work, rfl, Bytes.size_array _⟩
    · exact ⟨_, draw, rfl, Bytes.size_array _⟩
  | sparse j =>
    cases d with
    | zero => exact ⟨_, SparseCoupling.workOp layout scripted j, rfl, Bytes.size_array _⟩
    | succ g =>
      have bound : g < SparseCoupling.count j := by
        rw [Valid, ← pos] at valid
        change g + 1 ≤ 1 ∨ Work.start j = 150 ∧ g + 1 = 2 at valid
        fin_cases j <;> simp [Work.start, SparseCoupling.count] at valid ⊢ <;> omega
      rw [Nat.add_comm g 1, ← Nat.add_assoc]
      refine ⟨_, SparseCoupling.squeezeOp layout scripted j ⟨g, bound⟩, rfl, ?_⟩
      rw [Nat.add_comm 1 g, payload, dite_eq_left bound, Bytes.size_array]
      rfl

theorem size_at (y : Coupling.Y) (k : ℕ) (op : Op)
    (read : pub.ops.toList[k]? = some op) (charged : charge op = 1) :
    let n := ((pub.ops.toList.take k).map charge).sum
    n < 987 ∧ (atIndex y n).size = requestSize op := by
  have bound := charged_lt read charged (List.getElem?_eq_some_iff.mp read).choose
  rw [List.take_length, ← erase_sum pub.ops.toList, squeezeCount layout scripted] at bound
  refine ⟨bound, ?_⟩
  obtain ⟨⟨i, d⟩, ⟨valid, eq⟩, _⟩ := offset_coverage ⟨_, bound⟩
  change offset i + d = ((pub.ops.toList.take k).map charge).sum at eq
  obtain ⟨actual, found, cost, width⟩ :=
    scheduled layout scripted i d valid (Coupling.route i) (y i) (Coupling.position i)
  rw [← Array.getElem?_toList] at found
  have same := squeezeOffset layout scripted i d valid
  rw [← List.map_take, erase_sum, eq] at same
  have index : Work.index (stage i) + d = k := by
    rcases lt_trichotomy (Work.index (stage i) + d) k with lt | equal | gt
    · exact False.elim ((charged_lt found cost lt).ne same)
    · exact equal
    · exact False.elim ((charged_lt read charged gt).ne same.symm)
  rw [index, read] at found
  rw [← eq, at_offset y i d valid, Option.some.inj found]
  exact width

end ProtogaLattice.Akita.Fresh24.W24Link.Timeline

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.size_at
