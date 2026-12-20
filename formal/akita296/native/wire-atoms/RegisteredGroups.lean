import GroupWidths
import PinnedGroups

namespace W24.NativeWire.Pinned
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24

theorem fieldGroup_messages {z rice : Nat} {plan : Array Run} {ops : Array Op} {key : Key}
    (registered : script (layout24 z rice) plan = .ok ops) {count : Nat} (atSite : Op.fields key count ∈ ops.toList)
    (p : ByteArray) {offset : Nat} (inside : offset ≤ p.size) {setup reader : Bool} {alive fail : Nat → Bool}
    {g : Group Fq} {m : Option ByteArray} (accept : receiveFieldGroup p offset count setup reader alive fail = some (g,m)) :
    Wire.fields p offset count = some g.values ∧ g.cursor = offset + 8*count ∧
      g.remaining = p.size-g.cursor ∧ m = some (p.extract offset g.cursor) := by
  have pos : decide (0 < count) = true := NativeWire.groupPositive registered atSite
  have result := acceptedChannel .base p offset count setup reader alive fail inside accept
  obtain ⟨msg,cursor,remaining,payload⟩ := result
  rw [ite_eq_right (Nat.ne_of_gt (of_decide_eq_true pos))] at payload
  exact ⟨msg,cursor,remaining,payload⟩

theorem extGroup_messages {z rice : Nat} {plan : Array Run} {ops : Array Op} {key : Key}
    (registered : script (layout24 z rice) plan = .ok ops) {count : Nat} (atSite : Op.exts key count ∈ ops.toList)
    (p : ByteArray) {offset : Nat} (inside : offset ≤ p.size) {setup reader : Bool} {alive fail : Nat → Bool}
    {g : Group Ext} {m : Option ByteArray} (accept : exchangeExtensionGroup p offset count setup reader alive fail = some (g,m)) :
    Wire.exts p offset count = some g.values ∧ g.cursor = offset + 16*count ∧
      g.remaining = p.size-g.cursor ∧ m = some (p.extract offset g.cursor) := by
  have pos : decide (0 < count) = true := NativeWire.groupPositive registered atSite
  have result := acceptedChannel .extension p offset count setup reader alive fail inside accept
  obtain ⟨msg,cursor,remaining,payload⟩ := result
  rw [ite_eq_right (Nat.ne_of_gt (of_decide_eq_true pos))] at payload
  exact ⟨msg,cursor,remaining,payload⟩

#audit_axioms W24.NativeWire.Pinned.fieldGroup_messages
#audit_axioms W24.NativeWire.Pinned.extGroup_messages
end W24.NativeWire.Pinned
