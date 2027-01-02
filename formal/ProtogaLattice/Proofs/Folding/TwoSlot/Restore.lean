import ProtogaLattice.Spec.Folding.TwoSlot.Schedule
import ProtogaLattice.Proofs.Folding.TwoSlot.Walk

/-! # Restoring the selected slot during a reverse walk and its read budget -/

namespace ProtogaLattice.Protocols.TwoSlot

variable {α : Type}

def restore (current : Slots α) (answer : CircuitKind × α) : Slots α :=
  current.replace answer.1 answer.2

theorem restore_selected (prior : Slots α) (slot : CircuitKind) (updated : α) :
    restore (prior.replace slot updated) (slot, prior.get slot) = prior := by
  cases slot <;> rfl

theorem reconstruction_budget {View : Type} (read : View → Slots α → (CircuitKind × α) × ℕ)
    (view : View) (n lightCost refreshCost : ℕ) (last : Slots α)
    (priced : ∀ s, (read view s).2 ≤
      match (read view s).1.1 with
      | .light => lightCost
      | .refresh => refreshCost) :
    (LocalWalk.scan restore read view n last).2 ≤ n * max lightCost refreshCost := by
  apply LocalWalk.time
  intro i _
  specialize priced (LocalWalk.atStep restore read view last i)
  exact priced.trans (by split <;> simp)

end ProtogaLattice.Protocols.TwoSlot
