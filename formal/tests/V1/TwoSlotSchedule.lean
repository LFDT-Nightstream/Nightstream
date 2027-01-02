import ProtogaLattice.Proofs.Folding.TwoSlot.Restore
import ProtogaLattice.Spec.Folding.DigitReset.Digits
import tests.Meta.AxiomAudit
import ProtogaLattice.Proofs.Folding.TwoSlot.Predecessor

/-! # Base step, alternating slots and consecutive refreshes -/

namespace ProtogaLattice.Tests.TwoSlotSchedule
open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.DigitReset

example : afterFolds 2 11 = ⟨.refresh, ⟨0, 2⟩⟩ := by decide
example : afterFolds 2 12 = ⟨.refresh, ⟨0, 0⟩⟩ := by decide
example : afterFolds 2 13 = ⟨.light, ⟨0, 1⟩⟩ := by decide

example : afterFolds 64 64 = ⟨.light, ⟨64, 0⟩⟩ := by decide +kernel
example : afterFolds 64 65 = ⟨.refresh, ⟨0, 0⟩⟩ := by decide +kernel
example : afterFolds 64 512 = ⟨.light, ⟨50, 7⟩⟩ := by decide +kernel

#guard afterFolds 64 4289 == ⟨.refresh, ⟨0, 64⟩⟩
#guard afterFolds 64 4290 == ⟨.refresh, ⟨0, 0⟩⟩
#guard afterFolds 64 4291 == ⟨.light, ⟨0, 1⟩⟩

example : LocalWalk.scan restore
    (fun (_ : Unit) (s : Slots ℕ) => if s.refresh = 2 then ((.refresh, 1), 3) else ((.light, 0), 1))
    () 2 ⟨5, 2⟩ = ([(.refresh, 1), (.light, 0)], 4) := by decide

theorem compact_predecessor {m κ : ℕ} (cm : Vec m →ₗ[R] Vec κ)
    (child : Fin 10 → Vec m) (childCm : Fin 10 → Vec κ) (parent : Vec κ)
    (openings : ∀ i, cm (child i) = childCm i) (recompose : mix radix childCm = parent) :
    cm (mix radix child) = parent :=
  LocalWalk.weighted_predecessor cm radix child childCm parent openings recompose

end ProtogaLattice.Tests.TwoSlotSchedule

#audit_axioms ProtogaLattice.Tests.TwoSlotSchedule.compact_predecessor
