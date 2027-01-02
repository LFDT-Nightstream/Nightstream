import ProtogaLattice.Implementation.FPrime.TwoSlot.Layout
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotCertificateRange

/-!
# The step circuits' layouts read depths below `q`

* `step_ranged`: each kind's layout (`stepLayout`) reads both depths of the input's running
  instance as the values of field elements, so they are below `q` on every assignment
  (`LaneTwoSlotIVC.StepRanged`). It is the hypothesis of
  `LaneTwoSlotIVC.certified_knowledgeSound_inRange` beside `StepSound`.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)

/-- Each kind's layout reads both depths of the input's running instance below `q`, on every
assignment and for every fold verifier. -/
theorem step_ranged (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ)) (kind : CircuitKind) :
    (stepIVC X h8 G lays words).StepRanged kind (stepLayout X h8 G lays words kind) := by
  intro z slot
  show (arrange (kindOf ((inputForms (G kind)).prev.eval (circuitEnv z)))
    ((inputForms (G kind)).depth.eval (circuitEnv z)).val
    ((inputForms (G kind)).idle.eval (circuitEnv z)).val).get slot < Q
  cases kindOf ((inputForms (G kind)).prev.eval (circuitEnv z)) <;> cases slot <;>
    exact Fin.isLt _

end ProtogaLattice.Exec.Circuit.TwoSlotStep
