import ProtogaLattice.Proofs.IVC.Scheme.TwoSlot
import ProtogaLattice.Spec.Parameters.TwoSlot
import tests.Meta.AxiomAudit

/-! # Two-slot norm bounds at nine and ten digits, and the fold verifier on a toy scheme -/

namespace ProtogaLattice.Tests.TwoSlotNumbers
open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Params.TwoSlot

/-- An honest run fits the digit range of `K` digits: the honest bound at the cap is at most
`(3^K − 1) / 2`. -/
def HonestRunFits (K : ℕ) : Prop :=
  (K + 1) * 128 + 128 * 64 ≤ (3 ^ K - 1) / 2

theorem honest_run_fits : HonestRunFits 9 ∧ HonestRunFits 10 :=
  ⟨fits_nine, fits_ten⟩

example : ¬ HonestRunFits 8 := by unfold HonestRunFits; decide

/-- The loosest extraction bound is the digit range plus `64` expansions. -/
def LoosestBound (K bound : ℕ) : Prop :=
  (3 ^ K - 1) / 2 + 64 * 128 = bound

theorem loosest_bound : LoosestBound 9 18033 ∧ LoosestBound 10 37716 :=
  ⟨table_nine.2.2, table_ten.2.2⟩

example : gamma 10 64 = 29524 := by decide
example : gamma 10 63 = gamma 10 64 + 128 := gamma_light 10 (by decide)
example (factor : ℕ) : refreshNode factor 10 = factor * 37716 := (nodes_ten factor factor).2

/-- With an opening relation that only weakens as its bound grows, the honest bounds at `K` digits
are inside the extraction bounds up to the cap, which is the premise of the scheme's
`finalCheck_relaxes` and `knowledgeSound`. -/
theorem bounds_inside {X : Shape} (O : Opens X) (K : ℕ) (fits : limit K cap ≤ digitRange K)
    (mono : ∀ b b' a W, b ≤ b' → O.acc b a W → O.acc b' a W) :
    ∀ d ≤ cap, ∀ a W, O.acc (limit K d) a W → O.acc (gamma K d) a W :=
  fun _ within a W h => mono _ _ a W (limit_le_gamma fits within) h

/-! ## The fold verifier on unit types at cap `2` -/

abbrev unitShape : Shape := ⟨Unit, Unit, Unit, Unit, Unit, Unit, Unit, Unit, Unit, Unit, Unit⟩

def acceptAll : Folds unitShape := ⟨fun _ _ _ _ _ => some (), fun _ _ _ _ _ => some ()⟩

def at_ (previous : CircuitKind) (light refresh : ℕ) : Running unitShape.Acc :=
  ⟨⟨previous, ⟨light, refresh⟩⟩, ⟨(), ()⟩⟩

example : verify 2 acceptAll () (at_ .light 0 0) ⟨.light, ()⟩ (.inl ()) = some (at_ .light 1 0) := by
  decide
example : verify 2 acceptAll () (at_ .light 0 0) ⟨.light, ()⟩ (.inr ()) = none := by decide
example : verify 2 acceptAll () (at_ .light 0 0) ⟨.refresh, ()⟩ (.inl ()) = none := by decide
example : verify 2 acceptAll () (at_ .light 2 0) ⟨.light, ()⟩ (.inl ()) = none := by decide
example : verify 2 acceptAll () (at_ .light 2 0) ⟨.light, ()⟩ (.inr ()) = some (at_ .refresh 0 0) := by
  decide
example : verify 2 acceptAll () (at_ .light 3 0) ⟨.light, ()⟩ (.inr ()) = none := by decide
example : verify 2 acceptAll () (at_ .refresh 0 2) ⟨.refresh, ()⟩ (.inr ()) =
    some (at_ .refresh 0 0) := by decide

end ProtogaLattice.Tests.TwoSlotNumbers

#audit_axioms ProtogaLattice.Tests.TwoSlotNumbers.honest_run_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotNumbers.loosest_bound
#audit_axioms ProtogaLattice.Tests.TwoSlotNumbers.bounds_inside
