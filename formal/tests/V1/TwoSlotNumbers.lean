import ProtogaLattice.Proofs.IVC.Scheme.TwoSlot
import ProtogaLattice.Spec.Parameters.TwoSlot
import tests.Meta.AxiomAudit

/-! # Two-slot norm bounds at nine and ten digits, and the fold verifier on a toy scheme -/

namespace ProtogaLattice.Tests.TwoSlotNumbers
open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Params.TwoSlot

/-- An honest run fits the digit range of `9` digits and of `10`, and not of `8`: the honest bound
at the cap, `(K + 1) · 128 + 128 · 64`, against `(3^K − 1) / 2`. -/
def HonestRunFits : Prop :=
  (9 + 1) * 128 + 128 * 64 ≤ (3 ^ 9 - 1) / 2 ∧ (10 + 1) * 128 + 128 * 64 ≤ (3 ^ 10 - 1) / 2 ∧
    ¬ (8 + 1) * 128 + 128 * 64 ≤ (3 ^ 8 - 1) / 2

theorem honestRunFits : HonestRunFits :=
  ⟨fits_nine, fits_ten, by decide⟩

/-- The loosest extraction bound is the digit range plus `64` expansions: `18033` at `9` digits
and `37716` at `10`. -/
def LoosestBound : Prop :=
  (3 ^ 9 - 1) / 2 + 64 * 128 = 18033 ∧ (3 ^ 10 - 1) / 2 + 64 * 128 = 37716

theorem loosestBound : LoosestBound :=
  ⟨table_nine.2.2, table_ten.2.2⟩

/-- The Module-SIS norms of a two-slot run, with `γ(d) = (3^K − 1) / 2 + (64 − d) · 128`. A
refresh node needs `8 · 128 · γ(0)`: `18465792` at `9` digits and `38621184` at `10`. A light node
that folds a slot at depth `d` needs `6 · 128 · γ(d + 1)`, at most `6 · 128 · γ(1)`: `13751040`
and `28867584`. Every light node's norm is at most the refresh node's. These are
`TwoSlotChain.extract`'s norms at `T = 128`, `b = 2`, radix `3` and cap `64`
(`TwoSlotChain.bounds_eq_params`) and `V1TwoSlotNorms`' numbers. -/
def NodeNorms : Prop :=
  8 * 128 * ((3 ^ 9 - 1) / 2 + 64 * 128) = 18465792 ∧
    6 * 128 * ((3 ^ 9 - 1) / 2 + (64 - 1) * 128) = 13751040 ∧
    8 * 128 * ((3 ^ 10 - 1) / 2 + 64 * 128) = 38621184 ∧
    6 * 128 * ((3 ^ 10 - 1) / 2 + (64 - 1) * 128) = 28867584 ∧
    ∀ K d, 6 * 128 * ((3 ^ K - 1) / 2 + (64 - (d + 1)) * 128) ≤
      6 * 128 * ((3 ^ K - 1) / 2 + (64 - 1) * 128) ∧
      6 * 128 * ((3 ^ K - 1) / 2 + (64 - 1) * 128) ≤ 8 * 128 * ((3 ^ K - 1) / 2 + 64 * 128)

theorem nodeNorms : NodeNorms :=
  ⟨nodes_nine.1, nodes_nine.2, nodes_ten.1, nodes_ten.2,
    fun K d => ⟨lightNode_le K d, lightNode_le_refreshNode K 0⟩⟩

example : gamma 10 64 = 29524 := by decide
example : gamma 10 63 = gamma 10 64 + 128 := gamma_light 10 (by decide)
example : lightNode 9 63 = 6 * 128 * 9841 := by decide
example (d : ℕ) : lightNode 9 d ≤ 13751040 := (lightNode_le 9 d).trans_eq nodes_nine.2
example (d : ℕ) : lightNode 10 d ≤ refreshNode 10 := lightNode_le_refreshNode 10 d

/-- With an opening relation that only weakens as its bound grows, the honest bounds at `K` digits
are inside the extraction bounds up to the cap, which is the premise of the scheme's
`finalCheck_relaxes` and `knowledgeSound`. -/
theorem bounds_inside {X : Shape} (O : Opens X) (K : ℕ) (fits : limit K cap ≤ digitRange K)
    (mono : ∀ slot b b' a W, b ≤ b' → O.acc slot b a W → O.acc slot b' a W) :
    ∀ d ≤ cap, ∀ slot a W, O.acc slot (limit K d) a W → O.acc slot (gamma K d) a W :=
  fun _ within slot a W h => mono slot _ _ a W (limit_le_gamma fits within) h

/-! ## The fold verifier on unit types at cap `2` -/

abbrev unitShape : Shape := ⟨Unit, Unit, Unit, Unit, Unit, Unit, Unit, Unit, Unit, Unit, Unit⟩

def acceptAll : Folds unitShape := ⟨fun _ _ _ _ _ _ => some (), fun _ _ _ _ _ _ => some ()⟩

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

#audit_axioms ProtogaLattice.Tests.TwoSlotNumbers.honestRunFits
#audit_axioms ProtogaLattice.Tests.TwoSlotNumbers.loosestBound
#audit_axioms ProtogaLattice.Tests.TwoSlotNumbers.nodeNorms
#audit_axioms ProtogaLattice.Tests.TwoSlotNumbers.bounds_inside
