import Mathlib.Logic.Function.Basic
import Mathlib.Data.Set.Basic
import Mathlib.Order.ConditionallyCompleteLattice.Basic
import Mathlib.Algebra.Module.Equiv.Basic
import Mathlib.SetTheory.Cardinal.NatCard
import Mathlib.Algebra.MvPolynomial.Basic
import tests.Meta.ExplicitAudit

/-!
# What `#audit_explicit` rejects

Rejections of `#audit_explicit` (`tests/Meta/ExplicitAudit.lean`), each pinned with `#guard_msgs`:
five definitions that take a witness or decide a proposition through a definition of Mathlib and
name no constant of `chosen` or `decided` themselves, and one acceptance that reaches the
arithmetic of `decidedInArithmetic`. -/

namespace ProtogaLattice.Tests.ExplicitAuditNegative

/-- An element of a set known only to be nonempty. -/
noncomputable def pickSet (s : Set ℕ) (h : s.Nonempty) : ℕ := h.some

/-- A preimage under a function, through `Function.extend`. -/
noncomputable def pickPreimage (f : ℕ → ℕ) : ℕ → ℕ := Function.extend f id fun _ => 0

/-- The inverse of a linear map known only to be bijective. -/
noncomputable def inverseOfBijective (f : (Fin 2 → ℚ) →ₗ[ℚ] (Fin 2 → ℚ))
    (h : Function.Bijective f) : (Fin 2 → ℚ) → (Fin 2 → ℚ) :=
  (LinearEquiv.ofBijective f h).symm

/-- The least natural number with a property that has no decision procedure. -/
noncomputable def least (p : ℕ → Prop) : ℕ := sInf {n | p n}

/-- An element of a finite nonempty type, through an enumeration known only to exist. -/
noncomputable def pickFinite (α : Type) [Finite α] [Nonempty α] : α :=
  (Finite.equivFin α).symm ⟨0, Nat.card_pos⟩

/-- A polynomial built from its arguments by the arithmetic of Mathlib. -/
noncomputable def sumOfVariables : MvPolynomial (Fin 2) ℚ := MvPolynomial.X 0 + MvPolynomial.X 1

end ProtogaLattice.Tests.ExplicitAuditNegative

/-- error: ProtogaLattice.Tests.ExplicitAuditNegative.pickSet is not explicit: Set.Nonempty.some names Classical.choose (reached through ProtogaLattice.Tests.ExplicitAuditNegative.pickSet) -/
#guard_msgs in #audit_explicit ProtogaLattice.Tests.ExplicitAuditNegative.pickSet
/-- error: ProtogaLattice.Tests.ExplicitAuditNegative.pickPreimage is not explicit: Function.extend names Classical.choose (reached through ProtogaLattice.Tests.ExplicitAuditNegative.pickPreimage), Function.extend names Classical.propDecidable (reached through ProtogaLattice.Tests.ExplicitAuditNegative.pickPreimage) -/
#guard_msgs in #audit_explicit ProtogaLattice.Tests.ExplicitAuditNegative.pickPreimage
/-- error: ProtogaLattice.Tests.ExplicitAuditNegative.inverseOfBijective is not explicit: LinearEquiv.ofInjective names Classical.choose (reached through ProtogaLattice.Tests.ExplicitAuditNegative.inverseOfBijective) -/
#guard_msgs in #audit_explicit ProtogaLattice.Tests.ExplicitAuditNegative.inverseOfBijective
/-- error: ProtogaLattice.Tests.ExplicitAuditNegative.least is not explicit: Nat.instInfSet names Classical.propDecidable (reached through ProtogaLattice.Tests.ExplicitAuditNegative.least) -/
#guard_msgs in #audit_explicit ProtogaLattice.Tests.ExplicitAuditNegative.least
/-- error: ProtogaLattice.Tests.ExplicitAuditNegative.pickFinite is not explicit: Finite.equivFin names Exists.choose (reached through ProtogaLattice.Tests.ExplicitAuditNegative.pickFinite), Finite.equivFin names Nonempty.some (reached through ProtogaLattice.Tests.ExplicitAuditNegative.pickFinite), Function.extend names Classical.choose (reached through ProtogaLattice.Tests.ExplicitAuditNegative.pickFinite), Function.extend names Classical.propDecidable (reached through ProtogaLattice.Tests.ExplicitAuditNegative.pickFinite) -/
#guard_msgs in #audit_explicit ProtogaLattice.Tests.ExplicitAuditNegative.pickFinite
/-- info: ProtogaLattice.Tests.ExplicitAuditNegative.sumOfVariables: explicit, decides classically only inside Finsupp.onFinsetSupport, Finsupp.single, Finsupp.zipWith; 544 constants walked, marked noncomputable -/
#guard_msgs in #audit_explicit ProtogaLattice.Tests.ExplicitAuditNegative.sumOfVariables
/-- info: classical decisions reached: Finsupp.onFinsetSupport names Classical.decEq, Finsupp.single names Classical.decEq, Finsupp.zipWith names Classical.decEq -/
#guard_msgs in #audit_classical_arithmetic ProtogaLattice.Tests.ExplicitAuditNegative.sumOfVariables
/-- error: no definition audited reaches a classical decision through Finsupp.onFinsetSupport -/
#guard_msgs in #audit_classical_arithmetic ProtogaLattice.Tests.ExplicitAuditNegative.least
