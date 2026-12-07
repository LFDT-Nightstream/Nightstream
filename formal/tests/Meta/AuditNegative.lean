import tests.Meta.AxiomAudit

/-!
# What `#audit_axioms` rejects

Rejections of `#audit_axioms` (`tests/Meta/AxiomAudit.lean`), each pinned with `#guard_msgs`, and
acceptances for the toolchain and its constructor-tag generator.

The fixtures need tokens that `scripts/check.sh` bans everywhere else. Each line carrying one ends
in the marker `-- audit-negative fixture`; check.sh exempts marked lines of this file only, and fails
if any module imports this file, so nothing declared here reaches the library or another test. -/

theorem AuditNegativeShadowed.target : True := trivial

namespace ProtogaLattice.Tests.AuditNegative

/-! Acceptance. The closure of `clean` reaches `Nat.add`, whose compiled body is overridden in
`Init`; ambient overrides are not reported. -/

theorem clean : (1 : Nat) + 1 = 2 := rfl

/-- info: ProtogaLattice.Tests.AuditNegative.clean: [] -/
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.clean

/-! A short name resolves through the enclosing namespace. -/

/-- error: clean is not fully qualified; it resolves to ProtogaLattice.Tests.AuditNegative.clean. Write `#audit_axioms ProtogaLattice.Tests.AuditNegative.clean`. -/
#guard_msgs in #audit_axioms clean

/-! A full name that the enclosing namespace captures: `AuditNegativeShadowed.target` names the
root declaration above, but here it resolves to this namespace's copy. -/

theorem AuditNegativeShadowed.target : True := trivial

/-- error: AuditNegativeShadowed.target resolves here to ProtogaLattice.Tests.AuditNegative.AuditNegativeShadowed.target, a different declaration; audit it outside the namespace or `open` that captures it -/
#guard_msgs in #audit_axioms AuditNegativeShadowed.target

/-! An unfinished proof. -/

/-- warning: declaration uses `sorry` -/ -- audit-negative fixture
#guard_msgs in set_option warningAsError false in
theorem usesSorry : (1 : Nat) = 2 := sorry -- audit-negative fixture

/-- error: ProtogaLattice.Tests.AuditNegative.usesSorry depends on disallowed axioms: [sorryAx] -/ -- audit-negative fixture
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.usesSorry

/-! A locally declared axiom. -/

axiom localAxiom : (1 : Nat) = 2 -- audit-negative fixture

theorem usesLocalAxiom : (1 : Nat) = 2 := localAxiom

/-- error: ProtogaLattice.Tests.AuditNegative.usesLocalAxiom depends on disallowed axioms: [ProtogaLattice.Tests.AuditNegative.localAxiom] -/
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.usesLocalAxiom

private theorem privateAssumption : (1 : Nat) = 2 := localAxiom

/-- error: _private.tests.Meta.AuditNegative.0.ProtogaLattice.Tests.AuditNegative.privateAssumption depends on disallowed axioms: [ProtogaLattice.Tests.AuditNegative.localAxiom] -/
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.privateAssumption private_in tests.Meta.AuditNegative

/-- error: no private theorem ProtogaLattice.Tests.AuditNegative.privateAssumption in tests.Meta.AxiomAudit -/
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.privateAssumption private_in tests.Meta.AxiomAudit

def openAxiomClaim (n : Nat) : Prop := (cast (congrArg Fin usesLocalAxiom) (0 : Fin 1)).val = n

/-- error: ProtogaLattice.Tests.AuditNegative.openAxiomClaim depends on disallowed axioms: [ProtogaLattice.Tests.AuditNegative.localAxiom] -/
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.openAxiomClaim

/-! A compiled-body override two steps away: the statement mentions `wrapper`, whose body mentions
`overridden`, whose compiled code is `fastImpl` while the kernel reduces `overridden` itself. -/

def fastImpl (n : Nat) : Nat := n + 1

@[implemented_by fastImpl] def overridden (n : Nat) : Nat := n -- audit-negative fixture

def wrapper (n : Nat) : Nat := overridden n

theorem reachesOverride : wrapper 1 = 1 := rfl

/-- error: ProtogaLattice.Tests.AuditNegative.reachesOverride reaches compiled-body overrides outside the toolchain and its pinned dependencies: ProtogaLattice.Tests.AuditNegative.overridden (@[implemented_by]) -/ -- audit-negative fixture
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.reachesOverride

def openClaim (n : Nat) : Prop := wrapper n = n

/-- error: ProtogaLattice.Tests.AuditNegative.openClaim reaches compiled-body overrides outside the toolchain and its pinned dependencies: ProtogaLattice.Tests.AuditNegative.overridden (@[implemented_by]) -/ -- audit-negative fixture
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.openClaim

/-! `Lean.mkCtorIdx` also emits the tag pair for mutually recursive, parameterized types. -/

mutual
  inductive AuditTag (α : Type) where
    | leaf (a : α)
    | next (child : AuditChild α)
  inductive AuditChild (α : Type) where
    | stop
    | next (parent : AuditTag α)
end

theorem reachesGeneratedTag : (AuditTag.next (AuditChild.stop (α := Nat))).ctorIdx = 1 := rfl

/-- info: ProtogaLattice.Tests.AuditNegative.reachesGeneratedTag: [] -/
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.reachesGeneratedTag

set_option genCtorIdx false in
inductive BadTag where | left | right

unsafe def BadTag.ctorIdx._impl (_ : BadTag) : Nat := 0 -- audit-negative fixture
@[implemented_by BadTag.ctorIdx._impl] -- audit-negative fixture
def BadTag.ctorIdx (x : BadTag) : Nat := BadTag.casesOn (motive := fun _ => Nat) x 0 1

theorem wrongHelper : BadTag.right.ctorIdx = 1 := rfl

/-- error: ProtogaLattice.Tests.AuditNegative.wrongHelper reaches compiled-body overrides outside the toolchain and its pinned dependencies: ProtogaLattice.Tests.AuditNegative.BadTag.ctorIdx (@[implemented_by]) -/ -- audit-negative fixture
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.wrongHelper

set_option genCtorIdx false in
inductive BadCases where | left | right

unsafe def BadCases.ctorIdx._impl (x : BadCases) : Nat := getObjTagNat x -- audit-negative fixture
@[implemented_by BadCases.ctorIdx._impl] -- audit-negative fixture
def BadCases.ctorIdx (x : BadCases) : Nat := BadCases.casesOn (motive := fun _ => Nat) x 1 0

theorem wrongKernel : BadCases.left.ctorIdx = 1 := rfl

/-- error: ProtogaLattice.Tests.AuditNegative.wrongKernel reaches compiled-body overrides outside the toolchain and its pinned dependencies: ProtogaLattice.Tests.AuditNegative.BadCases.ctorIdx (@[implemented_by]) -/ -- audit-negative fixture
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.wrongKernel

set_option genCtorIdx false in
inductive Redirected where | left | right

@[extern "protogalattice_tag_redirect"] -- audit-negative fixture
unsafe def Redirected.ctorIdx._impl (x : Redirected) : Nat := getObjTagNat x -- audit-negative fixture
@[implemented_by Redirected.ctorIdx._impl] -- audit-negative fixture
def Redirected.ctorIdx (x : Redirected) : Nat := Redirected.casesOn (motive := fun _ => Nat) x 0 1

theorem redirectedHelper : Redirected.right.ctorIdx = 1 := rfl

/-- error: ProtogaLattice.Tests.AuditNegative.redirectedHelper reaches compiled-body overrides outside the toolchain and its pinned dependencies: ProtogaLattice.Tests.AuditNegative.Redirected.ctorIdx (@[implemented_by]) -/ -- audit-negative fixture
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.redirectedHelper

/-! The other override attribute, reached directly. -/

@[extern "protogalattice_audit_negative"] def externed (n : Nat) : Nat := n -- audit-negative fixture

theorem reachesExtern : externed 1 = 1 := rfl

/-- error: ProtogaLattice.Tests.AuditNegative.reachesExtern reaches compiled-body overrides outside the toolchain and its pinned dependencies: ProtogaLattice.Tests.AuditNegative.externed (@[extern]) -/ -- audit-negative fixture
#guard_msgs in #audit_axioms ProtogaLattice.Tests.AuditNegative.reachesExtern

end ProtogaLattice.Tests.AuditNegative
