import Mathlib.Logic.Function.Basic
import Mathlib.Logic.Equiv.Defs
import Mathlib.Data.Finset.Sort
import Mathlib.Data.Fintype.EquivFin
import tests.Meta.AxiomAudit

/-!
# The fail-closed audit of explicit definitions

`#audit_explicit d` checks that the value of `d` is a function of its arguments that picks no
witness of an existence statement and decides no proposition by the excluded middle. It walks
the constants that the value of `d` reaches outside proofs and propositions, through every
constant of this package, and fails when one of them names a constant of `chosen` or of
`decided`. Constants of the toolchain and of the pinned dependencies are not entered, so the
audit says nothing of how they are defined: a definition that passes can still be marked
`noncomputable`, for the polynomials of Mathlib or for a definition of this package that is
marked so, and the command logs whether it is.
-/

namespace ProtogaLattice.Tests.ExplicitAudit

open Lean Meta Elab Command ProtogaLattice.Tests.AxiomAudit

/-- Constants that return a witness of an existence statement or an element of a nonempty type
without computing it. -/
def chosen : List Name :=
  [``Classical.choice, ``Classical.choose, ``Exists.choose, ``Classical.indefiniteDescription,
    ``Classical.strongIndefiniteDescription, ``Classical.epsilon, ``Nonempty.some,
    ``Classical.arbitrary, ``Classical.ofNonempty, ``Classical.inhabited_of_nonempty,
    ``Classical.inhabited_of_exists, ``Function.invFun, ``Function.surjInv,
    ``Function.partialInv, ``Equiv.ofBijective, ``Equiv.ofInjective, ``Quot.out, ``Quotient.out,
    ``Trunc.out, ``Multiset.toList, ``Finset.toList, ``Fintype.equivFin]

/-- Constants that decide a proposition by the excluded middle. -/
def decided : List Name :=
  [``Classical.propDecidable, ``Classical.dec, ``Classical.decEq, ``Classical.decPred,
    ``Classical.decRel, ``Classical.typeDecidableEq, ``Classical.typeDecidable]

/-- The constants that the term `e` names outside its proofs and its propositions. -/
def dataConstants (e : Expr) : MetaM NameSet := do
  let found ← IO.mkRef ({} : NameSet)
  Meta.forEachExpr' e fun sub => do
    if sub.hasLooseBVars then return true
    if (← isProof sub) || (← isProp sub) then return false
    if let .const c _ := sub then found.modify (·.insert c)
    return true
  found.get

/-- The constants of this package that the value of `root` reaches outside proofs and
propositions, and for each constant of `chosen` or `decided` that one of them names, the
constant that names it. -/
def walk (root : Name) : MetaM (Nat × Array (Name × Name)) := do
  let env ← getEnv
  let mut seen : NameSet := {}
  let mut todo := #[root]
  let mut found : Array (Name × Name) := #[]
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c || isAmbient env c then continue
    seen := seen.insert c
    let some info := env.find? c | continue
    if info matches .thmInfo _ then continue
    let some value := info.value? (allowOpaque := true) | continue
    for used in (← dataConstants value) do
      if chosen.contains used || decided.contains used then found := found.push (c, used)
      else todo := todo.push used
  return (seen.size, found)

/-- `#audit_explicit d` fails unless `d` is written as its full name and no constant of this
package that the value of `d` reaches outside proofs and propositions names a constant of
`chosen` or `decided`. On success it logs the number of constants walked and whether `d` is
marked `noncomputable`. -/
elab "#audit_explicit " decl:ident : command => do
  let name ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo decl
  unless decl.getId == name do
    throwError m!"{decl.getId} is not fully qualified; it resolves to {name}"
  let (walked, found) ← liftTermElabM <| walk name
  unless found.isEmpty do
    let lines := (found.qsort fun a b => Name.lt a.1 b.1).toList.map fun (c, used) =>
      s!"{c} names {used}"
    throwError m!"{name} is not explicit: {", ".intercalate lines}"
  let mark := if isNoncomputable (← getEnv) name then
    "marked noncomputable" else "compiled"
  logInfo m!"{name}: explicit, {walked} constants walked, {mark}"

end ProtogaLattice.Tests.ExplicitAudit
