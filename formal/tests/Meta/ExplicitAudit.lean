import Mathlib.Logic.Function.Basic
import Mathlib.Logic.Equiv.Defs
import Mathlib.Data.Finset.Sort
import Mathlib.Data.Fintype.EquivFin
import Mathlib.Data.Finsupp.Single
import tests.Meta.AxiomAudit

/-!
# The fail-closed audit of explicit definitions

`#audit_explicit d` checks that the value of `d` picks no witness of an existence statement, and
that it decides a proposition by the excluded middle only inside the definitions of
`decidedInArithmetic`.

**What is walked.** The command starts at the value of `d` and follows every constant that a value
names outside its proofs and its propositions: through this package, through Mathlib and the other
pinned dependencies, and through the toolchain, down to constructors, recursors and the constants
of `chosen` and `decided`, which it does not enter. Types and proofs are not walked.

**What is refused.** A definition fails when a constant walked

* names a constant of `chosen`, wherever that constant is defined, so a witness taken through
  `Set.Nonempty.some`, `Function.extend`, `LinearEquiv.ofBijective` or `Finite.equivFin` is found;
* names in its data a constant that the environment holds without a definition and that is not on
  the lists;
* names a constant of `decided` and is neither listed after `apart_from` nor a constant of
  `decidedInArithmetic`, so the least element of a set of naturals, which `sInf` finds by deciding
  membership classically, is found.

**What passing means.** No value in the data of `d` is the witness of an existence statement or an
element of a type known only to be nonempty: each is built from the arguments of `d` by
constructors, recursors and the arithmetic below. This does not say that `d` runs.
The three definitions of `decidedInArithmetic` build finitely supported functions, which carry the
polynomials of Mathlib, and they decide by the excluded middle whether two exponents are equal and
whether a coefficient is zero. Over a field with decidable equality those questions have a
procedure, but Mathlib does not use it, so a definition that passes can be marked `noncomputable`.
The command logs which of the three the definition reaches and whether it is marked so.
`#audit_classical_arithmetic` pins that list for a set of definitions and fails when one of its
entries is reached by none of them.

`tests/Meta/ExplicitAuditNegative.lean` pins the refusals.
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

/-- Definitions of Mathlib that name a constant of `decided` and that an explicit definition may
reach. `Finsupp.single` decides whether its value is zero and whether two indices are equal,
`Finsupp.zipWith` decides whether two indices are equal to join two supports, and
`Finsupp.onFinsetSupport` decides whether a value is zero. -/
def decidedInArithmetic : List Name :=
  [``Finsupp.onFinsetSupport, ``Finsupp.single, ``Finsupp.zipWith]

/-- A constant walked that names a constant of `chosen` or `decided`, or a constant without a
definition, with the constant of this package through which the walk reached it. -/
structure Finding where
  namer : Name
  named : Name
  via : Name
  deriving Inhabited

/-- The constants that the value of `root` reaches outside proofs and propositions, in this
package and outside it, and every finding among them. A value whose proofs cannot be told apart
is walked whole. -/
def walk (root : Name) : MetaM (Nat × Array Finding) := do
  let env ← getEnv
  let mut seen : NameSet := {}
  let mut todo : Array (Name × Name) := #[(root, root)]
  let mut found : Array Finding := #[]
  while !todo.isEmpty do
    let (c, entry) := todo.back!
    todo := todo.pop
    if seen.contains c then continue
    seen := seen.insert c
    let via := if isAmbient env c then entry else c
    let some info := env.find? c | continue
    if info matches .thmInfo _ then continue
    let some value := info.value? (allowOpaque := true) | continue
    let used ← try dataConstants value catch _ => pure value.getUsedConstantsAsSet
    for u in used do
      let undefined := (env.find? u).any (· matches .axiomInfo _)
      if chosen.contains u || decided.contains u || undefined then
        found := found.push ⟨c, u, via⟩
      else todo := todo.push (u, via)
  return (seen.size, found)

def Finding.render (env : Environment) (f : Finding) : String :=
  if isAmbient env f.namer then s!"{f.namer} names {f.named} (reached through {f.via})"
  else s!"{f.namer} names {f.named}"

def renderAll (lines : Array String) : String :=
  ", ".intercalate (lines.qsort (· < ·)).toList

/-- Whether the finding is a classical decision inside `decidedInArithmetic`. -/
def Finding.inArithmetic (f : Finding) : Bool :=
  decidedInArithmetic.contains f.namer && decided.contains f.named

def resolveFull (c : Ident) : CommandElabM Name := do
  let resolved ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo c
  unless c.getId == resolved do
    throwError m!"{c.getId} is not fully qualified; it resolves to {resolved}"
  pure resolved

/-- `#audit_explicit d` fails unless `d` is written as its full name and no constant that the
value of `d` reaches outside proofs and propositions, in this package or outside it, names a
constant of `chosen`, a constant without a definition, or a constant of `decided` from outside
`decidedInArithmetic`. `#audit_explicit d apart_from c₁ … cₙ` allows the constants `cᵢ` of this
package to name one: it fails when another constant does, when a `cᵢ` is not a full name, and
when a `cᵢ` names none. On success it logs the number of constants walked, what each `cᵢ` names,
which constants of `decidedInArithmetic` the value reaches, and whether `d` is marked
`noncomputable`. -/
syntax "#audit_explicit " ident (" apart_from " ident+)? : command

/-- The check of `#audit_explicit decl apart_from allowed`. -/
def auditExplicit (decl : Ident) (allowed : Array Ident) : CommandElabM Unit := do
  let name ← resolveFull decl
  let exempt ← allowed.toList.mapM resolveFull
  let (walked, found) ← liftTermElabM <| walk name
  let env ← getEnv
  let render (fs : Array Finding) : String := renderAll (fs.map (·.render env))
  let arithmetic := found.filter (·.inArithmetic)
  let other := found.filter (!·.inArithmetic)
  let refused := other.filter fun f => !exempt.contains f.namer
  unless refused.isEmpty do
    throwError m!"{name} is not explicit: {render refused}"
  for c in exempt do
    unless other.any (·.namer == c) do
      throwError m!"{name} does not reach a chosen constant through {c}"
  let granted := other.filter fun f => exempt.contains f.namer
  let apart := if granted.isEmpty then "" else s!" apart from: {render granted};"
  let through := renderAll <| (arithmetic.map (·.namer)).toList.eraseDups.toArray.map toString
  let decides :=
    if arithmetic.isEmpty then "" else s!" decides classically only inside {through};"
  let mark := if isNoncomputable env name then "marked noncomputable" else "compiled"
  logInfo m!"{name}: explicit,{apart}{decides} {walked} constants walked, {mark}"
elab_rules : command
  | `(#audit_explicit $decl:ident $[apart_from $allowed:ident*]?) =>
    auditExplicit decl (allowed.getD #[])

/-- `#audit_classical_arithmetic d₁ … dₙ` logs the classical decisions that the values of the
`dᵢ` reach inside `decidedInArithmetic`. It fails when a `dᵢ` is not a full name and when a
constant of `decidedInArithmetic` is reached by none of them. -/
elab "#audit_classical_arithmetic " decls:ident+ : command => do
  let names ← decls.toList.mapM resolveFull
  let mut reached : Array String := #[]
  for name in names do
    let (_, found) ← liftTermElabM <| walk name
    for f in found do
      if f.inArithmetic then reached := reached.push s!"{f.namer} names {f.named}"
  let lines := reached.toList.eraseDups.toArray
  for c in decidedInArithmetic do
    unless lines.any fun line => line.startsWith s!"{c} names " do
      throwError m!"no definition audited reaches a classical decision through {c}"
  logInfo m!"classical decisions reached: {renderAll lines}"

end ProtogaLattice.Tests.ExplicitAudit
