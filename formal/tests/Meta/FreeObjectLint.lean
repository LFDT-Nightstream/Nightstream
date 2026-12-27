import tests.Meta.ExistsImplicationLint

/-!
# Hypotheses on a free object

Finds the binders of a statement that are a type, a proposition, a function or a predicate. The
statement quantifies over such an object, so a hypothesis about it is an assumption on an object
that nothing in the statement defines.
-/

namespace ProtogaLattice.Tests.StatementLint

open Lean Meta

/-- A binder that ranges over types, propositions, functions or predicates, with the instance and
propositional binders of the same statement that mention it. -/
structure FreeObject where
  binder : String
  kind : String
  type : String
  instances : Array String
  hypotheses : Array String

/-- `sort`, `proposition`, `predicate` or `function` when a value of `type` is one, reducing
with `whnfR`. A proof is none of them. -/
def freeKind (type : Expr) : MetaM (Option String) := do
  if ← isProp type then return none
  let reduced ← whnfR type
  if reduced.isProp then return some "proposition"
  if reduced.isSort then return some "sort"
  unless reduced.isForall do return none
  forallTelescopeReducing reduced fun _ result => do
    let result ← whnfR result
    return some (if result.isSort then "predicate" else "function")

/-- The free objects among the leading binders of `statement`. An instance binder constrains
another binder and is not reported as an object. -/
def freeObjects (statement : Expr) : MetaM (Array FreeObject) :=
  forallTelescope statement fun xs _ => do
    let mut found := #[]
    for x in xs do
      if (← x.fvarId!.getBinderInfo).isInstImplicit then continue
      let type ← inferType x
      let some kind ← freeKind type | continue
      let mut instances := #[]
      let mut hypotheses := #[]
      for y in xs do
        let yType ← inferType y
        unless yType.containsFVar x.fvarId! do continue
        let yDecl ← y.fvarId!.getDecl
        let shown ← oneLine yType
        if ← isProp yType then
          hypotheses := hypotheses.push
            (if yDecl.userName.hasMacroScopes then shown else yDecl.userName.toString)
        else if yDecl.binderInfo.isInstImplicit then instances := instances.push shown
      found := found.push {
        binder := (← x.fvarId!.getUserName).eraseMacroScopes.toString
        kind, type := ← oneLine type, instances, hypotheses }
    return found

end ProtogaLattice.Tests.StatementLint
