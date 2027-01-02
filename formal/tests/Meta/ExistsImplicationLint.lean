/-
Copyright 2026 The Formal Conjectures Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Provenance: adapted from `FormalConjecturesUtil/Linters/ExistsImplicationLinter.lean` of
https://github.com/google-deepmind/formal-conjectures at commit
d323179c21bb9c2b2d83795d5e54b1fd2c1be675. The pattern test and the suggested conjunction are the
source's. The source lints each elaborated term of a command; this port searches every
subexpression of a compiled statement and returns the matches, and it registers no linter.
-/
import Lean.Meta.AppBuilder
import Lean.Meta.ForEachExpr

/-!
# Implications under an existential

Finds `∃ x, P x → Q` in a statement. Any `x` that fails `P` proves it, so the intended statement is
almost always `∃ x, P x ∧ Q`. Also finds an implication among the conjuncts of the body, as in
`∃ x, (P x → Q) ∧ R x`: an `x` with `R` that fails `P` proves it without `Q`. The conjunct case is
this port's addition and is not in the source.
-/

namespace ProtogaLattice.Tests.StatementLint

open Lean Meta

/-- Rewrites `∀ (h1 : P1) (h2 : P2) …, Q` to `P1 ∧ P2 ∧ … ∧ Q`. -/
def forallToAnd (expr : Expr) : MetaM Expr :=
  forallTelescope expr fun vars final => do
    let varsAsProp ← vars.mapM inferType
    varsAsProp.foldrM (fun var currentBigAnd => mkAppM ``And #[var, currentBigAnd]) final

/-- An existential whose body is a non-dependent implication, with the suggested conjunction,
both printed in the context where the existential occurs. -/
structure ExistsImplication where
  found : String
  suggested : String

/-- `e` printed on one line. -/
def oneLine (e : Expr) : MetaM String := do
  let text := (← ppExpr e).pretty (width := 1000000)
  return " ".intercalate ((text.splitOn "\n").map (·.trimAscii.toString))

/-- `P → Q` with `P` a proposition and `Q` not depending on the proof of `P`. -/
def isImplication (e : Expr) : MetaM Bool := do
  let .forallE _ domain codomain _ := e | return false
  if codomain.hasLooseBVars then return false
  isProp domain

/-- `body` with each implication among its conjuncts rewritten to a conjunction by `forallToAnd`,
or `none` when `body` is not an implication and no conjunct of it is one. -/
partial def conjoinImplications (body : Expr) : MetaM (Option Expr) := do
  if ← isImplication body then return some (← forallToAnd body)
  let_expr And left right := body | return none
  let left' ← conjoinImplications left
  let right' ← conjoinImplications right
  if left'.isNone && right'.isNone then return none
  return some (mkApp2 (mkConst ``And) (left'.getD left) (right'.getD right))

/-- `body`, the body of a binder, is an implication whose codomain does not depend on the proof
of its domain, or a conjunction with such a conjunct. It does not test that the domain is a
proposition. -/
partial def mayHoldImplication (body : Expr) : Bool :=
  match body with
  | .forallE _ _ codomain _ => !codomain.hasLooseBVar 0
  | .app (.app (.const ``And _) left) right => mayHoldImplication left || mayHoldImplication right
  | _ => false

/-- Every subexpression of `e` of the form `∃ x, P → Q`, or `∃ x, C` with `P → Q` among the
conjuncts of `C`, where `P` is a proposition and `Q` does not depend on the proof of `P`. An
existential applied to a predicate that is not a `fun` is skipped. -/
def existsImplications (e : Expr) : MetaM (Array ExistsImplication) := do
  let matches_ ← IO.mkRef #[]
  forEachExpr e fun sub => do
    unless sub.isAppOfArity ``Exists 2 do return
    let lam := sub.getAppArgs[1]!
    let .lam _ _ target _ := lam | return
    unless mayHoldImplication target do return
    lambdaBoundedTelescope lam 1 fun vars target => do
      let some conjoined ← conjoinImplications target | return
      let correctLam ← mkLambdaFVars vars conjoined
      let suggested ← mkAppM ``Exists #[correctLam]
      let entry := { found := ← oneLine sub, suggested := ← oneLine suggested }
      matches_.modify (·.push entry)
  matches_.get

end ProtogaLattice.Tests.StatementLint
