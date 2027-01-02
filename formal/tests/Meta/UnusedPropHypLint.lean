/-
Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Provenance: adapted from `PaperLib/Meta/Linter/UnusedPropHyp.lean` of
https://github.com/google-deepmind/formal-papers at commit
a83cc06f548cf3e81555fba2de928e8d66fbe8e5. The proof-term pruning is the source's. The module-system
keywords are removed and theorem bodies are read with `allowOpaque` for Lean 4.36, the linter returns binder positions in place of a
`Batteries.Linter` message, and arguments that a called theorem ignores are erased before the search.
-/
import Batteries.Tactic.Lint.Basic
import Lean.Meta.Match.MatcherInfo
import Lean.Meta.Transform

/-!
# Unused propositional hypotheses of a theorem

Finds the propositional binders of a theorem that occur in no other binder, not in the conclusion
and not in the kernel proof term after beta reduction and removal of dead `let`s and vacuous
single-constructor eliminators.
-/

namespace ProtogaLattice.Tests.StatementLint

open Lean Meta

private def isUnfoldableElimWrapper (env : Environment) (fnName : Name) : Bool :=
  fnName == ``Exists.elim ||
  fnName == ``Nonempty.elim ||
  match getMatcherInfoCore? env fnName with
  | some mi => mi.numAlts == 1
  | none =>
    match fnName with
    | .str pfx s =>
      if s == "casesOn" || s == "recOn" || s == "ndrec" || s == "ndrecOn" then
        match env.find? pfx with
        | some (.inductInfo ival) => ival.ctors.length == 1 && !ival.isRec
        | _ => false
      else
        false
    | _ => false

private def peelUnusedBindersPure? : List Bool → Expr → Option Expr
  | [], body => some body.headBeta
  | wantLam :: rest, e =>
    match wantLam, e.headBeta with
    | true, .lam _ _ body _ =>
      match peelUnusedBindersPure? rest body with
      | none => none
      | some inner =>
        if inner.hasLooseBVar 0 then none else some (inner.lowerLooseBVars 1 1)
    | false, .forallE _ _ body _ =>
      match peelUnusedBindersPure? rest body with
      | none => none
      | some inner =>
        if inner.hasLooseBVar 0 then none else some (inner.lowerLooseBVars 1 1)
    | _, _ => none

private def stripUnusedLamsPure? : Nat → Expr → Option Expr
  | 0, body => some body.headBeta
  | k + 1, e =>
    match e.headBeta with
    | .lam _ _ body _ =>
      match stripUnusedLamsPure? k body with
      | none => none
      | some inner =>
        if inner.hasLooseBVar 0 then none else some (inner.lowerLooseBVars 1 1)
    | _ => none

private def wrapDummyLams : Nat → Expr → Expr
  | 0, body => body
  | k + 1, body =>
    .lam .anonymous (mkConst ``True) (wrapDummyLams k (body.liftLooseBVars 0 1)) .default

private def tryCollapseRecAtAuxDepth?
    (numIdxPlusMajor nfields numExtra : Nat)
    (motivePruned minorPruned : Expr) : List Nat → Option Expr
  | [] => none
  | p :: ps =>
    let binderSpec := List.replicate numIdxPlusMajor true ++ List.replicate p false
    if (peelUnusedBindersPure? binderSpec motivePruned).isSome then
      match stripUnusedLamsPure? (nfields + p) minorPruned with
      | some cleanBody => some (wrapDummyLams (p - numExtra) cleanBody)
      | none => tryCollapseRecAtAuxDepth? numIdxPlusMajor nfields numExtra motivePruned minorPruned ps
    else
      tryCollapseRecAtAuxDepth? numIdxPlusMajor nfields numExtra motivePruned minorPruned ps

private abbrev PruneCache := Std.HashMap ExprStructEq Expr

private partial def pruneDeadLetsAndElimsAux
    (env : Environment) (defaultFuel fuel : Nat) (e : Expr) : StateM PruneCache Expr := do
  if fuel == defaultFuel then
    if let some cached := (← get)[({ val := e } : ExprStructEq)]? then
      return cached
  let res ← compute e
  if fuel == defaultFuel then
    modify fun cache ↦ cache.insert { val := e } res |>.insert { val := res } res
  return res
where
  compute (cur : Expr) : StateM PruneCache Expr := do
    if !cur.isApp then
      match cur with
      | .lam nm ty body bi =>
        return .lam nm
          (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel ty)
          (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel body) bi
      | .forallE nm ty body bi =>
        return .forallE nm
          (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel ty)
          (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel body) bi
      | .letE nm ty val body nonDep =>
        let bodyPruned ← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel body
        if !bodyPruned.hasLooseBVar 0 then
          return bodyPruned.lowerLooseBVars 1 1
        else
          return .letE nm
            (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel ty)
            (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel val)
            bodyPruned nonDep
      | .mdata d b =>
        return .mdata d (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel b)
      | .proj t i s =>
        return .proj t i (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel s)
      | _ => return cur
    else
      cur.withApp fun fn args ↦ do
        if fn.isConstOf ``Function.const && args.size >= 4 then
          let kept := args[2]!
          let rest := args.extract 4 args.size
          if rest.isEmpty then
            return ← pruneDeadLetsAndElimsAux env defaultFuel fuel kept
          else if fuel > 0 then
            return ← pruneDeadLetsAndElimsAux env defaultFuel (fuel - 1) (mkAppN kept rest)
        let fn' ← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel fn
        let args' ← args.mapM (pruneDeadLetsAndElimsAux env defaultFuel defaultFuel)
        if fn'.isLambda && !args'.isEmpty && fuel > 0 then
          return ← pruneDeadLetsAndElimsAux env defaultFuel (fuel - 1) (fn'.beta args')
        if fuel > 0 then
          if let .const fnName lvls := fn' then
            if isUnfoldableElimWrapper env fnName then
              if let some cinfo := env.find? fnName then
                if let some body := cinfo.value? (allowOpaque := true) then
                  let val := body.instantiateLevelParams cinfo.levelParams lvls
                  return ← pruneDeadLetsAndElimsAux env defaultFuel (fuel - 1) (val.beta args')
            if let some (.recInfo rval) := env.find? fnName then
              let isNonRec := match rval.all with
                | [indName] =>
                  match env.find? indName with
                  | some (.inductInfo ival) => !ival.isRec
                  | _ => false
                | _ => false
              if _h : rval.rules.length = 1 then
                if isNonRec && rval.numMotives == 1 then
                  let rule := rval.rules[0]
                  let motiveIdx := rval.numParams
                  let minorIdx := rval.numParams + 1
                  let majorIdx := rval.getMajorIdx
                  if args'.size > majorIdx && minorIdx < args'.size then
                    let numExtra := args'.size - (majorIdx + 1)
                    let motivePruned := args'[motiveIdx]!
                    let minorPruned := args'[minorIdx]!
                    let candidates := [numExtra, numExtra + 1, numExtra + 2, numExtra + 3, numExtra + 4]
                    if let some collapsed := tryCollapseRecAtAuxDepth?
                        (rval.numIndices + 1) rule.nfields numExtra motivePruned minorPruned candidates then
                      return ← pruneDeadLetsAndElimsAux env defaultFuel (fuel - 1) collapsed
        return mkAppN fn' args'

/-- Prunes dead `let` bindings, `Function.const` dummy wrappers, and vacuous
single-constructor eliminators from kernel expression `e`. -/
def pruneDeadLetsAndElims (env : Environment) (e : Expr) (unfoldFuel : Nat := 32) : Expr :=
  (pruneDeadLetsAndElimsAux env unfoldFuel unfoldFuel e).run' {}

/-- A propositional binder of a theorem that its statement and proof never use. -/
structure UnusedHyp where
  position : Nat
  label : String
  explicit : Bool

/-- The propositional binders of theorem `declName` that occur in no other binder, not in the
conclusion and not in the pruned proof term. `ignored callee` lists the argument positions that
theorem `callee` is already known not to use; an argument passed only at such a position does
not count as a use. Returns `#[]` for a declaration that is not a theorem. -/
def unusedPropHyps (declName : Name) (ignored : Name → Array Nat := fun _ => #[]) :
    MetaM (Array UnusedHyp) := do
  let env ← getEnv
  let some (.thmInfo info) := env.find? declName | return #[]
  let val := info.value
  forallTelescope info.type fun xs concl ↦ do
    let mut candidates : Array (FVarId × UnusedHyp) := #[]
    for x in xs, position in [0:xs.size] do
      let xDecl ← x.fvarId!.getDecl
      let xType ← inferType x
      unless ← isProp xType do continue
      let usedInSig ← xs.anyM fun y ↦ do
        if y == x then return false
        return (← inferType y).containsFVar x.fvarId!
      if usedInSig || concl.containsFVar x.fvarId! then continue
      let label ← if xDecl.userName.hasMacroScopes then
          pure s!"(_ : {" ".intercalate (((← ppExpr xType).pretty 1000000).splitOn "\n")})"
        else pure xDecl.userName.toString
      candidates := candidates.push
        (x.fvarId!, { position, label, explicit := xDecl.binderInfo.isExplicit })
    if candidates.isEmpty then return #[]
    let applied ← Core.betaReduce (mkAppN val xs)
    let erased ← Core.transform applied (pre := fun e ↦ do
      let .const callee _ := e.getAppFn | return .continue
      let positions := ignored callee
      if positions.isEmpty then return .continue
      let args := e.getAppArgs.mapIdx fun i arg ↦
        if positions.contains i then mkConst ``True.intro else arg
      return .continue (mkAppN e.getAppFn args))
    let pruned := pruneDeadLetsAndElims env erased
    return candidates.filterMap fun (fid, hyp) ↦
      if pruned.containsFVar fid then none else some hyp

end ProtogaLattice.Tests.StatementLint
