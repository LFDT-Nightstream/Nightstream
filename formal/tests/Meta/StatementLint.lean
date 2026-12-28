import tests.Meta.UnusedPropHypLint
import tests.Meta.StructurePropFieldLint
import tests.Meta.FreeObjectLint
import Lean.Elab.Command

/-!
# Statement linters and their report

`#statement_lint` runs the statement linters over the exported claims and writes one line per
finding. It reports and never fails on a finding. Run it through `scripts/statement_lint.py`, which
imports every test root first.

The exported claims are the theorems under `ProtogaLattice.Claims`, the open propositions of
`artifacts/open-claims.txt`, and the targets of `scripts/status.py` with the theorems that state
them. A dependency is a project declaration that a claim's statement reaches through types,
definition bodies and constructors, never through a proof.

`#statement_lint_decl foo` logs the findings on one declaration. `tests/Meta/StatementLintTest.lean`
pins what each linter reports and what it leaves alone.
-/

register_option statementLint.out : String := {
  defValue := ""
  descr := "file that `#statement_lint` writes its findings to, as tab-separated lines"
}

register_option statementLint.tree : Bool := {
  defValue := false
  descr := "lint every project declaration, not only the exported claims and their dependencies"
}

namespace ProtogaLattice.Tests.StatementLint

open Lean Meta Elab Command

structure Finding where
  linter : String
  decl : Name
  detail : String

def projectRoots : List Name := [`ProtogaLattice, `PGLToMathlib, `tests]

/-- Modules of planted declarations that the linters or the audits are tested against. -/
def fixtureModules : List Name :=
  [`tests.Meta.AuditNegative, `tests.Meta.ExplicitAuditNegative, `tests.Meta.StatementLintTest]

def homeOf (env : Environment) (decl : Name) : Name :=
  match env.getModuleIdxFor? decl with
  | some index => env.header.moduleNames[index.toNat]!
  | none => env.mainModule

def inProject (env : Environment) (decl : Name) : Bool :=
  projectRoots.contains (homeOf env decl).getRoot

/-- The unused propositional binders of every theorem that `roots` reach through proof terms,
where an argument that a called theorem does not use is not a use. -/
def unusedTable (roots : Array Name) : CommandElabM (NameMap (Array UnusedHyp) × Array Finding) := do
  let env ← getEnv
  let mut table : NameMap (Array UnusedHyp) := {}
  let mut failures := #[]
  let mut stack := roots.map fun root => (root, false)
  while !stack.isEmpty do
    let (decl, expanded) := stack.back!
    stack := stack.pop
    if table.contains decl then continue
    let some (.thmInfo info) := env.find? decl
      | table := table.insert decl #[]
    if expanded then
      let known := table
      let ignored := fun callee => ((known.find? callee).getD #[]).map (·.position)
      try
        table := table.insert decl (← liftTermElabM <| unusedPropHyps decl ignored)
      catch error =>
        table := table.insert decl #[]
        failures := failures.push
          { linter := "lint-failure", decl, detail := ← error.toMessageData.toString }
    else
      stack := stack.push (decl, true)
      for used in info.value.getUsedConstants do
        if !table.contains used && inProject env used &&
            (env.find? used matches some (.thmInfo _)) then
          stack := stack.push (used, false)
  return (table, failures)

def unusedFindings (table : NameMap (Array UnusedHyp)) (decl : Name) :
    CommandElabM (Array Finding) := do
  let flagged := ((table.find? decl).getD #[]).filter (·.explicit)
  if flagged.isEmpty then return #[]
  let direct ← liftTermElabM <| unusedPropHyps decl
  return flagged.map fun hyp =>
    let how := if direct.any (·.position == hyp.position) then "absent from the proof term"
      else "passed only to theorems that ignore it"
    { linter := "unused-prop-hyp", decl, detail := s!"{hyp.label}: {how}" }

/-- `e` has a subterm `∃ x, P → Q`, or `∃ x, C` with `P → Q` among the conjuncts of `C`, with `Q`
not depending on the proof of `P`. -/
def mayHoldExistsImplication (e : Expr) : Bool :=
  (e.find? fun sub =>
    sub.isAppOfArity ``Exists 2 &&
      match sub.appArg! with
      | .lam _ _ body _ => mayHoldImplication body
      | _ => false).isSome

/-- The parts of a declaration that state something: its type, and its body unless it is a proof. -/
def statementParts (info : ConstantInfo) : List Expr :=
  match info with
  | .defnInfo value => [value.type, value.value]
  | .opaqueInfo value => [value.type, value.value]
  | other => [other.type]

def existsFindings (decl : Name) : CommandElabM (Array Finding) := do
  let info ← getConstInfo decl
  let mut seen : Array String := #[]
  for part in statementParts info do
    unless mayHoldExistsImplication part do continue
    for entry in ← liftTermElabM <| existsImplications part do
      unless seen.contains entry.found do seen := seen.push entry.found
  return seen.map fun found => { linter := "exists-implication", decl, detail := found }

def structureFindings (decl : Name) : CommandElabM (Array Finding) := do
  let fields ← liftTermElabM <| structurePropFields decl
  return fields.map fun field => { linter := "structure-prop-field", decl, detail := field.toString }

/-- The binders that a claim quantifies over: those of its body when it defines a closed
proposition, and those of its type otherwise. -/
def quantifiedStatement (info : ConstantInfo) : Expr :=
  match info with
  | .defnInfo value => if value.type.isProp then value.value else value.type
  | other => other.type

def freeObjectFindings (decl : Name) : CommandElabM (Array Finding) := do
  let info ← getConstInfo decl
  let found ← liftTermElabM <| freeObjects (quantifiedStatement info)
  return found.map fun object =>
    let list := fun (items : Array String) => if items.isEmpty then "-" else "; ".intercalate items.toList
    { linter := "free-object", decl
      detail := s!"hypothesis on a free object: {object.kind} {object.binder} : {object.type} | \
        hypotheses: {list object.hypotheses} | instances: {list object.instances}" }

/-- The declaration behind each open proposition listed in `file`, keyed by declaration. -/
def openPropositions (file : System.FilePath) : CommandElabM (NameMap Name) := do
  let env ← getEnv
  let aliases := getAliasState env
  let mut found : NameMap Name := {}
  for line in (← IO.FS.lines file) do
    if line.isEmpty then continue
    let listed := line.toName
    let decl ← match aliases.find? listed with
      | some [decl] => pure decl
      | some _ => throwError "ambiguous open proposition {listed}"
      | none => pure listed
    unless env.contains decl do throwError "{file} lists {listed}, which is not a declaration"
    found := found.insert decl listed
  return found

/-- The body of a definition with its parameters quantified. -/
def closedBody (info : DefinitionVal) : Expr :=
  go info.type.getNumHeadForalls info.value
where
  go : Nat → Expr → Expr
    | arity + 1, .lam name type body binder => .forallE name type (go arity body) binder
    | _, body => body

/-- `applied` gives the proposition every parameter as a distinct variable of the theorem. -/
def atEveryParameter (applied : Expr) : Bool :=
  let args := applied.getAppArgs
  args.all (·.isBVar) && args.toList.eraseDups.length == args.size

/-- The conjuncts of `e` under its leading existentials, each with the number of existentials
above it. -/
def conjunctsUnderExists : Expr → Nat → List (Expr × Nat)
  | .app (.app (.const ``Exists _) _) (.lam _ _ body _), depth =>
    conjunctsUnderExists body (depth + 1)
  | .app (.app (.const ``And _) left) right, depth =>
    conjunctsUnderExists left depth ++ conjunctsUnderExists right depth
  | e, depth => [(e, depth)]

/-- How theorem type `type` settles an open proposition, in words: it concludes the proposition or
its negation, at every parameter or at chosen ones, it concludes one of the two as a conjunct
under leading existentials, or it is the proposition's body or the negation of that body. -/
def settles (env : Environment) (opens : NameMap Name) (type : Expr) : Option String :=
  let named (verdict : String) (applied : Expr) : Option String := do
    let listed ← applied.getAppFn.constName?.bind opens.find?
    let reach := if applied.getAppNumArgs == 0 then "" else
      if atEveryParameter applied then " at every parameter" else " at chosen parameters"
    return s!"{verdict} {listed}{reach}"
  let rec lastPremise : Expr → Option Expr
    | .forallE _ domain (.const ``False _) _ => some domain
    | .forallE _ _ body _ => lastPremise body
    | _ => none
  let conclusion := type.getForallBody
  (named "proves" conclusion).orElse fun _ =>
  (conclusion.not?.bind (named "refutes")).orElse fun _ =>
  ((lastPremise type).bind (named "refutes")).orElse fun _ =>
  ((conjunctsUnderExists conclusion 0).findSome? fun (part, depth) => do
    let (verdict, stated) := match part.not? with
      | some inner => ("refutes", inner)
      | none => ("proves", part)
    let listed ← stated.getAppFn.constName?.bind opens.find?
    let reach := if depth == 0 then "" else s!" under {depth} existentials"
    return s!"{verdict} {listed} in a conjunct{reach}").orElse fun _ =>
  opens.toList.findSome? fun (decl, listed) => do
    let .defnInfo info ← env.find? decl | none
    let body := closedBody info
    if type == body then some s!"proves the body of {listed}"
    else if type == mkNot body then some s!"refutes the body of {listed}"
    else none

def openClaimFindings (opens : NameMap Name) (decl : Name) : CommandElabM (Array Finding) := do
  let env ← getEnv
  let some (.thmInfo info) := env.find? decl | return #[]
  let some verdict := settles env opens info.type | return #[]
  let (binders, premises) ← liftTermElabM <| forallTelescope info.type fun xs _ => do
    return (xs.size, (← xs.filterM fun x => do isProp (← inferType x)).size)
  let strength := if premises == 0 then "unconditionally" else s!"under {premises} hypotheses"
  return #[{ linter := "open-claim-settled", decl
             detail := s!"{verdict}, {strength} ({binders} binders)" }]

def dependencies (env : Environment) (decl : Name) : Array Name :=
  match env.find? decl with
  | some (.defnInfo value) => value.type.getUsedConstants ++ value.value.getUsedConstants
  | some (.opaqueInfo value) => value.type.getUsedConstants ++ value.value.getUsedConstants
  | some (.inductInfo value) => value.type.getUsedConstants ++ value.ctors.toArray
  | some other => other.type.getUsedConstants
  | none => #[]

def statementClosure (env : Environment) (roots : Array Name) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut todo := roots
  while !todo.isEmpty do
    let decl := todo.back!
    todo := todo.pop
    if seen.contains decl || !inProject env decl then continue
    seen := seen.insert decl
    todo := todo ++ dependencies env decl
  return seen

def isWritten (decl : Name) : CoreM Bool :=
  return !(decl.isInternal || (← Batteries.Tactic.Lint.isAutoDecl decl))

structure Scopes where
  claims : NameSet
  claimDependencies : NameSet
  status : NameSet
  statusDependencies : NameSet

def Scopes.label (scopes : Scopes) (env : Environment) (decl : Name) : String :=
  if scopes.claims.contains decl then "claims"
  else if scopes.claimDependencies.contains decl then "claims-dep"
  else if scopes.status.contains decl then "status"
  else if scopes.statusDependencies.contains decl then "status-dep"
  else if (homeOf env decl).getRoot == `tests then "tests"
  else "library"

def scopesOf (env : Environment) (opens : NameMap Name) : Scopes := Id.run do
  let claimSpace := `ProtogaLattice.Claims
  let testSpace := `ProtogaLattice.Tests
  let written (decl : Name) : Bool :=
    decl.components.all fun | .str _ part => !part.startsWith "_" | _ => false
  let mut claims : NameSet := opens.foldl (fun set decl _ => set.insert decl) {}
  let mut targets : NameSet := {}
  for (decl, info) in env.constants.toList do
    if fixtureModules.contains (homeOf env decl) then continue
    if claimSpace.isPrefixOf decl && (info matches .thmInfo _) then claims := claims.insert decl
    if testSpace.isPrefixOf decl && written decl && (info matches .defnInfo _) &&
        info.type.getForallBody.isProp then
      targets := targets.insert decl
  let mut status := targets
  for (decl, info) in env.constants.toList do
    unless testSpace.isPrefixOf decl && written decl && (info matches .thmInfo _) do continue
    let conclusion := info.type.getForallBody
    let stated := (conclusion.not?.getD conclusion).getAppFn.constName?
    if stated.any targets.contains then status := status.insert decl
  return {
    claims, status
    claimDependencies := statementClosure env claims.toArray
    statusDependencies := statementClosure env status.toArray }

def lintDeclarations (scopes : Scopes) (opens : NameMap Name) (decls : Array Name) :
    CommandElabM (Array Finding) := do
  let env ← getEnv
  let exported (decl : Name) : Bool := scopes.claims.contains decl || scopes.status.contains decl
  let tree := statementLint.tree.get (← getOptions)
  let theorems := decls.filter fun decl =>
    (env.find? decl matches some (.thmInfo _)) && (tree ||
      scopes.claimDependencies.contains decl || scopes.statusDependencies.contains decl)
  let (table, failures) ← unusedTable theorems
  let mut findings := failures
  for decl in decls do
    unless ← liftCoreM <| isWritten decl do continue
    findings := findings ++ (← unusedFindings table decl) ++ (← existsFindings decl) ++
      (← structureFindings decl) ++ (← openClaimFindings opens decl)
    if exported decl then findings := findings ++ (← freeObjectFindings decl)
  return findings

def clean (text : String) : String :=
  " ".intercalate ((text.replace "\t" " ").splitOn "\n")

elab "#statement_lint" : command => do
  let env ← getEnv
  let options ← getOptions
  let opens ← openPropositions "artifacts/open-claims.txt"
  let scopes := scopesOf env opens
  let mut decls : Array Name := #[]
  for (decl, _) in env.constants.toList do
    unless inProject env decl && !fixtureModules.contains (homeOf env decl) do continue
    let exported := scopes.claimDependencies.contains decl || scopes.statusDependencies.contains decl
    if exported || statementLint.tree.get options || (env.find? decl matches some (.thmInfo _)) then
      decls := decls.push decl
  let mut findings ← lintDeclarations scopes opens decls
  unless statementLint.tree.get options do
    findings := findings.filter fun finding =>
      finding.linter == "open-claim-settled" || finding.linter == "lint-failure" ||
        scopes.claimDependencies.contains finding.decl ||
        scopes.statusDependencies.contains finding.decl
  let rows := findings.map fun finding =>
    s!"{finding.linter}\t{scopes.label env finding.decl}\t{finding.decl}\t\
      {homeOf env finding.decl}\t{clean finding.detail}"
  let rows := rows.qsort (· < ·)
  let text := "linter\tscope\tdeclaration\tmodule\tdetail\n" ++ String.join (rows.toList.map (· ++ "\n"))
  let out := statementLint.out.get options
  if out.isEmpty then logInfo text else IO.FS.writeFile out text
  let mut counts : Std.HashMap String Nat := {}
  for finding in findings do
    counts := counts.alter s!"{finding.linter}\t{scopes.label env finding.decl}" fun n =>
      some (n.getD 0 + 1)
  let summary := counts.toArray.qsort (fun a b => a.1 < b.1)
  logInfo m!"{decls.size} declarations linted, {findings.size} findings\n\
    {"\n".intercalate (summary.toList.map fun (key, n) => s!"{key}\t{n}")}"

def lintOne (decl : Name) (opens : NameMap Name) : CommandElabM Unit := do
  let (table, failures) ← unusedTable #[decl]
  let findings := failures ++ (← unusedFindings table decl) ++ (← existsFindings decl) ++
    (← structureFindings decl) ++ (← openClaimFindings opens decl) ++ (← freeObjectFindings decl)
  if findings.isEmpty then logInfo m!"{decl}: no findings"
  for finding in findings do
    logInfo m!"{finding.linter}: {clean finding.detail}"

/-- `#statement_lint_decl foo` logs every finding on `foo`, with no proposition taken as open. -/
elab "#statement_lint_decl " id:ident : command => do
  lintOne (← liftCoreM <| realizeGlobalConstNoOverloadWithInfo id) {}

/-- `#statement_lint_decl foo settling bar` logs every finding on `foo`, with `bar` as the one
open proposition. -/
elab "#statement_lint_decl " id:ident " settling " target:ident : command => do
  let target ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo target
  lintOne (← liftCoreM <| realizeGlobalConstNoOverloadWithInfo id) (({} : NameMap Name).insert target target)

end ProtogaLattice.Tests.StatementLint
