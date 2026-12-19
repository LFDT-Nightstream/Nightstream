import tests.Meta.AxiomAudit

/-!
# Claims theorem and premise audit command

Checks proved claims against their source theorems. The OpenCompiler, OpenCost and OpenSecurity modules contain
proposition definitions only. Their names are recorded separately from proved claims.
The generated premise list fails closed: it records every proposition binder, recurses into
local structure and product/subtype proof fields, and emits `label.*` for any remaining type
that can hold a proof.

Adapted from SuperNeo's `tests/PremiseAudit.lean` at
`5fd5f2aea4dc7a24ee79cac5895c6b9a4e126c3b`.
-/

register_option premiseCensus.write : Bool := {
  defValue := false
  descr := "write the premise list in place of a comparison with it"
}

namespace ProtogaLattice.Tests.PremiseCensus

open Lean Meta Elab Command

private def akitaName (name : Name) : Bool :=
  (`NightstreamFPrime).isPrefixOf name || (`ProtogaLattice.Akita.Fresh24).isPrefixOf name ||
    (`ProtogaLattice.Akita.K30).isPrefixOf name || (`ProtogaLattice.Akita.K30Challenges).isPrefixOf name ||
    (`ProtogaLattice.Exec.IVC.Lane.RecursiveFold).isPrefixOf name

private def isLibraryRecord (env : Environment) (record : Name) : Bool :=
  isStructure env record &&
    (env.getModuleIdxFor? record).any fun index =>
      env.header.moduleNames[index.toNat]!.getRoot == `ProtogaLattice || akitaName record

/-- The constant at the head of a hypothesis, under its leading quantifiers. -/
partial def headOf (type : Expr) : String :=
  match type.consumeMData with
  | .forallE _ _ body _ => headOf body
  | .letE _ _ value body _ => headOf (body.instantiate1 value)
  | other => match other.getAppFn with
    | .const name _ => name.toString
    | _ => "_"

/-- Toolchain and Mathlib mathematical objects whose internal proofs define the object. -/
def domains : List Name := [`Fin, `Vector, `String, `Real, `NNReal, `ENNReal, `Rat, `Polynomial, `AddMonoidAlgebra, `Finsupp, `Finset,
  `Quot, `Fintype, `Field, `CommRing, `Algebra, `Module, `Module.Basis, `RingHom, `LinearMap, `Equiv,
  `ZMod, `PMF, `SPMF, `ProbabilityTheory.Measure, `MeasureTheory.Measure, `OracleSpec, `OracleComp]

/-- Toolchain structures inspected field by field, matching package structures. -/
def products : List Name := [``Prod, ``PProd, ``MProd, ``Sigma, ``PSigma, ``Subtype, ``PLift]

/-- `type` unfolded past abbreviations and transparent definitions outside `domains`. -/
partial def expose (type : Expr) : MetaM Expr := do
  let type ← whnfCore type
  if type.getAppFn.constName?.any domains.contains then return type
  match ← unfoldDefinition? type with
  | some next => expose next
  | none => return type

/-- A part of a variable whose type has no definition in the claim. -/
partial def isAbstract : Expr → Bool
  | .fvar _ => true
  | .app f _ => isAbstract f
  | .proj _ _ record => isAbstract record
  | .mdata _ inner => isAbstract inner
  | _ => false

mutual

partial def fieldHolds (seen : List Expr) (type : Expr) (ctor : Name) : MetaM Bool := do
  let .ctorInfo info ← getConstInfo ctor | throwError "{ctor} is not a constructor"
  let applied ← instantiateForall
    (info.type.instantiateLevelParams info.levelParams type.getAppFn.constLevels!)
    (type.getAppArgs.extract 0 info.numParams)
  forallTelescope applied fun values _ => do
    if ← values.anyM (fun value => do isProp (← inferType value)) then return true
    values.anyM fun value => do holdsProof seen (← inferType value)

/-- A value of `type` can carry a proof, or Lean cannot inspect it statically. -/
partial def holdsProof (seen : List Expr) (type : Expr) : MetaM Bool :=
  forallTelescopeReducing type fun _ result => do
    if ← isProp result then return true
    let exposed ← expose result
    if exposed.isSort || isAbstract exposed then return false
    if let some app ← matchMatcherApp? exposed then
      return ← app.alts.anyM fun alt => lambdaTelescope alt fun _ body => holdsProof seen body
    let .const name _ := exposed.getAppFn | return true
    if name == ``Decidable || name == ``DecidableEq then
      return false
    if domains.contains name then
      return ← exposed.getAppArgs.anyM fun arg => do
        if ← isType arg then holdsProof seen arg else return false
    let some (.inductInfo info) := (← getEnv).find? name | return true
    let key := mkAppN exposed.getAppFn (exposed.getAppArgs.extract 0 info.numParams)
    if seen.contains key then return false
    if seen.length > 64 then throwError "the fields of {type} do not end"
    info.ctors.anyM (fieldHolds (key :: seen) exposed)

end

/-- The head of the elements of a list, an option or an array, or the head of `type`. -/
def elementHead (type exposed : Expr) : String :=
  match exposed.getAppFnArgs with
  | (``List, #[element]) | (``Option, #[element]) | (``Array, #[element]) => headOf element
  | _ => headOf type

/-- The hypotheses that a binder of type `type` carries: the binder when its type is a
proposition, each proof field when its type is a package record, product, subtype, or function
to one, and `label.*` for any other type that can hold a proof. -/
partial def premisesOf (label : String) (type : Expr) (fuel : Nat := 16) :
    MetaM (Array (String × String)) := do
  if fuel = 0 then throwError "the fields of {label} do not end"
  forallTelescopeReducing type fun _ result => do
    let reduced ← whnfR result
    if let some found ← fieldsOf reduced then return found
    if ← isProp type then return #[(label, headOf (← whnfR type))]
    let exposed ← expose reduced
    if let some found ← fieldsOf exposed then return found
    if ← holdsProof [] exposed then return #[(s!"{label}.*", elementHead reduced exposed)]
    return #[]
where
  fieldsOf (type : Expr) : MetaM (Option (Array (String × String))) := do
    let env ← getEnv
    let .const record levels := type.getAppFn | return none
    unless isStructure env record &&
        (isLibraryRecord env record || products.contains record) do return none
    let ctor := getStructureCtor env record
    let fields := getStructureFields env record
    let applied ← instantiateForall
      (ctor.type.instantiateLevelParams ctor.levelParams levels)
      (type.getAppArgs.extract 0 ctor.numParams)
    forallTelescope applied fun values _ => do
      let mut found := #[]
      for value in values, field in fields do
        found := found ++ (← premisesOf s!"{label}.{field}" (← inferType value) (fuel - 1))
      return some found

private partial def collectPremises (space : Name) (shown : String) (type : Expr)
    (lines : Array String) : MetaM (Array String) := do
  let core ← whnfCore type
  match core with
  | .forallE name dom body bi =>
    let label := name.eraseMacroScopes.toString
    let mut next := lines
    for (fieldLabel, head) in ← premisesOf label dom do
      let head := if head.startsWith s!"{space}." then (head.drop (s!"{space}.".length)).toString else head
      next := next.push s!"{shown}\t{fieldLabel}\t{head}"
    withLocalDecl name bi dom fun fvar =>
      collectPremises space shown (body.instantiate1 fvar) next
  | .app (.app (.const ``Exists _) domain) (.lam name _ body bi) =>
    withLocalDecl name bi domain fun witness =>
      collectPremises space shown (body.instantiate1 witness) lines
  | _ =>
    if lines.isEmpty then
      return #[s!"{shown}\t-\t-"]
    return lines

def premiseLines (space : Name) (decl : Name) : MetaM (Array String) := do
  let info ← getConstInfo decl
  let shown := (decl.replacePrefix space .anonymous).toString
  collectPremises space shown info.type #[]

/-- The constant that the proof of a claim applies to its own binders, under those binders. -/
def proofHead : Expr → Option Name
  | .lam _ _ body _ => proofHead body
  | .mdata _ body => proofHead body
  | body => match body.getAppFn with
    | .const name _ => if body.getAppArgs.all (·.isBVar) then some name else none
    | _ => none

private def claimNamespace (home : Name) : Option Name := do
  let claims := `ProtogaLattice.Claims
  guard (claims.isPrefixOf home && home != claims)
  let owners : List (Name × Name) := [
    (`CCS, `CCS),
    (`Compiler, `Compiler),
    (`Compression.AkitaBytes, `AkitaBytes),
    (`Compression.AkitaCreate, `AkitaCreate),
    (`Compression.AkitaHistory, `AkitaHistory),
    (`Compression.Nightstream, `Nightstream),
    (`Compression.AkitaSmall, `AkitaSmall),
    (`Compression.History, `CompressedHistory),
    (`Compression.TerminalCubic, `TerminalCubic),
    (`Cost, `Cost),
    (`FPrime, `FPrime),
    (`Fold.Retry, `Retry),
    (`Fold, `Fold),
    (`History.BaseOpening, `HistoryBaseOpening),
    (`History.ClearFile, `ClearFile),
    (`History.FinalFork, `HistoryFinalFork),
    (`History.FoldRows, `HistoryFoldRows),
    (`History.PhysicalFold, `HistoryPhysicalFold),
    (`History.PhysicalReplay, `HistoryPhysicalReplay),
    (`History.Extraction, `HistoryExtraction),
    (`History.CheckpointLookup, `HistoryExtraction),
    (`History.Replay, `HistoryExtraction),
    (`History.TerminalRecovery, `HistoryExtraction),
    (`IVC.RecursiveUpdate, `RecursiveUpdate),
    (`IVC, `IVC),
    (`Nebula, `Nebula),
    (`Security.Deployed, `Deployed),
    (`Security.KeyOracle, `KeyOracle),
    (`Security.Open.Compiler, `OpenCompiler),
    (`Security.Open.Cost, `OpenCost),
    (`Security.Open.Security, `OpenSecurity),
    (`Security.Primitives, `PrimitiveSecurity),
    (`Security.Reductions, `Security)]
  let relative := home.replacePrefix claims .anonymous
  let (_, owner) ← owners.find? fun (folder, _) => folder.isPrefixOf relative
  return claims ++ owner

elab "#premise_census" : command => do
  let package := `ProtogaLattice
  let claims := `ProtogaLattice.Claims
  let env ← getEnv
  let openSpaces := [`ProtogaLattice.Claims.OpenCompiler, `ProtogaLattice.Claims.OpenCost,
    `ProtogaLattice.Claims.OpenSecurity]
  let mut theorems : Array Name := #[]
  let mut targets : Array Name := #[]
  let modules := env.header.moduleNames
  for (name, info) in env.constants.toList do
    let home := match env.getModuleIdxFor? name with
      | some index => modules[index.toNat]!
      | none => .anonymous
    unless claims.isPrefixOf name || claims.isPrefixOf home do
      let project := akitaName name || home.getRoot == `ProtogaLattice || home.getRoot == `PGLToMathlib || home.getRoot == `tests
      if project && home != `tests.Meta.AuditNegative then
        let result := info.type.getForallBody
        if (info matches .defnInfo _) && (result.isProp || result.getAppFn.constName? == some `Fact) then
          discard <| ProtogaLattice.Tests.AxiomAudit.check name
      continue
    unless claimNamespace home == some name.getPrefix do
      throwError "{name} is outside the public claim namespace for module {home}"
    if openSpaces.contains name.getPrefix then
      unless info matches .defnInfo _ do throwError "{name} must define an open proposition"
      let target ← liftTermElabM <| forallTelescope info.type fun _ result => pure result.isProp
      unless target do throwError "{name} must return Prop"
      discard <| ProtogaLattice.Tests.AxiomAudit.check name
      targets := targets.push name
      continue
    discard <| ProtogaLattice.Tests.AxiomAudit.check name
    match info with
    | .thmInfo value =>
      match proofHead value.value with
      | some head =>
        if claims.isPrefixOf head then
          throwError "the proof of {name} applies {head}, which is in {claims}"
        unless env.find? head matches some (.thmInfo _) do
          throwError "the proof of {name} applies {head}, which is not a theorem"
      | none => throwError "the proof of {name} is not one theorem applied to the binders of {name}"
      let proved := (Kernel.check env {} value.value).toOption.bind fun type =>
        (Kernel.isDefEq env {} type value.type).toOption
      unless proved == some true do
        throwError "the kernel does not give the proof of {name} the type of {name}"
      theorems := theorems.push name
    | _ => throwError "{name} is in {claims}, but it is not a theorem"
  if theorems.isEmpty then throwError "no theorems found under {claims}"
  theorems := theorems.qsort fun left right => Name.cmp left right == .lt
  let mut lines := #[]
  for name in theorems do
    lines := lines ++ (← liftTermElabM <| premiseLines package name)
  for (alias, decls) in (getAliasState env).toList do
    unless openSpaces.contains alias.getPrefix do continue
    let [decl] := decls | throwError "ambiguous open claim {alias}"
    let info ← getConstInfo decl
    unless info matches .defnInfo _ do throwError "{alias} must export a proposition definition"
    unless info.type.getForallBody.isProp do throwError "{alias} must return Prop"
    discard <| ProtogaLattice.Tests.AxiomAudit.check decl
    targets := targets.push alias
  targets := targets.qsort fun left right => Name.cmp left right == .lt
  let inventory := String.join (targets.toList.map fun name => s!"{name}\n")
  let openFile : System.FilePath := "artifacts/open-claims.txt"
  if premiseCensus.write.get (← getOptions) then
    IO.FS.writeFile openFile inventory
  else
    unless (← IO.FS.readFile openFile) == inventory do
      throwError "{openFile} is stale. Regenerate it with the premise census."
  logInfo m!"{targets.size} open propositions"
  let text := String.intercalate "\n" lines.toList ++ "\n"
  let file : System.FilePath := "artifacts/claims-premises.tsv"
  if premiseCensus.write.get (← getOptions) then
    IO.FS.writeFile file text
    logInfo m!"wrote {lines.size} premise lines to {file}"
  else
    let current ← try IO.FS.readFile file catch _ => pure ""
    unless current == text do
      throwError "{file} is stale. Run `lake env lean -Dweak.premiseCensus.write=true tests/Meta/PremiseCensus.lean`"
    logInfo m!"{file}: {lines.size} premise lines of {theorems.size} theorems are current"

end ProtogaLattice.Tests.PremiseCensus
