import tests.AxiomAudit

/-! `#premise_census "file" "Package" "Root"` reads each declaration of the namespace
`Package.Root` and of the modules under `Package.Root`. It fails when one of them is not a theorem
`Package.Root.File.name` of the module `Package.Root.File`, when the axioms of a theorem are not
among the allowed three, when a proof is not one application of a theorem outside the namespace,
or when the kernel does not give a proof the type of its theorem. It lists every hypothesis of
each theorem and compares the list with `file`. `label.*` is a binder or a field whose type can
hold a proof that the list does not read. `scripts/check_premises.py` holds the
classification of each line (`SECURITY_MODEL.md`, section Premises), so a new hypothesis fails the
`static` phase until it has a class. -/

register_option premiseCensus.write : Bool := {
  defValue := false
  descr := "write the premise list in place of a comparison with it"
}

namespace PremiseCensus

open Lean Meta Elab Command

/-- The constant at the head of a hypothesis, under its leading quantifiers. -/
partial def headOf (type : Expr) : String :=
  match type.consumeMData with
  | .forallE _ _ body _ => headOf body
  | other => match other.getAppFn with
    | .const name _ => name.toString
    | _ => "_"

/-- The types of the toolchain and of Mathlib that are mathematical objects: the proofs that they
hold are the definition of the object. Their type arguments are read. -/
def domains : List Name := [`Fin, `String, `Real, `NNReal, `ENNReal, `Polynomial, `Finset, `Quot,
  `Fintype, `Field, `CommRing, `Algebra, `Module, `Module.Basis, `RingHom, `LinearMap]

/-- The structures of the toolchain that the list reads field by field, as a structure of this
package. -/
def products : List Name := [``Prod, ``PProd, ``MProd, ``Sigma, ``PSigma, ``Subtype, ``PLift]

/-- `type` after its definitions. -/
partial def expose (type : Expr) : MetaM Expr := do
  let type ← whnfCore type
  if type.getAppFn.constName?.any domains.contains then return type
  match ← unfoldDefinition? type with
  | some next => expose next
  | none => return type

/-- A part of a variable, whose type has no definition in the claim. -/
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
  forallTelescope applied fun values _ =>
    values.anyM fun value => do holdsProof seen (← inferType value)

/-- A value of the type `type` can hold a proof, or Lean cannot read the type. -/
partial def holdsProof (seen : List Expr) (type : Expr) : MetaM Bool :=
  forallTelescopeReducing type fun _ result => do
    if ← isProp result then return true
    let exposed ← expose result
    if exposed.isSort || isAbstract exposed then return false
    if let some app ← matchMatcherApp? exposed then
      return ← app.alts.anyM fun alt => lambdaTelescope alt fun _ body => holdsProof seen body
    let .const name _ := exposed.getAppFn | return true
    if name == ``Decidable then return false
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
proposition, each proof field when its type is a record of this package, a product, or a function
to one, and the line `label.*` when it is another type that can hold a proof. -/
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
        (DocumentCensus.inPackage env record || products.contains record) do return none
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

def premiseLines (space : Name) (decl : Name) : MetaM (Array String) := do
  let info ← getConstInfo decl
  let shown := (decl.replacePrefix space .anonymous).toString
  forallTelescope info.type fun binders result => do
    if (← whnfCore result).isForall then
      throwError "{decl} has a binder under a term that is not a binder"
    let mut lines := #[]
    for binder in binders do
      let name := (← binder.fvarId!.getUserName).eraseMacroScopes.toString
      for (label, head) in ← premisesOf name (← inferType binder) do
        let head := if head.startsWith s!"{space}." then (head.drop (s!"{space}.".length)).toString else head
        lines := lines.push s!"{shown}\t{label}\t{head}"
    if lines.isEmpty then
      lines := lines.push s!"{shown}\t-\t-"
    return lines

/-- The constant that the proof of a claim applies to its own binders, under those binders. -/
def proofHead : Expr → Option Name
  | .lam _ _ body _ => proofHead body
  | .mdata _ body => proofHead body
  | body => match body.getAppFn with
    | .const name _ => if body.getAppArgs.all (·.isBVar) then some name else none
    | _ => none

elab "#premise_census " path:str space:str root:str : command => do
  let package := space.getString.toName
  let claims := package ++ root.getString.toName
  let env ← getEnv
  let allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let mut theorems : Array Name := #[]
  let modules := env.header.moduleNames
  for (name, info) in env.constants.toList do
    let home := match env.getModuleIdxFor? name with
      | some index => modules[index.toNat]!
      | none => .anonymous
    unless claims.isPrefixOf name || claims.isPrefixOf home do continue
    unless name.getPrefix == home && home.getPrefix == claims do
      throwError "{name} of the module {home} is not a claim `{claims}.File.name` of the module \
        `{claims}.File`"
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
      let bad := (← liftCoreM <| collectAxioms name).toList.filter (fun a => !allowed.contains a)
      unless bad.isEmpty do throwError "{name} depends on disallowed axioms: {bad}"
      theorems := theorems.push name
    | _ => throwError "{name} is in {claims}, but it is not a theorem"
  theorems := theorems.qsort fun left right => Name.cmp left right == .lt
  let mut lines := #[]
  for name in theorems do
    lines := lines ++ (← liftTermElabM <| premiseLines package name)
  let text := String.intercalate "\n" lines.toList ++ "\n"
  let file : System.FilePath := path.getString
  if premiseCensus.write.get (← getOptions) then
    IO.FS.writeFile file text
    logInfo m!"wrote {lines.size} premise lines to {file}"
  else if (← file.pathExists) && (← IO.FS.readFile file) == text then
    logInfo m!"{file}: {lines.size} premise lines of {theorems.size} theorems are current"
  else
    throwError "{file} is not the premise list of its theorems: run \
      `scripts/validate.sh premises`, then classify each new line in SECURITY_MODEL.md"

end PremiseCensus
