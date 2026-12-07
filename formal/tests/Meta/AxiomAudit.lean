/-
Provenance: adapted from
  SuperNeo's formal/nightstream-fprime/tests/AxiomAudit.lean
at SuperNeo commit ac8913f6440c397573c351e0c9350827980acf9a
(branch nico/f-prime-constraints-cuda-formal;
file last changed in 8a6f12c3cfa62cb14a1c93bc649987583c29a9ed).
The full-name check and the compiled-body check port `checkFullyQualified` and
`undisclosedCompiledBodyOverrides` from
`external/ironwood-formal-verification/Zcash/Meta/AxiomCheck.lean`.
-/
import Lean

/-!
# The fail-closed axiom audit command

Shared fail-closed axiom audit command. `tests/Meta/AuditNegative.lean` pins its rejections. -/

namespace ProtogaLattice.Tests.AxiomAudit

open Lean Elab Command

/-- Module roots of the Lean toolchain and the pinned dependency stack (`lake-manifest.json`).
Compiled-body overrides under these roots are trusted; every other root, ours included, is not. -/
def ambientRoots : List Name :=
  [`Init, `Std, `Lean, `Lake, `Batteries, `Mathlib, `Aesop, `Qq, `Plausible, `ProofWidgets,
    `ImportGraph, `LeanSearchClient, `Cli]

def isAmbient (env : Environment) (c : Name) : Bool :=
  match env.getModuleIdxFor? c with
  | some idx => ambientRoots.contains env.header.moduleNames[idx.toNat]!.getRoot
  | none => false

/-- Recognize the two bodies emitted by Lean 4.36's `Lean.mkCtorIdx`.
The kernel branch for constructor `i` must return `i`. The runtime helper must directly read the
same argument's tag and have no override of its own. -/
private def isCtorTagPair (env : Environment) (c impl : Name) : Bool := Id.run do
  let .str ind "ctorIdx" := c | return false
  let some (.inductInfo i) := env.find? ind | return false
  let some (.defnInfo kernel) := env.find? c | return false
  let some (.defnInfo runtime) := env.find? impl | return false
  unless i.numCtors > 1 && !i.isUnsafe && !Compiler.LCNF.isRuntimeBuiltinType ind &&
      impl == c.str "_impl" && kernel.safety == .safe && (ConstantInfo.defnInfo runtime).isUnsafe &&
      kernel.type == runtime.type && kernel.levelParams == i.levelParams &&
      runtime.levelParams == i.levelParams && env.getModuleIdxFor? c == env.getModuleIdxFor? ind &&
      env.getModuleIdxFor? impl == env.getModuleIdxFor? ind && !isExtern env impl &&
      (Compiler.getImplementedBy? env impl).isNone do return false
  let n := i.numParams + i.numIndices
  let arity := n + 1
  unless kernel.type.getNumHeadForalls == arity && kernel.type.getForallBody == mkConst ``Nat &&
      kernel.value.getNumHeadLambdas == arity && runtime.value.getNumHeadLambdas == arity do
    return false
  -- In `Lean.Expr.bvar` order, the parameters and indices are #n, …, #1 and the value is #0.
  let args := (Array.range n).map fun j => mkBVar (n - j)
  let us := i.levelParams.map mkLevelParam
  let tag := runtime.value.getLambdaBody
  unless tag.isAppOfArity ``getObjTagNat 2 &&
      tag.getAppArgs == #[mkAppN (mkConst ind us) args, mkBVar 0] do return false
  let cases := kernel.value.getLambdaBody
  let branches := cases.getAppArgs
  unless cases.getAppFn == mkConst (mkCasesOnName ind) (.one :: us) &&
      branches.size == arity + 1 + i.numCtors do return false
  let motive := branches[i.numParams]!
  unless motive.getNumHeadLambdas == i.numIndices + 1 && motive.getLambdaBody == mkConst ``Nat &&
      branches[:i.numParams].toArray == args[:i.numParams].toArray &&
      branches[i.numParams+1:arity+1].toArray == args[i.numParams:].toArray.push (mkBVar 0) do
    return false
  for ctor in i.ctors do
    let some (.ctorInfo k) := env.find? ctor | return false
    let branch := branches[arity + 1 + k.cidx]!
    unless branch.getNumHeadLambdas == k.numFields && branch.getLambdaBody == mkRawNatLit k.cidx do
      return false
  return true

/-- Attributes outside the pinned toolchain's recognized constructor-tag implementation. -/
def overrideAttrs (env : Environment) (c : Name) : List Name :=
  (if let some impl := Compiler.getImplementedBy? env c then
    if isCtorTagPair env c impl then [] else [Compiler.implementedByAttr.attr.name]
   else []) ++ (if isExtern env c then [externAttr.attr.name] else [])

/-- Imported constants whose closure an earlier audit in this module walked without finding a
prohibited override. Lean registers both override attributes with
`Lean.registerParametricAttribute`, which rejects additions to imported declarations.
Constants of the current module are walked every time. -/
initialize cleanImports : EnvExtension NameSet ← registerEnvExtension (pure {})

/-- The non-ambient constants in the transitive closure of `root` that carry a prohibited override, rendered
as `c (@[attr])`, and the imported constants the walk visited. The walk does not enter ambient
constants: no ambient module imports ours, so everything an ambient constant mentions is ambient
too. -/
def overridesInClosure (env : Environment) (root : Name) : List String × Array Name := Id.run do
  let clean := cleanImports.getState env
  let mut seen : NameSet := {}
  let mut imported : Array Name := #[]
  let mut todo := #[root]
  let mut found : Array (Name × List Name) := #[]
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c || clean.contains c || isAmbient env c then continue
    seen := seen.insert c
    if (env.getModuleIdxFor? c).isSome then imported := imported.push c
    let attrs := overrideAttrs env c
    unless attrs.isEmpty do found := found.push (c, attrs)
    let some info := env.find? c | continue
    todo := todo ++ info.type.getUsedConstants
    if let some v := info.value? (allowOpaque := true) then todo := todo ++ v.getUsedConstants
    if let .inductInfo v := info then todo := todo ++ v.ctors.toArray
  let rendered := (found.qsort (fun a b => Name.lt a.1 b.1)).toList.map fun (c, attrs) =>
    s!"{c} ({", ".intercalate (attrs.map fun a => s!"@[{a}]")})"
  return (rendered, imported)

/-- Check a declaration's transitive axioms and compiled-body overrides. Returns its allowed axioms. -/
def check (name : Name) : CommandElabM (Array Name) := do
  let axioms ← liftCoreM <| Lean.collectAxioms name
  let allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let bad := axioms.toList.filter (fun a => !allowed.contains a)
  unless bad.isEmpty do
    throwError m!"{name} depends on disallowed axioms: {bad}"
  let (overrides, imported) := overridesInClosure (← getEnv) name
  unless overrides.isEmpty do
    throwError m!"{name} reaches compiled-body overrides outside the toolchain and its pinned \
      dependencies: {", ".intercalate overrides}"
  modifyEnv fun env => cleanImports.modifyState env fun s => imported.foldl NameSet.insert s
  return axioms

/-- `#audit_axioms foo` fails unless all three hold:
* `foo` is written as the full name of the declaration it resolves to, so no enclosing namespace
  or `open` can point the line at a different declaration;
* `foo` depends on no axiom beyond `propext`, `Classical.choice` and `Quot.sound`;
* outside `ambientRoots`, the only permitted override is the verified constructor-tag pair.

On success it logs `foo: <axioms>`. For an unqualified name the error ends with the line to write,
which `scripts/qualify_audits.py` applies. -/
elab "#audit_axioms " decl:ident : command => do
  let name ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo decl
  let written := decl.getId
  let env ← getEnv
  if written != name then
    if env.contains written then
      throwError m!"{written} resolves here to {name}, a different declaration; audit it \
        outside the namespace or `open` that captures it"
    throwError m!"{written} is not fully qualified; it resolves to {name}. \
      Write `#audit_axioms {name}`."
  let axioms ← check name
  logInfo m!"{name}: {axioms.toList}"

/-- Audit a private theorem by its full source name and defining module. -/
elab "#audit_axioms " decl:ident " private_in " mod:ident : command => do
  let name := mkPrivateNameCore mod.getId decl.getId
  let some (.thmInfo _) := (← getEnv).find? name
    | throwError m!"no private theorem {decl.getId} in {mod.getId}"
  let axioms ← check name
  logInfo m!"{name}: {axioms.toList}"

end ProtogaLattice.Tests.AxiomAudit
