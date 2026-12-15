#!/usr/bin/env python3
"""status.py -- generate formal/STATUS.md: every target, its axioms and its named assumptions.

A target is a `def X : Prop` in `ProtogaLattice.Tests` that a theorem of the test library states.
For each one, STATUS.md records the closing theorem, the axioms `#print axioms` reports for it, the
named assumptions its statement takes as hypotheses (the entries of ASSUMPTIONS, found
in the statement or in the project definitions it unfolds to), a fingerprint of the project definitions its statement
reaches, and the first sentence of its docstring. The fingerprint follows definitions in the public project namespaces.
It replaces theorem references with a placeholder. Lean includes the module path in private
constant names, so moving a private definition can change a pin that refers to it.

The open public claim definitions are listed with their axioms and fingerprints.

The axioms and the fingerprints are pinned exactly: a target that starts to depend on another
axiom or assumption, or whose statement's definitions change, changes STATUS.md, so `--check` fails
until the file is regenerated and the diff is reviewed. (`#audit_axioms` in the tests only rejects
axioms outside the allowed set.)

Run after `lake build ProtogaLatticeTests`, from `formal/`:

  python3 scripts/status.py              write STATUS.md
  python3 scripts/status.py --check      fail if STATUS.md is not what this commit generates
  python3 scripts/status.py --self-test  check the assumption walk on planted cases

Adapted from Plonky3-lean's `tools/check-claims.py` and `tools/status.py` (MIT or Apache-2.0).
"""
import re
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "STATUS.md"
ASSUMPTIONS = {
    "ProtogaLattice.Akita.Automatic.Authorized.Setup": "DR-043 checked create matrices",
    "ProtogaLattice.Akita.Automatic.Registry": "DR-043 program and seed registration",
    "ProtogaLattice.Akita.Automatic.Ledger.Registered": "DR-043 ledger schedule and ROM",
    "ProtogaLattice.Akita.Automatic.Ledger.directCollision": "DR-043 direct collision report",
    "ProtogaLattice.Akita.Automatic.Ledger.Fold.Extractors": "DR-043 local extractor family",
    "ProtogaLattice.Akita.Automatic.Ledger.Fold.Knowledge": "DR-043 reached single-fold knowledge",
    "ProtogaLattice.Akita.Automatic.Ledger.Fold.fraction": "DR-043 seed-averaged NIFS game",
    "ProtogaLattice.Akita.Automatic.Ledger.Fold.binding": "DR-043 reported folding MSIS",
    "ProtogaLattice.Akita.Automatic.Ledger.Fold.collision": "DR-043 reported hash collision",
    "ProtogaLattice.Akita.Automatic.Programs": "DR-043 uniform program class",
    "ProtogaLattice.Akita.Automatic.directAdvantage": "DR-043 direct Akita MSIS",
    "ProtogaLattice.Akita.Automatic.foldedAdvantage": "DR-043 folded Akita MSIS",
    "ProtogaLattice.Akita.Automatic.Projectable": "DR-043 raw Ajtai projection",
    "ProtogaLattice.Akita.Automatic.binding": "DR-043 fold MSIS",
    "ProtogaLattice.Akita.Automatic.collision": "DR-043 bounded hash collision",
    "ProtogaLattice.Akita.Automatic.target": "DR-043 Poseidon2 fold target",
    "ProtogaLattice.Akita.W22.Early.Registered": "W22 direct registration",
    "ProtogaLattice.Akita.W22.Format.advantage": "W22 Akita MSIS",
    "ProtogaLattice.Akita.W22.Public.collision": "W22 boundary collision",
    "ProtogaLattice.Akita.K30.Fresh.ChangeLane.Model": "DR-045 typed commitment, digest and decoder",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Pcs": "DR-045 local polynomial commitment",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.curveConflict": "DR-045 local curve projection binding",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.curveAgreement": "DR-045 local adaptive agreement",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.doubleAnswer": "DR-045 local proof injectivity",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.rebind": "DR-045 local interpolation binding",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.linear": "DR-045 local Ajtai image binding",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Setup": "DR-045 masked polynomial oracle setup",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.foldRate": "DR-045 joint report cap",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.curveConflict": "DR-045 curve projection binding",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.agreement": "DR-045 adaptive curve agreement",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.doubleAnswer": "DR-045 evaluation proof injectivity",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.rebind": "DR-045 interpolation binding",
    "ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.linear": "DR-045 Ajtai image binding",
    "ProtogaLattice.Akita.K30.Change.Live.Setup": "DR-039 checked program and circuit registration",
    "ProtogaLattice.Akita.K30.Change.Live.Serialized.Pool": "DR-039 reached-fold programs with local randomness",
    "ProtogaLattice.Akita.K30.Change.Fold.Extractors": "DR-039 local fold programs",
    "ProtogaLattice.Akita.K30.Change.Fold.Knowledge": "DR-039 reached fold knowledge",
    "ProtogaLattice.Akita.K30.Change.Fold.fraction": "DR-039 single-fold failure fraction",
    "ProtogaLattice.Akita.K30.Change.Fold.matrixRisk": "DR-039 Akita matrix family",
    "ProtogaLattice.Akita.K30.Change.advantage": "DR-039 Akita MSIS report",
    "ProtogaLattice.Akita.K30.Change.Fold.binding": "DR-039 folding MSIS report",
    "ProtogaLattice.Akita.K30.Change.Fold.collision": "DR-039 recursive state collision",
    "ProtogaLattice.Akita.K30.Change.Fold.endpoint": "DR-039 history or boundary collision",
    "ProtogaLattice.Akita.K30.Joint.Deployment": "DR-043 fixed run registration",
    "ProtogaLattice.Akita.K30.Joint.Seeded.Programs": "DR-043 fixed run program class",
    "ProtogaLattice.Akita.K30.Joint.Seeded.Projectable": "DR-043 fixed run raw projection",
    "ProtogaLattice.Akita.K30.Joint.Seeded.advantage": "DR-043 fixed run Akita MSIS",
    "ProtogaLattice.Akita.K30.Joint.Seeded.binding": "DR-043 fixed run fold MSIS",
    "ProtogaLattice.Akita.K30.Joint.Seeded.digest": "DR-043 fixed run collision",
    "ProtogaLattice.Akita.K30.Joint.Seeded.root": "DR-043 fixed run fold target",
    "ProtogaLattice.Akita.K30.Deployment": "Nightstream program registration",
    "ProtogaLattice.Akita.K30.Terminal.Parsing": "DR-040 message registration",
    "ProtogaLattice.Akita.K30.Terminal.advantage": "terminal Akita MSIS",
    "ProtogaLattice.Akita.K30.Stage.Allowed": "fixed-seed tool class",
    "ProtogaLattice.Akita.K30.Seeded.Programs": "seed-independent program class",
    "ProtogaLattice.Akita.K30.Stage.queryGap": "raw Ajtai projection",
    "ProtogaLattice.Akita.K30.Recursive.kernel": "fixed-seed fold MSIS report",
    "ProtogaLattice.Akita.K30.Primitive.report": "sampled-seed fold MSIS report",
    "ProtogaLattice.Akita.K30.Recursive.collision": "DR-040 Poseidon2 collision",
    "ProtogaLattice.Akita.K30.Recursive.memory": "DR-040 closing memory target",
    "ProtogaLattice.Akita.K30.Recursive.root": "DR-040 Poseidon2 fold target",
    "ProtogaLattice.Akita.K30.Typed.Parsing": "DR-044 message registration",
    "ProtogaLattice.Akita.K30.Registry.advantage": "key30 ordinary MSIS",
    "ProtogaLattice.Akita.K30.Mixed.solve": "key30 pinned MSIS",
    "ProtogaLattice.Akita.K30.Registry.collision": "DR-044 Poseidon2 collision",
    "ProtogaLattice.Akita.K30.Registry.target": "DR-044 Poseidon2 memory target",
    "ProtogaLattice.Params.MSISHardFor": "MSIS",
    "ProtogaLattice.RoK.Batch.MatrixMSIS": "Affine MSIS",
    "ProtogaLattice.Protocols.IVC.Assumption1": "A1",
    "ProtogaLattice.Compression.Game.OpeningKnowledge": "Akita",
    "ProtogaLattice.Compression.Game.CheckpointOpening": "Akita checkpoint",
    "ProtogaLattice.Akita.Fresh24.W24.Opening.ordinary": "W24 opening MSIS",
    "ProtogaLattice.Akita.Fresh24.W24.Opening.fixedView": "W24 pinned opening MSIS",
    "ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.Package.Checked": "W24 compiler registration",
    "ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.pairSuccess": "W24 Small Poseidon2 collision",
    "ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.segmentSuccess": "W24 Small Poseidon2 segment target",
    "ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.pairSuccess": "W24 Medium Poseidon2 collision",
    "ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.segmentSuccess": "W24 Medium Poseidon2 segment target",
    "ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.kernelSuccess": "W24 fixed MSIS",
    "ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.familySuccess": "W24 joint fixed MSIS",
    "ProtogaLattice.Akita.Fresh24.History.Global.game": "W24 joint memory games",
    "ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.matrixSuccess": "W24 fixed MSIS",
    "ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.game": "W24 fixed application games",
    "ProtogaLattice.Akita.Fresh24.Starstream.matrixSuccess": "W24 MSIS",
    "ProtogaLattice.Akita.Fresh24.Starstream.game": "W24 application games",
}
AXIOMS = {"propext": "propext", "Classical.choice": "choice", "Quot.sound": "Quot.sound"}

LIST = """\
import tests.Meta.PremiseAudit
{imports}
namespace PglStatus
open Lean

abbrev Memo := NameMap UInt64 × NameSet

mutual
/-- A definition's hash by content: its type and value, through `exprHash`. A definition met again
while it is being hashed falls back to its name. -/
partial def defHash (env : Environment) (inProj : Name → Bool) (c : Name) : StateM Memo UInt64 := do
  if let some h := (← get).1.find? c then return h
  if (← get).2.contains c then return c.hash
  modify fun (m, s) => (m, s.insert c)
  let h ← match env.find? c with
    | some (.defnInfo d) => do pure (mixHash (← exprHash env inProj d.type) (← exprHash env inProj d.value))
    | some (.opaqueInfo o) => do pure (mixHash (← exprHash env inProj o.type) (← exprHash env inProj o.value))
    | _ => pure c.hash
  modify fun (m, s) => (m.insert c h, s.erase c)
  return h

/-- Hash an expression with theorem references erased and definitions in the selected
namespaces replaced by content hashes. Other constants retain their kernel names. -/
partial def exprHash (env : Environment) (inProj : Name → Bool) (e : Expr) : StateM Memo UInt64 := do
  let mut sub : NameMap UInt64 := {{}}
  for c in e.getUsedConstants do
    if inProj c then
      match env.find? c with
      | some (.defnInfo _) | some (.opaqueInfo _) => sub := sub.insert c (← defHash env inProj c)
      | _ => pure ()
  let e' := e.replace fun
    | .const c _ => match env.find? c with
      | some (.thmInfo _) => some (.const `_proof [])
      | _ => (sub.find? c).map fun h => .lit (.natVal h.toNat)
    | _ => none
  return e'.hash
end

/-- An inductive type's hash: its name, its type and its constructors' types. -/
def inductHash (env : Environment) (inProj : Name → Bool) (c : Name) (i : InductiveVal) :
    StateM Memo UInt64 := do
  let mut h ← exprHash env inProj i.type
  for k in i.ctors do
    if let some (.ctorInfo k') := env.find? k then h := mixHash h (← exprHash env inProj k'.type)
  return mixHash c.hash h

end PglStatus

open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let assumptions : List Name := [{assumptions}]
  let inProject (n : Name) : Bool := (`ProtogaLattice).isPrefixOf n || (`NightstreamFPrime).isPrefixOf n
  -- The named assumptions a statement takes as hypotheses. Walking the statement, the binder type
  -- of every `∀` and `→` is a hypothesis, and every assumption reachable from it counts, following
  -- project definitions and the constructors of project inductive types (not theorems, not
  -- Mathlib) transitively. Elsewhere an assumption is part of the conclusion and does not count,
  -- but project definitions are unfolded and walked alike, and a project structure's fields are
  -- walked as conclusions.
  let assumptionsOf (statement : Expr) : List Name := Id.run do
    let mut seenHyp : NameSet := {{}}
    let mut seenConcl : NameSet := {{}}
    let mut found : NameSet := {{}}
    let mut todo : Array (Expr × Bool) := #[(statement, false)]
    while !todo.isEmpty do
      let (e, hyp) := todo.back!
      todo := todo.pop
      if hyp then
        for u in e.getUsedConstants do
          if assumptions.contains u then found := found.insert u
          else if inProject u && !seenHyp.contains u then
            seenHyp := seenHyp.insert u
            match env.find? u with
            | some (.defnInfo d) => todo := (todo.push (d.value, true)).push (d.type, true)
            | some (.inductInfo i) =>
              for c in i.ctors do
                if let some k := env.find? c then todo := todo.push (k.type, true)
            | _ => pure ()
      else
        match e with
        | .forallE _ ty body _ => todo := (todo.push (ty, true)).push (body, false)
        | .app f a => todo := (todo.push (f, false)).push (a, false)
        | .lam _ ty body _ => todo := (todo.push (ty, false)).push (body, false)
        | .letE _ ty v body _ => todo := ((todo.push (ty, false)).push (v, false)).push (body, false)
        | .mdata _ b => todo := todo.push (b, false)
        | .proj _ _ b => todo := todo.push (b, false)
        | .const u _ =>
          if !assumptions.contains u && inProject u && !seenConcl.contains u then
            seenConcl := seenConcl.insert u
            match env.find? u with
            | some (.defnInfo d) => todo := todo.push (d.value, false)
            | some (.inductInfo i) =>
              for c in i.ctors do
                if let some k := env.find? c then
                  let mut e := k.type
                  while e.isForall do
                    todo := todo.push (e.bindingDomain!, false)
                    e := e.bindingBody!
            | _ => pure ()
        | _ => pure ()
    return assumptions.filter found.contains
  let inProj (n : Name) : Bool := inProject n || (`PGLToMathlib).isPrefixOf n
  -- The constants a definition's type and body, or an inductive type's type and constructors, use.
  let depsOf (c : Name) : Array Name := match env.find? c with
    | some (.defnInfo d) => d.type.getUsedConstants ++ d.value.getUsedConstants
    | some (.opaqueInfo o) => o.type.getUsedConstants ++ o.value.getUsedConstants
    | some (.inductInfo i) => i.ctors.foldl (fun ds k => match env.find? k with
        | some (.ctorInfo k') => ds ++ k'.type.getUsedConstants
        | _ => ds) i.type.getUsedConstants
    | some (.ctorInfo k) => #[k.induct]
    | some (.recInfo r) => #[r.getMajorInduct]
    | _ => #[]
  let fingerprint (root : Name) (st : PglStatus.Memo) : UInt64 × PglStatus.Memo := Id.run do
    let mut st := st
    let mut seen : NameSet := {{}}
    let mut todo := #[root]
    let mut hs : Array UInt64 := #[]
    while !todo.isEmpty do
      let c := todo.back!
      todo := todo.pop
      if seen.contains c then continue
      seen := seen.insert c
      match env.find? c with
      | some (.defnInfo _) | some (.opaqueInfo _) =>
        let (h, st') := (PglStatus.defHash env inProj c).run st
        st := st'
        hs := hs.push h
      | some (.inductInfo i) =>
        let (h, st') := (PglStatus.inductHash env inProj c i).run st
        st := st'
        hs := hs.push h
      | _ => pure ()
      for u in depsOf c do
        if inProj u && !seen.contains u then todo := todo.push u
    let sorted := hs.qsort (· < ·)
    return (sorted.foldl mixHash 7, st)
  let mut memo : PglStatus.Memo := ({{}}, {{}})
  let headOf (e : Expr) : Option (Name × Bool) := match e.getAppFn with
    | .const c _ => some (c, e.isApp)
    | _ => none
  let mut typeMemo : PglStatus.Memo := ({{}}, {{}})
  let mut proved : NameSet := {{}}
  for (n, ci) in env.constants.toList do
    unless (`ProtogaLattice.Tests).isPrefixOf n do continue
    let .thmInfo t := ci | continue
    unless n.components.all (fun | .str _ part => !part.startsWith "_" | _ => false) do continue
    let body := t.type.getForallBody
    let (neg, x) := match body with
      | .app (.const ``Not _) x => (true, x)
      | x => (false, x)
    let target : Option (Name × Bool × DefinitionVal) := do
      let (c, applied) ← headOf x
      let .defnInfo d ← env.find? c | none
      guard (d.type.getForallBody == Expr.sort .zero && (`ProtogaLattice.Tests).isPrefixOf c)
      return (c, applied, d)
    let some (c, applied, d) := target | do
      let asm := assumptionsOf t.type
      unless asm.isEmpty do
        IO.println s!"E\\t{{n}}\\t{{String.intercalate "," (asm.map toString)}}"
      continue
    let (bound, conditions) ← liftTermElabM <|
      Lean.Meta.forallTelescope t.type fun xs _ => do
        let mut conditions := #[]
        for x in xs do
          let dom ← Lean.Meta.inferType x
          let name := (← x.fvarId!.getUserName).eraseMacroScopes.toString
          let fields ← ProtogaLattice.Tests.PremiseCensus.premisesOf name dom
          if neg && fields.isEmpty then
            let domain := (← Lean.Meta.ppExpr dom).pretty.replace "\\n" " "
            conditions := conditions.push s!"{{name}} : {{domain}}"
          for (label, head) in fields do
            conditions := conditions.push (if head == "_" then label else s!"{{label}} ({{head}})")
        return (!xs.isEmpty, conditions)
    let mut typePin := ""
    if applied || bound then
      let (content, next) := (PglStatus.exprHash env inProj t.type).run typeMemo
      typeMemo := next
      typePin := toString (mixHash t.type.hash content)
    unless conditions.isEmpty do
      let statement := if neg then s!"¬ {{c}}" else toString c
      IO.println s!"C\\t{{statement}}\\t{{n}}\\t{{String.intercalate ", " conditions.toList}}\\t{{typePin}}"
      continue
    let kind := (if neg then "refutes" else "proves") ++
      (if bound then "_all" else if applied then "_at" else "")
    proved := proved.insert c
    let axs ← liftCoreM (Lean.collectAxioms n)
    let axs := (axs.map toString).qsort (· < ·)
    let mod := match env.getModuleIdxFor? c with
      | some i => env.header.moduleNames[i.toNat]!.toString
      | none => "?"
    let doc := ((← findDocString? env c).getD "").replace "\\n" " "
    let asm := ((assumptionsOf d.type ++ assumptionsOf d.value).eraseDups).map toString
    let (fp, memo') := fingerprint c memo
    memo := memo'
    IO.println s!"T\\t{{mod}}\\t{{c}}\\t{{kind}} {{n}}\\t{{String.intercalate "," axs.toList}}\\t{{String.intercalate "," asm}}\\t{{fp}}\\t{{typePin}}\\t{{doc}}"
  for (publicName, decls) in (getAliasState env).toList do
    unless [`ProtogaLattice.Claims.OpenCompiler, `ProtogaLattice.Claims.OpenCost,
        `ProtogaLattice.Claims.OpenSecurity].contains publicName.getPrefix do continue
    let [decl] := decls | throwError "ambiguous open claim {{publicName}}"
    let some info := env.find? decl | throwError "missing open claim {{publicName}}"
    unless info.type.getForallBody == .sort .zero do throwError "expected proposition {{publicName}}"
    let axs ← liftCoreM (Lean.collectAxioms decl)
    let (fp, memo') := fingerprint decl memo
    memo := memo'
    IO.println s!"O\\t{{publicName}}\\t{{String.intercalate "," (axs.map toString).toList}}\\t{{fp}}"
  for (n, ci) in env.constants.toList do
    let .defnInfo d := ci | continue
    if [`ProtogaLattice.Claims.OpenCompiler, `ProtogaLattice.Claims.OpenCost,
        `ProtogaLattice.Claims.OpenSecurity].contains n.getPrefix &&
        d.type.getForallBody == .sort .zero then
      let axs ← liftCoreM (Lean.collectAxioms n)
      let (fp, memo') := fingerprint n memo
      memo := memo'
      IO.println s!"O\\t{{n}}\\t{{String.intercalate "," (axs.map toString).toList}}\\t{{fp}}"
      continue
    unless (`ProtogaLattice.Tests).isPrefixOf n do continue
    unless d.type.getForallBody == .sort .zero && !proved.contains n do continue
    unless (n.components.all fun | .str _ s => !s.startsWith "_" | _ => false) do continue
    let mod := match env.getModuleIdxFor? n with
      | some i => env.header.moduleNames[i.toNat]!.toString
      | none => "?"
    IO.println s!"U\\t{{mod}}\\t{{n}}"
"""


def roots():
    lake = tomllib.loads((ROOT / "lakefile.toml").read_text())
    for lib in lake["lean_lib"]:
        if lib["name"] == "ProtogaLatticeTests":
            return lib["roots"]
    sys.exit("status: no ProtogaLatticeTests library in lakefile.toml")


def first_sentence(doc):
    doc = " ".join(doc.split())
    m = re.match(r"(.+?\.)(\s|$)", doc)
    s = m.group(1) if m else doc
    return s.replace("|", "\\|")


# Planted cases for `--self-test`: an assumption in a field of a structure taken as a hypothesis
# counts, the same structure as the conclusion does not, and a theorem with a closed `[Fact P]`
# hypothesis is conditional, so the target it would close stays unproved.
PROBE = """import ProtogaLattice.Spec.Parameters.V1
namespace ProtogaLattice.Tests.Probe
structure Wrap : Prop where
  h : Params.MSISHardFor (fun _ => True) Params.v1
def HiddenHyp : Prop := Wrap → 1 = 1
theorem hiddenHyp : HiddenHyp := fun _ => rfl
def InConcl : Prop := Wrap
theorem inConcl : InConcl := ⟨Params.MSISHardFor.of_largest (fun _ _ _ h => h) trivial⟩
def Plain : Prop := 1 = 1
theorem plain [Fact (Params.MSISHardFor (fun _ => True) Params.v1)] : Plain := rfl
def OnlyZero (n : Nat) : Prop := n = 0
theorem instanceTest : ¬ OnlyZero 1 := by unfold OnlyZero; decide
def Parameterized (n : Nat) : Prop := n = 7
theorem emptyDomain (i : Fin 0) : ¬ Parameterized 7 := Fin.elim0 i
theorem impossible (h : False) : ¬ Parameterized 7 := h.elim
def Reflexive (n : Nat) : Prop := n = n
theorem quantified (i : Fin 1) : Reflexive i.val := rfl
structure Certificate where
  n : Nat
  holds : n = 7
structure AssumedKey where
  data : Nat
  hard : Params.MSISHardFor (fun _ => True) Params.v1
def KeyPremise : Prop := ∀ _ : AssumedKey, True
theorem keyPremise : KeyPremise := fun _ => trivial
def KeyWitness : Prop := ∃ _ : AssumedKey, True
theorem keyWitness : KeyWitness := ⟨⟨0, Params.MSISHardFor.of_largest (fun _ _ _ h => h) trivial⟩, trivial⟩
def FromCertificate : Prop := True
theorem fromCertificate (_record : Certificate) : FromCertificate := trivial
theorem conditionalDirect (_h : Params.MSISHardFor (fun _ => True) Params.v1) : (2 : Nat) ≤ 2 := Nat.le_refl _
def ProofA : Prop := (⟨0, by decide⟩ : Fin 2).val = 0
theorem proofA : ProofA := rfl
def ProofB : Prop := (⟨0, Nat.zero_lt_two⟩ : Fin 2).val = 0
theorem proofB : ProofB := rfl
def ProofC : Prop := (⟨1, by decide⟩ : Fin 2).val = 1
theorem proofC : ProofC := rfl
def Base1 : Nat := 3
def Base2 : Nat := 3
def UsesBase1 : Prop := Base1 = 3
theorem usesBase1 : UsesBase1 := rfl
def UsesBase2 : Prop := Base2 = 3
theorem usesBase2 : UsesBase2 := rfl
end ProtogaLattice.Tests.Probe
namespace ProtogaLattice.StatusProbe
def publicProbe (n : Nat) : Prop := n ≤ 11
end ProtogaLattice.StatusProbe
namespace ProtogaLattice.Claims.OpenSecurity
export ProtogaLattice.StatusProbe (publicProbe)
def probeBound : Nat := 3
def probe (n : Nat) : Prop := n ≤ probeBound
end ProtogaLattice.Claims.OpenSecurity
"""


def collect(imports=None):
    src = LIST.format(imports=imports or "\n".join(f"import {r}" for r in roots()),
                      assumptions=", ".join(f"`{a}" for a in ASSUMPTIONS))
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, dir=ROOT) as f:
        f.write(src)
    try:
        r = subprocess.run(["lake", "env", "lean", f.name], cwd=ROOT, text=True, capture_output=True)
    finally:
        Path(f.name).unlink()
    if r.returncode != 0:
        sys.exit(f"status: listing the targets failed (run `lake build ProtogaLatticeTests` first?):\n"
                 f"{r.stdout}{r.stderr}")
    targets, unproved, open_claims, conditional, exceptions = [], [], [], [], []
    for line in r.stdout.splitlines():
        parts = line.split("\t")
        if parts[0] == "T" and len(parts) == 9:
            targets.append(parts[1:])
        elif parts[0] == "U" and len(parts) == 3:
            unproved.append(parts[1:])
        elif parts[0] == "O" and len(parts) == 4:
            open_claims.append(parts[1:])
        elif parts[0] == "C" and len(parts) == 5:
            conditional.append(parts[1:])
        elif parts[0] == "E" and len(parts) == 3:
            exceptions.append(parts[1:])
    return targets, unproved, open_claims, conditional, exceptions


def render(targets, unproved, open_claims, conditional, exceptions):
    by_mod = defaultdict(list)
    for mod, target, thm, axs, asm, fp, type_pin, doc in targets:
        by_mod[mod].append((target, thm, axs, asm, fp, type_pin, doc))
    ax_count = Counter(axs for _, _, _, axs, _, _, _, _ in targets)
    asm_count = Counter(a for t in targets for a in t[4].split(",") if a)
    short = lambda n: n.replace("ProtogaLattice.Tests.", "", 1)
    out = [
        "# Status",
        "",
        "Generated by `scripts/status.py` from the test library. Do not edit by hand: run",
        "`python3 scripts/status.py` after `lake build ProtogaLatticeTests`. CI fails if it is stale.",
        "",
        "Each indexed target is a proposition defined in `ProtogaLattice.Tests`. The module tables",
        "list theorems that state the target or its negation for the indicated parameters. A target",
        "can itself be an implication. The separate sections list conditional test theorems and",
        "parameterized or closed targets without a qualifying test theorem.",
        "*Axioms* are exactly what `#print axioms` reports for that theorem: a change to them changes",
        "this file. *Assumptions* are the named assumptions the statement takes as hypotheses",
        "(`../TRUST.md`, section 4). *Fingerprint* covers the types and bodies of reachable definitions",
        "in the public project namespaces and the types of reachable inductives and their constructors.",
        "Theorem references are erased. References to private constants retain their kernel names,",
        "which include their module paths. Moving those constants can change a fingerprint.",
        "",
        "Applied and quantified theorems also carry a separate fingerprint of the full Lean type.",
        "A refutation with any remaining binder requires an instantiation and is listed as conditional.",
        "",
        "## Summary",
        "",
        f"- {len(targets)} targets in {len(by_mod)} test modules.",
    ]
    for axs, n in sorted(ax_count.items(), key=lambda x: (-x[1], x[0])):
        names = ", ".join(AXIOMS.get(a, a) for a in axs.split(",") if a) or "none"
        out.append(f"- {n} depend on: {names}.")
    if asm_count:
        for a, n in sorted(asm_count.items()):
            out.append(f"- {n} take `{a}` as a hypothesis.")
    else:
        out.append("- No target takes a named assumption.")
    out += ["", "Assumption keys: " + ", ".join(f"`{v}` = `{k}`" for k, v in ASSUMPTIONS.items()) + "."]
    if open_claims:
        out += ["", "## Open public claims", "",
                "Statement fingerprints and axioms for the open proposition definitions.", ""]
        for claim, axs, fp in sorted(open_claims):
            ax = ", ".join(AXIOMS.get(a, a) for a in axs.split(",") if a) or "none"
            out.append(f"- `{claim}` (`{int(fp):016x}`, axioms {ax})")
    if unproved:
        out += ["", "## Prop definitions without a qualifying test theorem", "",
                "These targets have no test theorem closing them without additional premises.", ""]
        out += [f"- `{short(n)}` ({mod})" for mod, n in sorted(unproved)]
    if conditional:
        out += ["", "## Test theorems with premise binders", "",
                "These theorems state the indicated proposition under the listed binders or record fields.", ""]
        out += [f"- `{short(thm)}` states `{short(target)}` given `{fields}` (type `{int(type_pin):016x}`)."
                for target, thm, fields, type_pin in sorted(conditional)]
    if exceptions:
        out += ["", "## Other test theorems with named assumptions", "",
                "These theorems state their result directly. The target counts above exclude them.", ""]
        out += [f"- `{short(thm)}` takes " + ", ".join(f"`{a}`" for a in names.split(",")) + "."
                for thm, names in sorted(exceptions)]
    for mod in sorted(by_mod):
        out += ["", f"## `{mod}`", "",
                "| Target | Theorem | Axioms | Assumptions | Fingerprint | Statement |",
                "|---|---|---|---|---|---|"]
        for target, thm, axs, asm, fp, type_pin, doc in sorted(by_mod[mod]):
            ax = ", ".join(AXIOMS.get(a, a) for a in axs.split(",") if a) or "none"
            asms = ", ".join(ASSUMPTIONS.get(a, a) for a in asm.split(",") if a) or ""
            kind, name = thm.split(" ", 1)
            short_thm = f"`{name.split('.')[-1]}`"
            shown = {"proves": short_thm, "refutes": f"refuted by {short_thm}",
                     "proves_at": f"{short_thm}, at an instance",
                     "proves_all": f"{short_thm}, for its parameters",
                     "refutes_at": f"refuted by {short_thm}, at an instance"}[kind]
            if type_pin:
                shown += f" (type `{int(type_pin):016x}`)"
            out.append(f"| `{short(target).split('.')[-1]}` | {shown} | {ax} | {asms} | "
                       f"`{int(fp):016x}` | {first_sentence(doc)} |")
    return "\n".join(out) + "\n"


def self_test():
    targets, unproved, open_claims, conditional, exceptions = collect(PROBE)
    asm = {t[1].rsplit(".", 1)[-1]: t[4] for t in targets}
    fp = {t[1].rsplit(".", 1)[-1]: t[5] for t in targets}
    want = {"OnlyZero": "", "Reflexive": "",
            "HiddenHyp": "ProtogaLattice.Params.MSISHardFor", "InConcl": "", "ProofA": "",
            "ProofB": "", "ProofC": "", "UsesBase1": "", "UsesBase2": "", "KeyWitness": "",
            "KeyPremise": "ProtogaLattice.Params.MSISHardFor"}
    if asm != want or {u[1].rsplit(".", 1)[-1] for u in unproved} != {"Plain", "Parameterized", "FromCertificate"}:
        sys.exit(f"status: self-test fails: assumptions {asm}, unproved {unproved}")
    if not (fp["ProofA"] == fp["ProofB"] != fp["ProofC"] and fp["UsesBase1"] == fp["UsesBase2"]):
        sys.exit(f"status: self-test fails: fingerprints {fp}")
    mutated = PROBE.replace("OnlyZero 1", "OnlyZero 2").replace("Fin 1", "Fin 2")
    other, _, changed, _, _ = collect(mutated.replace("def probeBound : Nat := 3", "def probeBound : Nat := 4"))

    def instances(rows, target):
        return [row for row in rows if row[1].endswith("." + target)]

    for target, kind in [("OnlyZero", "refutes_at"), ("Reflexive", "proves_all")]:
        before, after = instances(targets, target), instances(other, target)
        if (len(before) != 1 or len(after) != 1 or not before[0][2].startswith(kind + " ")
                or before[0][5] != after[0][5] or before[0][6] == after[0][6]
                or render(before, [], [], [], []) == render(after, [], [], [], [])):
            sys.exit(f"status: self-test failed to pin theorem types: {before} and {after}")
    for name, binder in [("emptyDomain", "Fin 0"), ("impossible", "False")]:
        if not any(thm.endswith("." + name) and binder in fields and pin
                   for _, thm, fields, pin in conditional):
            sys.exit(f"status: self-test missed a conditional refutation over {binder}: {conditional}")

    def pins(rows):
        return {n.rsplit(".", 1)[-1]: (axs, fp) for n, axs, fp in rows}
    before, after = pins(open_claims), pins(changed)
    if (before.keys() != {"probe", "publicProbe"} or before["probe"][0] or
            before["publicProbe"] != after["publicProbe"] or before["probe"] == after["probe"]):
        sys.exit(f"status: self-test fails: open claim fingerprints {before} and {after}")
    if not any(thm.endswith(".fromCertificate") and "_record" in fields for _, thm, fields, _ in conditional):
        sys.exit(f"status: self-test missed a record with proof fields: {conditional}")
    if not any(thm.endswith(".conditionalDirect") and "MSISHardFor" in names for thm, names in exceptions):
        sys.exit(f"status: self-test missed a test-only assumption: {exceptions}")
    print("status: self-test passes")


def main(argv):
    if "--self-test" in argv:
        self_test()
        return
    check = "--check" in argv
    text = render(*collect())
    if check:
        if not STATUS.exists() or STATUS.read_text() != text:
            sys.exit("status: STATUS.md is stale; run python3 scripts/status.py and review the diff")
        print("status: STATUS.md is current")
    else:
        STATUS.write_text(text)
        print(f"status: wrote {STATUS.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
