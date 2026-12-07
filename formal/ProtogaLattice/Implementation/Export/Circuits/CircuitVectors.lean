import ProtogaLattice.Implementation.Export.Vectors.Common
import ProtogaLattice.Proofs.Circuits.Rows.Claims
import ProtogaLattice.Implementation.Circuits.Gadgets.SumCheck
import ProtogaLattice.Implementation.Export.Vectors.Fill
import ProtogaLattice.Implementation.Circuits.Gadgets.Sampler
import ProtogaLattice.Implementation.Circuits.Gadgets.Sponge

/-!
# `vectors/circuit/`: one vector per gadget of DR-018's circuits

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, Phase 3e. Each case puts its
inputs in columns `1, 2, …` (column `0` holds `1`), runs one gadget's program from the next free
column, and records its rows, the prover's assignment and its outputs' forms, with the values that
Lean's executable functions give: `Fq2.mul`, `Duplex.hash`, `UPoly.eval`, `roundClaim`, `eqVal`,
`RqC`'s product and `eqVec`.

Like the other exporters, this module is untrusted glue. The assignment comes from `fillArr`, which
writes each witness batch into an array in turn; it is not proved equal to `fill`. Before it
writes, it checks every row on the assignment and every output against its value, and a failed
check writes no file. `vectors/circuit_check.py` checks the same, and recomputes the values on its
own. DR-030's unit H6e deleted the stacked step's check and fold cases with the step on the
position cube; `F'` on the lane cube is checked whole (`vectors/lane_package/`).
-/

namespace ProtogaLattice.Export.Circuit

open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Export.Fs Lean

/-! ## Filling and loading -/


/-- Inputs, one column each from column `1`. -/
abbrev Load := StateM (Array (Fin q))

def ld (v : Fin q) : Load (Lin q) :=
  modifyGet fun z => (Lin.var z.size, z.push v)

def ldE (v : E) : Load (ELin q) := do
  let re ← ld v.re
  let im ← ld v.im
  pure ⟨re, im⟩

def ldR (v : R2) : Load (RLin q 64) := do
  let l ← (List.finRange 64).mapM fun i => ld (v.coeff i)
  pure fun i => l.getD i 0

def ldFnL {k : ℕ} (v : Fin k → Fin q) : Load (Fin k → Lin q) := do
  let l ← (List.finRange k).mapM fun i => ld (v i)
  pure fun i => l.getD i 0

def ldFnE {k : ℕ} (v : Fin k → E) : Load (Fin k → ELin q) := do
  let l ← (List.finRange k).mapM fun i => ldE (v i)
  pure fun i => l.getD i ELin.zero

def ldFnR {k : ℕ} (v : Fin k → R2) : Load (Fin k → RLin q 64) := do
  let l ← (List.finRange k).mapM fun i => ldR (v i)
  pure fun i => l.getD i RLin.zero

/-- The forms of `m` and the array with column `0` and the inputs. -/
def load {α : Type} (m : Load α) : α × Array (Fin q) :=
  m.run #[1]

/-! ## Rendering -/

/-- A form as one row of a matrix: its constant, then one entry per column, with no zero
entries. The form is compacted first, which keeps its value (`Lin.eval_compact`). -/
def linJson (f : Lin q) : Json :=
  Json.arr #[felt f.const, Json.arr ((f.compact.terms.filter (·.2 ≠ 0)).map fun t =>
    Json.arr #[toJson t.1, felt t.2]).toArray]

def rowJson (r : Row q) : Json :=
  Json.arr #[linJson r.a, linJson r.b, linJson r.c, linJson r.s]

def evalArr (z : Array (Fin q)) (f : Lin q) : Fin q :=
  f.eval fun i => z.getD i 0

def rowHolds (z : Array (Fin q)) (r : Row q) : Bool :=
  evalArr z r.a * evalArr z r.b + evalArr z r.s ^ 7 == evalArr z r.c

/-- One case: the program `ops` from the array `z₀` of its inputs, its output forms `outs`, the
values `expect` they must take, and whether its rows are to hold. Checks both before rendering.
With `rowsOf`, the case's rows are that case's and are not written again. -/
def mkCase (name : String) (z₀ : Array (Fin q)) (ops : List (Op q)) (outs : List (Lin q))
    (expect : List (Fin q)) (holds : Bool := true) (extra : List (String × Json) := [])
    (rowsOf : Option String := none) : Except String Json := do
  let z := fillArr ops z₀
  let rs := rows ops
  let failing := (List.range rs.length).filter fun i => !(rowHolds z (rs.getD i ⟨0, 0, 0, 0⟩))
  if holds && !failing.isEmpty then throw s!"circuit {name}: rows {failing.take 5} fail"
  if !holds && failing.isEmpty then throw s!"circuit {name}: every row holds"
  let got := outs.map (evalArr z)
  if got != expect then throw s!"circuit {name}: the outputs are not the expected values"
  let rowsField := match rowsOf with
    | some other => ("rows_of", Json.str other)
    | none => ("rows", Json.arr (rs.map rowJson).toArray)
  pure <| Json.mkObj ([("name", Json.str name), ("start", toJson z₀.size), rowsField,
    ("z", felts z.toList),
    ("out", Json.arr (outs.map linJson).toArray), ("expect", felts expect),
    ("holds", toJson holds), ("failing", toJson failing)] ++ extra)

def eOuts (x : ELin q) : List (Lin q) := [x.re, x.im]

def eVals (x : E) : List (Fin q) := [x.re, x.im]

def rOuts (x : RLin q 64) : List (Lin q) := List.ofFn x

def rVals (x : R2) : List (Fin q) := List.ofFn x.coeff

theorem hq : 2 * 64 < q := by decide

/-! ## The cases -/

def gen {α : Type} (seed : UInt64) (m : Gen α) : α := runGen seed m

def uniformE : Gen E := do
  let a ← uniformF
  let b ← uniformF
  pure ⟨a, b⟩

def uniformEs (k : ℕ) : Gen (List E) :=
  (List.range k).mapM fun _ => uniformE

def fieldCases : Except String (List Json) := do
  let (x, z) := load (ld 1)
  let bit ← mkCase "bit" z ((bitCircuit x).main.ops z.size) [] []
  let (x, z) := load (ld 0)
  let iz0 ← mkCase "is_zero_0" z ((isZero x).ops z.size) [(isZero x).output z.size] [1]
  let v := gen 1 uniformF
  let (x, z) := load (ld v)
  let iz1 ← mkCase "is_zero_1" z ((isZero x).ops z.size) [(isZero x).output z.size] [0]
  let (bxy, z) := load (do pure (← ld 1, ← ld (gen 2 uniformF), ← ld (gen 3 uniformF)))
  let sel ← mkCase "select" z ((select bxy.1 bxy.2.1 bxy.2.2).ops z.size)
    [(select bxy.1 bxy.2.1 bxy.2.2).output z.size] [z.getD 2 0]
  let w := gen 4 uniformF
  let (x, z) := load (ld w)
  let can ← mkCase "canonical" z ((canonical x).ops z.size)
    ((List.range 64).map fun i => Lin.var (z.size + i))
    ((List.range 64).map fun i => Fin.ofNat q (w.val / 2 ^ i % 2))
  let draw := gen 9 ((List.range 5).mapM fun _ => uniformF)
  let (xl, z) := load (draw.mapM ld)
  let dc := drawFC fun k => xl.getD k 0
  let co ← mkCase "draw" z (dc.main.ops z.size) (List.ofFn (dc.main.output z.size))
    (rVals (challengeOfDraw fun k : Fin 5 => draw.getD k 0))
  let condEq (name : String) (b x y : Fin q) (holds : Bool) : Except String Json := do
    let (bxy, z) := load (do pure (← ld b, ← ld x, ← ld y))
    mkCase name z ((condEqCircuit bxy.1 bxy.2.1 bxy.2.2).main.ops z.size) [] [] holds
  let u := gen 8 uniformF
  let ce0 ← condEq "cond_eq_off" 0 u (u + 1) true
  let ce1 ← condEq "cond_eq_on" 1 u u true
  let ce2 ← condEq "cond_eq_fail" 1 u (u + 1) false
  pure [bit, iz0, iz1, sel, can, co, ce0, ce1, ce2]

def extCases : Except String (List Json) := do
  let es := gen 5 (uniformEs 12)
  let a := es.getD 0 0
  let b := es.getD 1 0
  let ((x, y), z) := load (do pure (← ldE a, ← ldE b))
  let m ← mkCase "e_mul" z ((eMul nr x y).ops z.size) (eOuts ((eMul nr x y).output z.size))
    (eVals (a * b))
  let inputs := (List.range 3).map fun i => Fin.ofNat q (1000 + i)
  let (xs, z) := load (inputs.mapM ld)
  let tag : Fin q × Fin q := (Fin.ofNat q 11, Fin.ofNat q 12)
  let hc := hashFC (rootForms tag) xs 2
  let h ← mkCase "sponge_hash" z (hc.main.ops z.size) (hc.main.output z.size)
    (Duplex.hash Duplex.v1 tag inputs 2)
  let pt := es.getD 2 0
  let cs := es.drop 3 |>.take 5
  let ((xf, csf), z) := load (do pure (← ldE pt, ← cs.mapM ldE))
  let hn := hornerFC nr xf csf
  let ho ← mkCase "horner" z (hn.main.ops z.size) (eOuts (hn.main.output z.size))
    (eVals (UPoly.eval pt ⟨cs⟩))
  pure [m, h, ho]

def sumCheckCases : Except String (List Json) := do
  let es := gen 6 (uniformEs 24)
  let msv : Fin 2 → List E := fun i => (es.drop (4 * i.val)).take 4
  let ρv : Fin 2 → E := fun i => es.getD (8 + i.val) 0
  let c₀v := es.getD 10 0
  let ((ms, ρ, c₀), z) := load (do
    let ms ← (List.finRange 2).mapM fun i => (msv i).mapM ldE
    let ρ ← ldFnE ρv
    let c₀ ← ldE c₀v
    pure (fun i : Fin 2 => ms.getD i [], ρ, c₀))
  let ch := chainFC nr c₀ (List.ofFn fun i => (ms i, ρ i))
  let rc ← mkCase "round_chain" z (ch.main.ops z.size) (eOuts (ch.main.output z.size))
    (eVals (roundClaim msv ρv c₀v 2 le_rfl))
  let αv : Fin 3 → E := fun j => es.getD (11 + j.val) 0
  let βv : Fin 3 → E := fun j => es.getD (14 + j.val) 0
  let ((α, β), z) := load (do pure (← ldFnE αv, ← ldFnE βv))
  let e := eqFC nr (List.ofFn fun j => (α j, β j))
  let eq ← mkCase "eq" z (e.main.ops z.size) (eOuts (e.main.output z.size))
    (eVals (Protocols.eqVal αv βv))
  let tv : Fin 6 → E := fun j => es.getD (17 + j.val) 0
  let (t, z) := load (ldFnE tv)
  let tab := eqVecFC nr 6 t
  let tb ← mkCase "eq_table" z (tab.main.ops z.size)
    ((tab.main.output z.size).flatMap eOuts) ((eqVec tv).toList.flatMap eVals)
  pure [rc, eq, tb]

def ringCases : Except String (List Json) := do
  let (xv, yv) := gen 7 (do pure (← uniform, ← uniform))
  let ((x, y), z) := load (do pure (← ldR xv, ← ldR yv))
  let rm ← mkCase "ring_mul" z ((ringMul x y).ops z.size) (rOuts ((ringMul x y).output z.size))
    (rVals (xv * yv))
  pure [rm]

/-- Each file's theorems: the targets of `tests/Exec/ExecGadgets.lean` its cases exercise. -/
def fileTheorems : List (String × List String) :=
  [("field", ["bitGadget", "isZeroGadget", "selectGadget", "canonical64", "drawSampler",
      "andThenSequence", "condEqGadget"]),
    ("ext", ["eMulGadget", "spongeHash", "hornerGadget"]),
    ("sumcheck", ["roundChain", "eqGadget", "eqTableGadget"]),
    ("ring", ["ringMulGadget"])].map fun (f, ts) =>
      (f, ts.map (s!"ProtogaLattice.Tests.ExecGadgets.{·}"))

/-- Every theorem a circuit vector file names; `tests/Exec/ExecGadgets.lean` checks each exists. -/
def allTheorems : List String :=
  fileTheorems.flatMap (·.2)

def files : Except String (List (String × String)) := do
  let field ← fieldCases
  let ext ← extCases
  let sc ← sumCheckCases
  let ring ← ringCases
  let file (name : String) (cases : List Json) : String × String :=
    let theorems := ((fileTheorems.lookup name).getD []).map Json.str
    (s!"{name}.json", render [("schema", Json.str s!"pgl-vectors/circuit/{name}/v2"),
      ("q", Json.str (toString q)), ("N", toJson N), ("nonresidue", toJson nr),
      ("theorems", Json.arr theorems.toArray), ("count", toJson cases.length)] cases)
  pure [file "field" field, file "ext" ext, file "sumcheck" sc, file "ring" ring]

def run (args : List String) : IO UInt32 := do
  let dir : System.FilePath ← match args with
    | [] => pure "../vectors/circuit"
    | [d] => pure d
    | _ => do
      IO.eprintln "usage: lake exe pgl-circuit-vectors [DIR]"
      return 2
  match files with
  | .error e =>
    IO.eprintln s!"circuit vectors: {e}"
    return 1
  | .ok fs =>
    IO.FS.createDirAll dir
    for (name, content) in fs do
      IO.FS.writeFile (dir / name) content
      IO.println s!"wrote {dir / name}"
    return 0

end ProtogaLattice.Export.Circuit
