import ProtogaLattice.Implementation.Nebula.Circuit.MemorySize
import ProtogaLattice.Spec.Parameters.Memory
import ProtogaLattice.Implementation.Nebula.Circuit.FreeApp
import ProtogaLattice.Implementation.Nebula.Circuit.FirstPlan

/-!
# The memory block's columns by kind

`lake env lean --run scripts/memory_census.lean` prints the memory block's own columns by kind
under DR-030's layout, its rows and an upper bound on its matrix entries, for a block of a
segment's `N` Nebula steps (DR-033, item 7): SuperNeo's WASM Micro and Small, one step each, and
Starstream's interleaving segment of 8 (DR-029, S4) with two state words, and Small with
Starstream's 47 (DR-030, H7b2) and the interleaving segment with 37, as Lean compiles the block
(`zeroCircuit`). On the first test plan's block of two steps it checks its columns and rows against
Lean's `MemoryApp.blockColumns` and `MemoryApp.blockRows`, whose `List.sum` overflows the
interpreter's stack at the WASM sizes. `paper/checks/hybrid_costs.py` copies the printed counts.

The counts are Lean's lists. A column's kind is read from its row's form, in `smallLanes` below.
* Bits, 1 lane each: the operation and scan slots' words, the timestamp and segment bits.
* `cnt_j`, at most `B_ops`, in its balanced-ternary digits.
* Field values, one ring element each: the product words, the start words, the gated write
  stamps, the fixed words, the sponge's columns, and the column of every product that
  `exprCircuit` writes (DR-032: a check with one product is one row and no column).
-/

open ProtogaLattice.Exec.Memory ProtogaLattice.Protocols.Memory ProtogaLattice.Params

namespace MemoryCensus

def sumL (xs : List ℕ) : ℕ := xs.foldl (· + ·) 0

/-- Balanced-ternary digits of the values of absolute value at most `n`. -/
def digits (n : ℕ) : ℕ := Id.run do
  let mut w := 1
  while (3 ^ w - 1) / 2 < n do w := w + 1
  return w

/-- Variable terms of the linear form an expression leaves once its products are columns,
counted with repeats, and one more for a constant. -/
def terms : Expr → ℕ
  | .var _ => 1
  | .const _ => 1
  | .add a b => terms a + terms b
  | .mul (.const _) b => terms b
  | .mul a (.const _) => terms a
  | .mul _ _ => 1

/-- Entries of an expression's rows: each product's row `x · y = v`, then the row itself. An upper
bound, since terms repeat. A row with no column (`zeroCols e = 0`) is its one row, its factors'
terms and the row's other terms. -/
def productEntries : Expr → ℕ
  | .var _ => 0
  | .const _ => 0
  | .add a b => productEntries a + productEntries b
  | .mul (.const _) b => productEntries b
  | .mul a (.const _) => productEntries a
  | .mul a b => productEntries a + productEntries b + (terms a + terms b) + 1

/-- The factors' terms of an expression's products. -/
def factorTerms : Expr → ℕ
  | .mul a b => terms a + terms b
  | .add a b => factorTerms a + factorTerms b
  | _ => 0

def rowEntries (e : Expr) : ℕ :=
  if zeroCols e = 0 then factorTerms e + terms e + 2 else productEntries e + terms e + 2

/-- A block's own columns but the application's words, as ring elements of DR-030 (`aligned` and
`lanes`) and as today's columns (`columns`, one ring element each, DR-010), with its rows and
entries. A block of `n` steps has each step's memory words but the later steps' input carries, the
two state digests and each step's three chains, `η` and rows. -/
structure Count where
  aligned : ℕ
  lanes : ℕ
  columns : ℕ
  rows : ℕ
  entries : ℕ

def Count.elements (c : Count) : ℕ := c.aligned + (c.lanes + 63) / 64

def census (p : Geometry) (n : ℕ) (app : PortApp p) : Count := Id.run do
  let checks : Checks := Rows.bitChecks p ++ Rows.armChecks p ++
    (List.finRange p.bOps).flatMap (Rows.slotChecks p) ++
    (List.finRange p.bScan).flatMap (Rows.scanChecks p) ++ Rows.closeChecks p
  -- Words: bits, the counters, and field values (product, factor and fixed words), each step's but
  -- the later steps' input carries.
  let bits := p.bOps * Words.opWords p + 2 * p.bScan * p.scanWidth + p.wTs + p.segWidth
  let cntLanes := p.bOps * digits p.bOps
  let fieldWords := n * (Words.memoryCount p - bits - p.bOps) - (n - 1) * 42
  -- The sponge's columns and rows: the two state digests, and each step's three chains and η, as
  -- `MemorySize` sizes them.
  let prods (bs : List (List Expr)) := sumL (bs.map fun b => sumL (b.map products))
  let chunks (bs : List (List Expr)) := sumL (bs.map fun b => (b.length + 12) / 12)
  let states := [MemoryApp.stateBlocks p app (Words.appIn p) Words.carryIn,
    MemoryApp.stateBlocks p app (Words.appOut p app.toAppShape) Words.carryOut]
  let step := [MemoryApp.chainBlocks .ops 0 (MemoryApp.opsLanes p),
    MemoryApp.chainBlocks .mem 4 (MemoryApp.scanLanes p fun j => Words.initial p j 0),
    MemoryApp.chainBlocks .mem 8 (MemoryApp.scanLanes p fun j => Words.final p j 0),
    MemoryApp.etaBlocks p]
  let cols (bs : List (List (List Expr))) := sumL (bs.map fun b => prods b + 150 * chunks b)
  let spongeCols := cols states + n * (cols step + 300)
  let spongeRows := spongeCols + (2 + 3 * n) * 4 + 3 * n
  -- The permutation's 150 columns at 63 entries a column, as for F' (DR-029, S4, inferred).
  let spongeEntries := 150 * 63 * (sumL (states.map chunks) + n * sumL (step.map chunks))
  let mut c : Count :=
    ⟨fieldWords + spongeCols, n * (bits + cntLanes), fieldWords + n * (bits + p.bOps) + spongeCols,
      spongeRows, spongeEntries⟩
  for (_, es) in checks do
    -- The products `exprCircuit` writes, one field value and one row each: those of the rows with
    -- columns, each step's.
    let k := sumL (es.map zeroCols)
    c := ⟨c.aligned + n * k, c.lanes, c.columns + n * k, c.rows + n * (es.length + k),
      c.entries + n * sumL (es.map rowEntries)⟩
  return c

def report (name : String) (p : Geometry) (app : PortApp p) : IO Count := do
  let c := census p p.n app
  IO.println s!"{name}: r {p.r} μ {p.μ} B_ops {p.bOps} B_scan {p.bScan} n {p.n} S_max {p.sMax}, a block of {p.n} steps"
  IO.println s!"  aligned {c.aligned} lanes {c.lanes} elements {c.elements} columns {c.columns} rows {c.rows} entries {c.entries}"
  return c

/-- The application's words of a block of `n` steps: `n + 1` states and each step's private words. -/
def appWords (n : ℕ) (a : AppShape) : ℕ := (n + 1) * a.width + n * a.aux

/-- The census against Lean's sizes on the first test plan's block of its segment's two steps, with
its application's words and each step's application rows. -/
def checkFirstPlan : IO Unit := do
  let p := FirstPlan.geometry
  let app := FirstPlan.app
  let n := p.n
  let c := census p n app
  let appRows := Rows.appRows p app
  let cols := c.columns + appWords n app.toAppShape + n * sumL (appRows.map zeroCols)
  let rows := c.rows + n * sumL (appRows.map fun e => zeroCols e + 1)
  if cols != MemoryApp.blockColumns p app n || rows != MemoryApp.blockRows p app n then
    throw (IO.userError s!"the census gives {cols} columns and {rows} rows on the first plan, Lean {MemoryApp.blockColumns p app n} and {MemoryApp.blockRows p app n}")
  IO.println s!"first plan, {n} steps: {cols} columns and {rows} rows, as Lean's MemoryApp.blockColumns and blockRows"

end MemoryCensus

open MemoryCensus in
def main : IO Unit := do
  checkFirstPlan
  -- SuperNeo's Micro and Small (Spec.Parameters.Memory `WasmSize`), one step a segment, and the
  -- interleaving segment of 8 (DR-029, S4).
  for (name, size) in [("micro", WasmSize.micro), ("small", WasmSize.small)] do
    discard <| report name size.geometry (freeApp _ 2 (by decide))
  let inter := interleaving
  discard <| report "interleaving" inter (freeApp inter 2 (by decide))
  -- The blocks `pgl-memory-package small 47` and `pgl-memory-package interleaving 37` emit: their
  -- own columns are the census's and the application's words, field values, and their rows the
  -- census's.
  let block (name : String) (p : Geometry) (app : PortApp p) : IO Unit := do
    let c ← report name p app
    let words := appWords p.n app.toAppShape
    IO.println s!"  the block: own columns {c.columns + words} rows {c.rows}, aligned {c.aligned + words} elements {c.elements + words}"
  block "small, 47 state words" WasmSize.small.geometry (freeApp _ 47 (by decide))
  block "interleaving, 37 state words" inter (freeApp inter 37 (by decide))
