import ProtogaLattice.Implementation.Export.Circuits.BlockPackage
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Next
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.CloseComplete
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.CloseSize
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.SegmentCloseSpans
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Size
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.FirstPlan
import ProtogaLattice.Proofs.Nebula.Circuit.WholeRun.RunComplete

/-!
# `vectors/memory_run/`: the whole-run step and close blocks, and the first plan's honest run

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. Lean emits the
whole-run step block (`Exec.Memory.WholeRun.RunBlock.block`) and close block
(`Exec.Memory.WholeRun.CloseBlock.block`) of a geometry with an application, each with its CCS,
its prover's recipes and the forms of its next state. Neither block takes the plan's images.

* The first test plan (`Implementation.Nebula.Circuit.FirstPlan`) with its two-word machine, into
  `vectors/memory_run/`: the step block of the plan's `N = 2` steps and the close block, and an
  honest run of the plan's program `loadi 5; store 0; load 0; halt` from the start carry, two step
  blocks and the close, whose claim holds the plan's `D_init`. `vectors/memory_run_check.py`
  compresses the binary files and checks them.
* A named geometry's step block of `n` steps, close block or DR-038's segment close block
  (`MemoryPackage.named`), with the free application of `width` state words, into `step/`, `close/`
  or `segment_close/` of any directory and without a run.
* A trace-selected WASM geometry (`MemoryPackage.automaticGeometry`), with the free application of
  `width` state words: its step block of one step into `step/` and its close block into `close/`,
  the cells compiled by `MemoryPackage.sparseBlockCells`.

The files:
* `step_ccs.bin`, `close_ccs.bin`: `ccsWords` of the block's cells (`MemoryApp.blockCells`), its
  rows compiled on its own rows and local columns, in a CCS of a power of two of rows and columns
  (`MemoryPackage.cellsCCS`).
* `step_witness.bin`, `close_witness.bin`: the prover's batches of the block's checks,
  `Export.Package.encBatches`' encoding, on the block's local columns. The first starts after the
  witness words.
* `step_next.bin`, `close_next.bin`: the four forms of `z_{i+1}` on the block's local columns
  (`RunBlock.nextForms`, `CloseBlock.nextForms`), each as `Export.Package.encLin` writes a form.
* `step0.bin`, `step1.bin`, `close.bin`, the first plan's: the run's local assignments, one per IVC
  step: `1`, `z_i`, `z_{i+1}`, the block's witness words and the checks' columns.
* `memory_run_v1.json`, the first plan's: the geometry, the images and their `D_init`, each block's
  word layout, checks and sizes, and the run's start words, each Nebula step's input and output
  state digests and carries, each block's states, and the close's states and the statement it
  claims.
* `joined_pad.bin`, the first plan's, with `joined_pad.json`: the step block's cells joined to a
  copy a step of the one row `pad · pad = pad` on operation slot 0's pad (`RunBlock.joinCells` of
  `MemoryApp.padCells`), in `cellWords`' encoding: each matrix's cell count, then each cell's row,
  column and value. Rust's joined attachment must give them cell for cell.
* A named or automatic block writes `ccs.bin`, `witness.bin` and `next.bin`, with
  `step_<name>.json` into `step/`, `close_<name>.json` into `close/` or `segment_close_<name>.json`
  into `segment_close/`, since Rust loads a block's files by these names.

Each block's JSON gives the runs of its own columns by span, those of Lean's spans of the block
(`RunBlock.spans`, `CloseBlock.spans`, `SegmentClose.spans`), on which every `lane` column is a bit
in every valid witness (`RunBlock.spans_fit`, `CloseBlock.spans_fit`, `SegmentClose.spans_fit`), so Rust reads the layout of the block's
columns from here and does not compute it.

Like the other exporters, this module is untrusted glue, except where a theorem below says
otherwise. The run's step words are `RunHonest.witness`'s (`fastStepWords_eq`) on the carries of
`RunHonest.carries` (`fastCarries_eq`), assembled by `RunBlock.assemble`; the close's words are
`CloseBlock.honestWords`. Compiled, reading entry `i` of a `![…]` vector takes time exponential in
`i`, and a function digest recomputes its chain at each read, so the emitter reads the carries and
the proposal into arrays (`memoRunCarry`, `memoProposal`) and the step witness's carry words from
lists (`listWitness`), each proved equal to what it replaces. The checks' columns come from
`fillArr`, which is not proved equal to `fill`. Before it writes, the emitter checks every row of each
block on the run, that the forms of `z_{i+1}` give each block's next state, that each block starts
at the state the one before it ends at, the first at the start carry's, and that the assignment's
`z_{i+1}`, every 64th witness word and the last are those of `RunBlock.blockWitness` and
`CloseBlock.honestWitness` (`sampled`). A failed check writes no file.
-/

namespace ProtogaLattice.Export.MemoryRun

open Lean (Json toJson)
open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Memory
open ProtogaLattice.Exec.Memory.WholeRun
open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Export.Package
open ProtogaLattice.Export.MemoryPackage (Built automaticGeometry cellWords cellsCCS cellsJson
  geometryJson named digestList runsJson sparseBlockCells spanName tiles)
open Fin.CommRing

local notation "Q" => Params.v1Modulus

/-! ## The blocks -/

/-- The step block's operations, from where its checks start. -/
def stepOps (p : Geometry) (app : PortApp p) (n : ℕ) : List (Op Q) :=
  (RunBlock.program p app n).main.ops (RunBlock.checksStart p app n)

/-- The close block's operations, from where its checks start. -/
def closeOps (p : Geometry) (app : PortApp p) : List (Op Q) :=
  (CloseBlock.program p app).main.ops (CloseBlock.checksStart p app)

/-- A block of `words` witness words and the checks `os`, so that the emitter computes them once. -/
def blockOf (words : ℕ) (os : List (Op Q)) : Block Q 4 := ⟨words + width os, rows os⟩

example (p : Geometry) (app : PortApp p) (n : ℕ) :
    blockOf (RunBlock.wordCount p app n) (stepOps p app n) = RunBlock.block p app n := rfl

example (p : Geometry) (app : PortApp p) :
    blockOf (CloseWords.count p app.width) (closeOps p app) = CloseBlock.block p app := rfl

/-- DR-038's segment close block's operations, from where its checks start. -/
def segmentCloseOps (p : Geometry) (app : PortApp p) : List (Op Q) :=
  (SegmentClose.program p app).main.ops (SegmentClose.checksStart p app)

example (p : Geometry) (app : PortApp p) :
    blockOf (SegmentWords.count p app.width) (segmentCloseOps p app) = SegmentClose.block p app :=
  rfl

/-- A block's package from its operations and the forms of `z_{i+1}`, its cells compiled by
`compile`, once every batch's Poseidon2 is `v1`. -/
def build (t0 : ℕ) (what : String) (B : Block Q 4) (os : List (Op Q)) (next : List (Lin Q))
    (compile : Block Q 4 → CellBlock Q) : IO (Option Built) := do
  unless permsAreV1 os do
    IO.eprintln s!"memory run: a batch's Poseidon2 in the {what} is not v1"
    return none
  let cells := compile B
  let batches := encBatches os
  say t0 (s!"{what}: {B.k} own columns, {B.rows.length} rows, {os.length} operations, " ++
    s!"{batches.length} witness words")
  let size := padded (max B.rows.length B.width)
  return some ⟨B, cells, size, cellsCCS size cells, batches, next⟩

/-- Writes the block's `ccs.bin`, `witness.bin` and `next.bin` into `dir`, each name after
`stem`. -/
def write (b : Built) (dir : System.FilePath) (stem : String) : IO Unit := do
  IO.FS.createDirAll dir
  IO.FS.writeBinFile (dir / s!"{stem}ccs.bin") (ccsBytes b.ccs)
  writeWords (dir / s!"{stem}witness.bin") b.batches
  writeWords (dir / s!"{stem}next.bin") (b.next.flatMap encLin)

/-- The step block of `n` steps of `p` with `app`. -/
def buildStep (t0 : ℕ) (p : Geometry) (app : PortApp p) (n : ℕ)
    (compile : Block Q 4 → CellBlock Q := MemoryApp.blockCells) : IO (Option Built) :=
  build t0 s!"step block of {n} steps" (blockOf (RunBlock.wordCount p app n) (stepOps p app n))
    (stepOps p app n) (List.ofFn (RunBlock.nextForms p app n)) compile

/-- The close block of `p` with `app`. -/
def buildClose (t0 : ℕ) (p : Geometry) (app : PortApp p)
    (compile : Block Q 4 → CellBlock Q := MemoryApp.blockCells) : IO (Option Built) :=
  build t0 "close block" (blockOf (CloseWords.count p app.width) (closeOps p app))
    (closeOps p app) (List.ofFn (CloseBlock.nextForms p app)) compile

/-- The segment close block of `p` with `app`. -/
def buildSegmentClose (t0 : ℕ) (p : Geometry) (app : PortApp p)
    (compile : Block Q 4 → CellBlock Q := MemoryApp.blockCells) : IO (Option Built) :=
  build t0 "segment close block" (blockOf (SegmentWords.count p app.width) (segmentCloseOps p app))
    (segmentCloseOps p app) (List.ofFn (SegmentClose.nextForms p app)) compile

/-- The step's word regions in order, each its name, first word and length (`RunWords`). -/
def stepRegions (p : Geometry) (a : AppShape) : List (String × ℕ × ℕ) :=
  [("carry_in", RunWords.carryIn 0, 28), ("carry_out", RunWords.carryOut 0, 28),
    ("proposal", RunWords.proposal 0, 8), ("is_open", RunWords.isOpen, 1),
    ("open_inverse", RunWords.openInverse, 1), ("eta_fresh", RunWords.etaFresh 0, 3),
    ("seen_prev", RunWords.seenPrev 0, 4), ("ops", RunWords.op p 0 0, p.bOps * Words.opWords p),
    ("ts_bits", RunWords.tsBits p 0, p.wTs), ("ops_products", RunWords.opsProducts p 0 0, 6 * p.bOps),
    ("cnt", RunWords.cnt p 0, p.bOps), ("start", RunWords.start p 0 0, 6),
    ("gated_wt", RunWords.gatedWt p 0, p.bOps), ("app_in", RunWords.appIn p 0, a.width),
    ("app_out", RunWords.appOut p a 0, a.width), ("aux", RunWords.aux p a 0, a.aux)]

/-- The close's word regions in order (`CloseWords`). -/
def closeRegions (p : Geometry) (width : ℕ) : List (String × ℕ × ℕ) :=
  [("carry", 0, 28), ("initial", CloseWords.slot p 0 0, CloseWords.slots p * p.scanWidth),
    ("final", CloseWords.slot p 1 0, CloseWords.slots p * p.scanWidth),
    ("products", CloseWords.product p 0 0, 6 * CloseWords.slots p),
    ("seen", CloseWords.seen p 0 0, 8 * p.n), ("app", CloseWords.app p 0, width)]

/-- The segment close's word regions in order: the close's, then the handoff chain digests and the
two step-count decompositions (`SegmentWords`). -/
def segmentCloseRegions (p : Geometry) (width : ℕ) : List (String × ℕ × ℕ) :=
  closeRegions p width ++ [("handoff", SegmentWords.handoff p width 0 0, 4 * p.n),
    ("idx_low", SegmentWords.low p width 0, p.wTs), ("idx_high", SegmentWords.high p width 0, p.wTs)]

/-- The runs of a block's own columns by span, each its span, first local column and length. Own
column `j` is local column `9 + j`. -/
def spanRunsOf (spans : List Span) : List (String × ℕ × ℕ) :=
  (spans.foldl (fun (acc : List (String × ℕ × ℕ) × ℕ) s =>
    match acc.1 with
    | (name, start, len) :: rest =>
      if name = spanName s then ((name, start, len + 1) :: rest, acc.2 + 1)
      else ((spanName s, acc.2, 1) :: acc.1, acc.2 + 1)
    | [] => ([(spanName s, acc.2, 1)], acc.2 + 1)) ([], 9)).1.reverse

example (p : Geometry) (app : PortApp p) (n : ℕ) :
    RunBlock.spansOf p n (blockOf (RunBlock.wordCount p app n) (stepOps p app n)).k =
      RunBlock.spans p app n := rfl

example (p : Geometry) (app : PortApp p) :
    CloseBlock.spansOf p (blockOf (CloseWords.count p app.width) (closeOps p app)).k =
      CloseBlock.spans p app := rfl

example (p : Geometry) (app : PortApp p) :
    CloseBlock.spansOf p (blockOf (SegmentWords.count p app.width) (segmentCloseOps p app)).k =
      SegmentClose.spans p app := rfl

/-- Says how many own columns a block's spans put on one lane and on a field value's 41, and the
ring elements they take with `F'`'s at v1 (`spanElements` from `Circuit.v1LaneFirstColumn`), of
`2^19`. -/
def sayElements (t0 : ℕ) (what : String) (spans : List Span) : IO Unit :=
  say t0 (s!"{what} spans: {spans.count .lane} lane and {spans.count .field} field columns; " ++
    s!"with F' they take {spanElements 64 41 Circuit.v1LaneFirstColumn spans} of {2 ^ 19} " ++
    "ring elements")

/-- The block's sizes. -/
def sizesJson (b : Built) : Json :=
  Json.mkObj [("size", toJson b.size), ("own_columns", toJson b.block.k),
    ("used_rows", toJson b.block.rows.length), ("width", toJson b.block.width),
    ("ccs_words", toJson (ccsWordCount b.ccs)), ("witness_words", toJson b.batches.length)]

/-- The step block: its word layout, its regions, the runs of its own columns by span, its checks'
columns and rows in order (`RunBlock.checkColumns`, `RunBlock.checkRows`) and its sizes. -/
def stepJson (p : Geometry) (app : PortApp p) (n : ℕ) (b : Built) : Json :=
  let a := app.toAppShape
  Json.mkObj [
    ("layout", Json.mkObj [("count", toJson (RunWords.count p a)), ("steps", toJson n),
      ("block_count", toJson (RunBlock.wordCount p app n)), ("carry_words", toJson 28),
      ("memory_count", toJson (RunWords.memoryCount p)), ("op_words", toJson (Words.opWords p)),
      ("app_width", toJson a.width), ("app_aux", toJson a.aux), ("word_column", toJson 9),
      ("checks_start", toJson (RunBlock.checksStart p app n))]),
    ("regions", runsJson "name" (stepRegions p a)),
    ("spans", runsJson "span" (spanRunsOf (RunBlock.spansOf p n b.block.k))),
    ("checks", Json.mkObj [("columns", toJson (RunBlock.checkColumns p app n)),
      ("rows", toJson (RunBlock.checkRows p app n))]),
    ("block", sizesJson b)]

/-- The close block: its word layout, its regions, the runs of its own columns by span, its checks'
columns and rows (`CloseBlock.checkColumns`, `CloseBlock.checkRows`) and its sizes. -/
def closeJson (p : Geometry) (app : PortApp p) (b : Built) : Json :=
  Json.mkObj [
    ("layout", Json.mkObj [("count", toJson (CloseWords.count p app.width)),
      ("slots", toJson (CloseWords.slots p)), ("scan_width", toJson p.scanWidth),
      ("memory_count", toJson (CloseWords.memoryCount p)), ("app_width", toJson app.width),
      ("word_column", toJson 9), ("checks_start", toJson (CloseBlock.checksStart p app))]),
    ("regions", runsJson "name" (closeRegions p app.width)),
    ("spans", runsJson "span" (spanRunsOf (CloseBlock.spansOf p b.block.k))),
    ("checks", Json.mkObj [("columns", toJson (CloseBlock.checkColumns p app)),
      ("rows", toJson (CloseBlock.checkRows p app))]),
    ("block", sizesJson b)]

/-- The segment close block: its word layout, its regions, the runs of its own columns by span, its
checks' columns and rows (`SegmentClose.checkColumns`, `SegmentClose.checkRows`) and its sizes. -/
def segmentCloseJson (p : Geometry) (app : PortApp p) (b : Built) : Json :=
  Json.mkObj [
    ("layout", Json.mkObj [("count", toJson (SegmentWords.count p app.width)),
      ("close_count", toJson (CloseWords.count p app.width)),
      ("slots", toJson (CloseWords.slots p)), ("scan_width", toJson p.scanWidth),
      ("memory_count", toJson (CloseWords.memoryCount p)), ("app_width", toJson app.width),
      ("word_column", toJson 9), ("checks_start", toJson (SegmentClose.checksStart p app))]),
    ("regions", runsJson "name" (segmentCloseRegions p app.width)),
    ("spans", runsJson "span" (spanRunsOf (CloseBlock.spansOf p b.block.k))),
    ("checks", Json.mkObj [("columns", toJson (SegmentClose.checkColumns p app)),
      ("rows", toJson (SegmentClose.checkRows p app))]),
    ("block", sizesJson b)]

/-- The theorems that the step block's files rest on. -/
def stepTheorems : List String :=
  ["ProtogaLattice.Exec.Memory.WholeRun.RunBlock.block_sound",
    "ProtogaLattice.Exec.Memory.WholeRun.RunBlock.block_complete",
    "ProtogaLattice.Exec.Memory.WholeRun.RunBlock.block_refines",
    "ProtogaLattice.Exec.Memory.WholeRun.RunBlock.nextForms_eval",
    "ProtogaLattice.Exec.Memory.WholeRun.RunBlock.block_sized",
    "ProtogaLattice.Exec.Memory.WholeRun.RunBlock.spans_fit",
    "ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joined_fitsSpans",
    "ProtogaLattice.Exec.Memory.WholeRun.RunBlock.v1LaneFits_joined",
    "ProtogaLattice.Tests.ExecMemory.v1LaneRunJoined"]

/-- The theorems that the close block's files rest on. -/
def closeTheorems : List String :=
  ["ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.block_sound",
    "ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.block_complete",
    "ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.block_refines",
    "ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.nextForms_eval",
    "ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.v1Lane_sound",
    "ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.block_sized",
    "ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.spans_fit",
    "ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.v1LaneFits_spans"]

/-- The theorems that the segment close block's files rest on. -/
def segmentCloseTheorems : List String :=
  ["ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.block_sound",
    "ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.block_complete",
    "ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.block_refines",
    "ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.nextForms_eval",
    "ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.block_sized",
    "ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.spans_fit",
    "ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.v1LaneFits_spans"]

/-- The theorems that an automatic geometry's blocks also rest on: the geometry's validation and
the cells' sparse compilation. -/
def automaticTheorems : List String :=
  ["ProtogaLattice.Export.MemoryPackage.automaticGeometry_valid",
    "ProtogaLattice.Export.MemoryPackage.sparseBlockCells_eq"]

/-! ## A named or automatic geometry's blocks -/

/-- Emits the step block of `n` steps of `p` with `app` into `dir/step/`, with `step_<name>.json`,
its cells compiled by `compile` and its theorems `stepTheorems` and then `extra`. -/
def emitStep (name : String) (p : Geometry) (app : PortApp p) (n : ℕ) (dir : System.FilePath)
    (compile : Block Q 4 → CellBlock Q := MemoryApp.blockCells) (extra : List String := []) :
    IO UInt32 := do
  let t0 ← IO.monoMsNow
  unless tiles (stepRegions p app.toAppShape) (RunWords.count p app.toAppShape) do
    IO.eprintln "memory run: the step's regions do not tile its words"
    return 1
  let some b ← buildStep t0 p app n compile | return 1
  unless b.block.k = RunBlock.blockColumns p app n ∧
      b.block.rows.length = RunBlock.blockRows p app n do
    IO.eprintln "memory run: the step block's sizes are not RunBlock.block_sized's"
    return 1
  write b (dir / "step") ""
  let info := Json.mkObj [
    ("schema", Json.str "pgl-vectors/memory_run/step/v1"), ("name", Json.str name),
    ("files", Json.mkObj [("ccs", Json.str "ccs.bin"), ("witness", Json.str "witness.bin"),
      ("next", Json.str "next.bin")]),
    ("geometry", geometryJson p), ("step", stepJson p app n b),
    ("theorems", toJson (stepTheorems ++ extra))]
  IO.FS.writeFile (dir / "step" / s!"step_{name}.json") (info.pretty ++ "\n")
  say t0 (s!"wrote step/ccs.bin ({ccsWordCount b.ccs} words), step/witness.bin, step/next.bin " ++
    s!"and step/step_{name}.json")
  sayElements t0 "step block" (RunBlock.spansOf p n b.block.k)
  return 0

/-- Emits the close block of `p` with `app` into `dir/close/`, with `close_<name>.json`, its cells
compiled by `compile` and its theorems `closeTheorems` and then `extra`. -/
def emitClose (name : String) (p : Geometry) (app : PortApp p) (dir : System.FilePath)
    (compile : Block Q 4 → CellBlock Q := MemoryApp.blockCells) (extra : List String := []) :
    IO UInt32 := do
  let t0 ← IO.monoMsNow
  unless tiles (closeRegions p app.width) (CloseWords.count p app.width) do
    IO.eprintln "memory run: the close's regions do not tile its words"
    return 1
  let some b ← buildClose t0 p app compile | return 1
  unless b.block.k = CloseWords.count p app.width + CloseBlock.checkColumns p app ∧
      b.block.rows.length = CloseBlock.checkRows p app do
    IO.eprintln "memory run: the close block's sizes are not CloseBlock.block_sized's"
    return 1
  write b (dir / "close") ""
  let info := Json.mkObj [
    ("schema", Json.str "pgl-vectors/memory_run/close/v1"), ("name", Json.str name),
    ("files", Json.mkObj [("ccs", Json.str "ccs.bin"), ("witness", Json.str "witness.bin"),
      ("next", Json.str "next.bin")]),
    ("geometry", geometryJson p), ("close", closeJson p app b),
    ("theorems", toJson (closeTheorems ++ extra))]
  IO.FS.writeFile (dir / "close" / s!"close_{name}.json") (info.pretty ++ "\n")
  say t0 (s!"wrote close/ccs.bin ({ccsWordCount b.ccs} words), close/witness.bin, " ++
    s!"close/next.bin and close/close_{name}.json")
  sayElements t0 "close block" (CloseBlock.spansOf p b.block.k)
  return 0

/-- Emits DR-038's segment close block of `p` with `app` into `dir/segment_close/`, with
`segment_close_<name>.json`. -/
def emitSegmentClose (name : String) (p : Geometry) (app : PortApp p) (dir : System.FilePath) :
    IO UInt32 := do
  let t0 ← IO.monoMsNow
  unless tiles (segmentCloseRegions p app.width) (SegmentWords.count p app.width) do
    IO.eprintln "memory run: the segment close's regions do not tile its words"
    return 1
  let some b ← buildSegmentClose t0 p app | return 1
  unless b.block.k = SegmentWords.count p app.width + SegmentClose.checkColumns p app ∧
      b.block.rows.length = SegmentClose.checkRows p app do
    IO.eprintln "memory run: the segment close block's sizes are not SegmentClose.block_sized's"
    return 1
  write b (dir / "segment_close") ""
  let info := Json.mkObj [
    ("schema", Json.str "pgl-vectors/memory_run/segment_close/v1"), ("name", Json.str name),
    ("files", Json.mkObj [("ccs", Json.str "ccs.bin"), ("witness", Json.str "witness.bin"),
      ("next", Json.str "next.bin")]),
    ("geometry", geometryJson p), ("segment_close", segmentCloseJson p app b),
    ("theorems", toJson segmentCloseTheorems)]
  IO.FS.writeFile (dir / "segment_close" / s!"segment_close_{name}.json") (info.pretty ++ "\n")
  say t0 (s!"wrote segment_close/ccs.bin ({ccsWordCount b.ccs} words), segment_close/witness.bin, " ++
    s!"segment_close/next.bin and segment_close/segment_close_{name}.json")
  sayElements t0 "segment close block" (CloseBlock.spansOf p b.block.k)
  return 0

/-! ## The joined cells' cross-check -/

example (p : Geometry) (app : PortApp p) (n : ℕ) :
    MemoryApp.joinOf (MemoryApp.blockCells (blockOf (RunBlock.wordCount p app n) (stepOps p app n)))
      (RunBlock.copies p app n (MemoryApp.padCells p)) =
      RunBlock.joinCells p app n (MemoryApp.padCells p) := rfl

/-- Writes the first plan's cross-check into `dir`: the joined cells of the pad's row, the step
block `b`'s cells and then the pad's copies after their used rows, a copy a step, as
`joined_pad.bin`, with `joined_pad.json`. -/
def writeJoined (b : Built) (dir : System.FilePath) : IO Unit := do
  let p := FirstPlan.geometry
  let pad := MemoryApp.padCells p
  let copies := RunBlock.copies p FirstPlan.app p.n pad
  let joined := MemoryApp.joinOf b.cells copies
  writeWords (dir / "joined_pad.bin") (cellWords joined)
  let info := Json.mkObj [
    ("schema", Json.str "pgl-vectors/memory_run/joined/v1"),
    ("files", Json.mkObj [("cells", Json.str "joined_pad.bin.xz")]),
    ("rule", Json.str ("the step block's cells as step_ccs.bin holds them, then a copy a " ++
      "step of one row pad * pad = pad on operation slot 0's pad, in matrices 0, 1 and 2: the " ++
      "row reads column 9 + 112 of a full step's view (Words.op), copy k reads that pad's " ++
      "word step.layout ops of step k in the block (RunWords.pull, then RunWords.chained), " ++
      "local column 9 + that word, on row k after the step block's used rows")),
    ("memory", Json.mkObj [("own_columns", toJson b.cells.k), ("used_rows", toJson b.cells.used)]),
    ("app", Json.mkObj [("own_columns", toJson pad.k), ("used_rows", toJson pad.used),
      ("cells", cellsJson pad), ("copies", toJson p.n)]),
    ("own_columns", toJson joined.k), ("used_rows", toJson joined.used),
    ("cell_counts", toJson ((List.finRange 4).map fun l => (joined.mats l).length)),
    ("theorems", toJson ["ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joinCells_joined",
      "ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joinCells_padCells",
      "ProtogaLattice.Exec.Memory.MemoryApp.padCells_reads",
      "ProtogaLattice.Exec.Memory.WholeRun.RunBlock.padCells_holds",
      "ProtogaLattice.Tests.ExecMemory.v1LaneRunJoined",
      "ProtogaLattice.Tests.ExecMemory.runFirstPlan"])]
  IO.FS.writeFile (dir / "joined_pad.json") (info.pretty ++ "\n")

/-! ## The first test plan's run -/

/-- The run's machine states: `(0, 0)`, after `loadi 5` `(1, 5)`, after `store 0` `(2, 5)`, after
`load 0` `(3, 5)`, and after `halt` `(3, 5)`. -/
def states : List Machine.State := [⟨0, 0⟩, ⟨1, 5⟩, ⟨2, 5⟩, ⟨3, 5⟩, ⟨3, 5⟩]

/-- The run's ports: each step fetches `ROM[pc]`; `store 0` writes `5` over `RAM[0] = 0`, and
`load 0` reads it back. -/
def steps : List (List (Option PortAccess)) :=
  [[some (Machine.fetch ⟨0, 0⟩ 23), Machine.dataPort ⟨0, 0⟩ 23 0],
    [some (Machine.fetch ⟨1, 5⟩ 2), Machine.dataPort ⟨1, 5⟩ 2 0],
    [some (Machine.fetch ⟨2, 5⟩ 1), Machine.dataPort ⟨2, 5⟩ 1 5],
    [some (Machine.fetch ⟨3, 5⟩ 0), Machine.dataPort ⟨3, 5⟩ 0 0]]

/-- The application words of state `i`. -/
def stateWordsAt (i : ℕ) : Fin 2 → F := (states.getD i ⟨0, 0⟩).words

/-- The memory before each step. -/
def machines : ℕ → Machine := machineAt FirstPlan.geometry (initialMachine FirstPlan.plan) steps

/-- The run's honest proposal: its ops root and its final memory root. -/
def proposal : Digest × Digest :=
  Protocols.Memory.WholeRun.honestProposal (context FirstPlan.plan) machines steps

/-- The run's scan: the memory before the first step and after the last. -/
def scan : Protocols.Memory.WholeRun.Scan :=
  Protocols.Memory.WholeRun.honestScan FirstPlan.geometry machines steps.length

/-- Call `i` of the run with proposal `prop`. -/
def callWith (prop : Digest × Digest) (i : ℕ) : Protocols.Memory.WholeRun.Call (Fin 2 → F) Digest :=
  ⟨prop, honestSlots FirstPlan.geometry (machines i) (steps.getD i []), stateWordsAt (i + 1)⟩

/-- The run's calls. -/
def call : ℕ → Protocols.Memory.WholeRun.Call (Fin 2 → F) Digest := callWith proposal

/-- The run's carries from the start carry (`RunHonest.carries`). -/
def carry : ℕ → RunCarry :=
  RunHonest.carries FirstPlan.geometry
    (Protocols.Memory.WholeRun.startCarry (context FirstPlan.plan)) call

/-- Step `k`'s witness words: `RunHonest.witness`'s, with the machine's idle flag `0`. -/
def stepWords (k : ℕ) : List F :=
  (RunHonest.witness FirstPlan.geometry (carry k) (call k) (a := FirstPlan.app.toAppShape)
    (stateWordsAt k) (stateWordsAt (k + 1)) fun _ => 0).runWords

/-! ### The same words, each computed once -/

theorem getD_ofFn {n : ℕ} (f : Fin n → F) : (fun k : Fin n => (Array.ofFn f).getD k 0) = f := by
  funext k
  simp [Array.getD_eq_getD_getElem?]

/-- A carry with each of its challenges, products and digests read once into an array. -/
def memoRunCarry (c : RunCarry) : RunCarry :=
  let eta := Array.ofFn c.eta
  let read := Array.ofFn c.read
  let write := Array.ofFn c.write
  let ops := Array.ofFn c.proposed.1
  let fs := Array.ofFn c.proposed.2
  let seen := Array.ofFn c.seenOps
  let opening := Array.ofFn c.opening
  ⟨c.idx, c.ts, fun k => eta.getD k 0, fun k => read.getD k 0, fun k => write.getD k 0,
    (fun k => ops.getD k 0, fun k => fs.getD k 0), fun k => seen.getD k 0, c.segment,
    fun k => opening.getD k 0⟩

theorem memoRunCarry_eq (c : RunCarry) : memoRunCarry c = c := by
  simp only [memoRunCarry, getD_ofFn]

/-- A proposal with its two digests read once into arrays. -/
def memoProposal (d : Digest × Digest) : Digest × Digest :=
  let ops := Array.ofFn d.1
  let fs := Array.ofFn d.2
  (fun k => ops.getD k 0, fun k => fs.getD k 0)

theorem memoProposal_eq (d : Digest × Digest) : memoProposal d = d := by
  simp only [memoProposal, getD_ofFn]

/-- The run's carries with proposal `prop`, each read once (`memoRunCarry`). -/
def fastCarries (prop : Digest × Digest) : ℕ → RunCarry
  | 0 => memoRunCarry (Protocols.Memory.WholeRun.startCarry (context FirstPlan.plan))
  | k + 1 => memoRunCarry (RunHonest.stepped FirstPlan.geometry (fastCarries prop k) (callWith prop k))

theorem fastCarries_eq : ∀ k, fastCarries (memoProposal proposal) k = carry k
  | 0 => memoRunCarry_eq _
  | k + 1 => by
    rw [fastCarries, memoRunCarry_eq, fastCarries_eq k, memoProposal_eq]
    rfl

/-- The run carry's 28 words as a list. -/
def runList (c : RunCarry) : List F :=
  [natWord c.idx, natWord c.ts, c.eta 0, c.eta 1, c.eta 2, c.read 0, c.read 1, c.read 2,
    c.write 0, c.write 1, c.write 2] ++ digestList' c.proposed.1 ++ digestList' c.proposed.2 ++
    digestList' c.seenOps ++ [natWord c.segment] ++ digestList' c.opening
where
  /-- A digest's four words. -/
  digestList' (d : Digest) : List F := [d 0, d 1, d 2, d 3]

theorem runList_eq (c : RunCarry) : runList c = List.ofFn (runVector c) := by
  simp [runList, runList.digestList', runVector, List.ofFn_succ]

/-- `RunHonest.stepCarry` as a list. -/
def stepCarryList (c : RunCarry) : List F :=
  [natWord c.segment, natWord c.idx, natWord c.ts, c.eta 0, c.eta 1, c.eta 2, c.read 0, c.read 1,
    c.read 2, c.write 0, c.write 1, c.write 2, 0, 0, 0, 0, 0, 0] ++
    runList.digestList' c.proposed.1 ++ runList.digestList' c.proposed.2 ++
    runList.digestList' c.seenOps ++ List.replicate 8 0 ++ runList.digestList' c.opening

theorem stepCarryList_getD (c : RunCarry) (i : Fin 42) :
    (stepCarryList c).toArray.getD i 0 = RunHonest.stepCarry c i := by
  have list : stepCarryList c = List.ofFn (RunHonest.stepCarry c) := by
    simp [stepCarryList, runList.digestList', RunHonest.stepCarry, List.ofFn_succ,
      List.replicate_succ]
  rw [list, Array.getD_eq_getD_getElem?, List.getElem?_toArray, List.getElem?_ofFn]
  simp

/-- `RunHonest.witness` with its carries' words read from lists (`stepCarryList`): compiled, reading
word `i` of the 42 words of `RunHonest.stepCarry` takes time exponential in `i`. -/
def listWitness (p : Geometry) {σ : Type} (c : RunCarry) (cl : Protocols.Memory.WholeRun.Call σ Digest)
    {a : AppShape} (appIn appOut : Fin a.width → F) (aux : Fin a.aux → F) : StepWitness p a :=
  let cin := (stepCarryList c).toArray
  let cout := (stepCarryList (RunHonest.stepped p c cl)).toArray
  let seen := (stepCarryList (RunHonest.opened p c cl)).toArray
  { RunHonest.witness p c cl appIn appOut aux with
    carryIn := fun i => cin.getD i 0
    carryOut := fun i => cout.getD i 0
    seenPrev := fun i => seen.getD (26 + i.val) 0 }

theorem listWitness_eq (p : Geometry) {σ : Type} (c : RunCarry)
    (cl : Protocols.Memory.WholeRun.Call σ Digest) {a : AppShape} (appIn appOut : Fin a.width → F)
    (aux : Fin a.aux → F) :
    listWitness p c cl appIn appOut aux = RunHonest.witness p c cl appIn appOut aux := by
  have read (d : RunCarry) :
      (fun i : Fin 42 => (stepCarryList d).toArray.getD i 0) = RunHonest.stepCarry d :=
    funext (stepCarryList_getD d)
  have seen : (fun i : Fin 12 =>
      (stepCarryList (RunHonest.opened p c cl)).toArray.getD (26 + i.val) 0) =
      fun i => RunHonest.stepCarry (RunHonest.opened p c cl) ⟨26 + i.val, by omega⟩ :=
    funext fun i => stepCarryList_getD _ ⟨26 + i.val, by omega⟩
  simp only [listWitness, read, seen]
  rfl

/-- Step `k`'s witness words from the carries and proposal read once. -/
def fastStepWords (prop : Digest × Digest) (k : ℕ) : List F :=
  (listWitness FirstPlan.geometry (fastCarries prop k) (callWith prop k)
    (a := FirstPlan.app.toAppShape) (stateWordsAt k) (stateWordsAt (k + 1)) fun _ => 0).runWords

theorem fastStepWords_eq (k : ℕ) : fastStepWords (memoProposal proposal) k = stepWords k := by
  have same : ∀ c cl, c = carry k → cl = call k →
      (RunHonest.witness FirstPlan.geometry c cl (a := FirstPlan.app.toAppShape) (stateWordsAt k)
        (stateWordsAt (k + 1)) fun _ => 0).runWords = stepWords k := by
    rintro c cl rfl rfl
    rfl
  exact (congrArg StepWitness.runWords (listWitness_eq _ _ _ _ _ _)).trans
    (same _ _ (fastCarries_eq k) (by rw [memoProposal_eq]; rfl))

/-! ### The run's blocks -/

local instance : Inhabited RunCarry := ⟨⟨0, 0, 0, 0, 0, (0, 0), 0, 0, 0⟩⟩

/-- The run state of application words `s` and carry `c`: their state digest. -/
def stateOf (s : Fin 2 → F) (c : RunCarry) : List F := runStateWords (List.ofFn s) (runList c)

/-- A step's input state: the state digest of its input words. -/
def inputState (p : Geometry) (app : PortApp p) (ws : List F) : List F :=
  runStateWords (List.ofFn fun i : Fin app.width => MemoryApp.wordOf ws (RunWords.appIn p i))
    (List.ofFn fun i : Fin 28 => MemoryApp.wordOf ws (RunWords.carryIn i))

/-- Words as their values. -/
def vals (xs : List F) : List ℕ := xs.map (·.val)

/-- The states as a function. -/
def stateFn (zs : List F) : Fin 4 → F := fun j => zs.getD j 0

/-- The witness columns that the emitter compares with a proven witness's: `z_{i+1}`'s, and every
64th witness word and the last. Each read of a proven witness recomputes its operations and its
words, so the emitter reads a sample. -/
def sampled (count : ℕ) : List ℕ :=
  [0, 1, 2, 3] ++ ((List.range count).filter (· % 64 = 0) ++ [count - 1]).map (4 + ·)

/-- One block's assignment from its operations, states and words, checked: its columns, its rows,
the forms of `z_{i+1}` and the sampled columns of the proven witness `proven`. -/
def assign (what : String) (b : Built) (os : List (Op Q)) (zIn zOut ws : List F)
    (proven : ℕ → F) : Except String (Array F) := do
  let z := Export.Circuit.fillArr os (#[1] ++ zIn.toArray ++ zOut.toArray ++ ws.toArray)
  unless z.size = b.block.width do
    throw s!"the {what} fills {z.size} of {b.block.width} columns"
  let bad := failingRows b.ccs z
  unless bad.isEmpty do
    throw s!"{bad.length} rows of the {what} fail, the first {bad.take 5}"
  unless b.next.map (fun f => f.eval fun c => z.getD c 0) = zOut do
    throw s!"the forms of z_(i+1) do not give the {what}'s next state"
  for j in sampled ws.length do
    unless proven j = z.getD (5 + j) 0 do
      throw s!"the {what}'s column {5 + j} is not the proven witness's"
  return z

/-- Each step's states and carries as JSON. -/
def stepRecord (p : Geometry) (app : PortApp p) (k : ℕ) (ws : List F) : Json :=
  Json.mkObj [("index", toJson k), ("z_in", toJson (vals (inputState p app ws))),
    ("z_out", toJson (vals (RunApp.step p app [] ws))),
    ("carry_in", toJson (vals (List.ofFn fun i : Fin 28 => MemoryApp.wordOf ws (RunWords.carryIn i)))),
    ("carry_out", toJson (vals (List.ofFn fun i : Fin 28 =>
      MemoryApp.wordOf ws (RunWords.carryOut i))))]

/-- Emits the first plan's step and close blocks and its honest run into `dir`, after checking the
run: two step blocks of the plan's `N = 2` steps from the start carry, then the close. -/
def emitFirstPlan (dir : System.FilePath) : IO UInt32 := do
  let t0 ← IO.monoMsNow
  let p := FirstPlan.geometry
  let app := FirstPlan.app
  let n := p.n
  let D := ofWords (initRootWords FirstPlan.plan)
  let fail (msg : String) : IO UInt32 := do
    IO.eprintln s!"memory run: {msg}"
    return 1
  let some sb ← buildStep t0 p app n | return 1
  let some cb ← buildClose t0 p app | return 1
  let prop := memoProposal proposal
  let carries := ((List.range (steps.length + 1)).map (fastCarries prop)).toArray
  let wit := ((List.range steps.length).map (fastStepWords prop)).toArray
  say t0 s!"the run's {carries.size} carries and {wit.size} steps' words"
  let stateAt (k : ℕ) : List F := stateOf (stateWordsAt k) carries[k]!
  for k in List.range steps.length do
    let ws := wit[k]!
    unless ws.length = RunWords.count p app.toAppShape do
      return ← fail s!"step {k} has {ws.length} words"
    unless inputState p app ws = stateAt k ∧ RunApp.step p app [] ws = stateAt (k + 1) do
      return ← fail s!"step {k}'s words do not go from carry {k}'s state to carry {k + 1}'s"
  let blocks := steps.length / n
  let mut zs : Array (Array F) := #[]
  for b in List.range blocks do
    let ws := RunBlock.assemble p app n fun j => wit[b * n + j]!
    unless ws.length = RunBlock.wordCount p app n do
      return ← fail s!"block {b} has {ws.length} words"
    for j in List.range n do
      unless RunBlock.stepOf p app n ws j = wit[b * n + j]! do
        return ← fail s!"step {j}'s words in block {b} are not its own"
    let zIn := stateAt (b * n)
    let zOut := stateAt ((b + 1) * n)
    unless List.ofFn (RunBlock.stepState p app n ws) = zOut do
      return ← fail s!"block {b}'s next state is not carry {(b + 1) * n}'s"
    let K := (RunBlock.block p app n).k
    match assign s!"step block {b}" sb (stepOps p app n) zIn zOut ws fun j =>
        if h : j < 4 + K then RunBlock.blockWitness p app n (stateFn zIn) ws ⟨j, h⟩ else 0 with
    | .ok z => zs := zs.push z
    | .error e => return ← fail e
    say t0 s!"every row of step block {b} holds"
  let last := carries[steps.length]!
  let final := stateWordsAt steps.length
  let words := CloseBlock.honestWords p app last scan final
  let zIn := stateAt steps.length
  let zOut := List.ofFn (CloseBlock.claimState p app final last scan)
  unless zOut = claimWords (List.ofFn final) (natWord last.ts) prop.2 D do
    return ← fail "the close's next state is not the claim digest of the final state and D_init"
  let K := (CloseBlock.block p app).k
  let zClose ← match assign "close block" cb (closeOps p app) zIn zOut words fun j =>
      if h : j < 4 + K then CloseBlock.honestWitness p app last scan final ⟨j, h⟩ else 0 with
    | .ok z => pure z
    | .error e => return ← fail e
  say t0 "every row of the close block holds"
  write sb dir "step_"
  write cb dir "close_"
  writeJoined sb dir
  for (z, b) in zs.toList.zipIdx do
    writeWords (dir / s!"step{b}.bin") (z.toList.map (·.val))
  writeWords (dir / "close.bin") (zClose.toList.map (·.val))
  let run := Json.mkObj [
    ("start", toJson (vals (stateAt 0))), ("initial", toJson (vals (List.ofFn (stateWordsAt 0)))),
    ("steps", Json.arr ((List.range steps.length).map fun k => stepRecord p app k wit[k]!).toArray),
    ("blocks", Json.arr ((List.range blocks).map fun b => Json.mkObj [
      ("file", Json.str s!"step{b}.bin.xz"), ("steps", toJson ((List.range n).map (b * n + ·))),
      ("z_in", toJson (vals (stateAt (b * n)))), ("z_out", toJson (vals (stateAt ((b + 1) * n))))]).toArray),
    ("close", Json.mkObj [("file", Json.str "close.bin.xz"), ("z_in", toJson (vals zIn)),
      ("z_out", toJson (vals zOut))]),
    ("statement", Json.mkObj [("steps", toJson steps.length),
      ("initial", toJson (vals (List.ofFn (stateWordsAt 0)))), ("final", toJson (vals (List.ofFn final))),
      ("final_ts", toJson last.ts), ("final_root", toJson (digestList prop.2))]),
    ("proposal", Json.mkObj [("ops_root", toJson (digestList prop.1)),
      ("final_root", toJson (digestList prop.2))])]
  let info := Json.mkObj [
    ("schema", Json.str "pgl-vectors/memory_run/v1"),
    ("files", Json.mkObj [("step_ccs", Json.str "step_ccs.bin.xz"),
      ("step_witness", Json.str "step_witness.bin.xz"), ("step_next", Json.str "step_next.bin.xz"),
      ("close_ccs", Json.str "close_ccs.bin.xz"), ("close_witness", Json.str "close_witness.bin.xz"),
      ("close_next", Json.str "close_next.bin.xz"), ("step0", Json.str "step0.bin.xz"),
      ("step1", Json.str "step1.bin.xz"), ("close", Json.str "close.bin.xz")]),
    ("geometry", geometryJson p), ("rom", toJson FirstPlan.romImage), ("ram", toJson [0, 0, 0, 0]),
    ("d_init", toJson (digestList D)), ("step", stepJson p app n sb), ("close", closeJson p app cb),
    ("run", run),
    ("theorems", toJson (stepTheorems ++ closeTheorems ++
      ["ProtogaLattice.Exec.Memory.WholeRun.RunBlock.run_complete",
        "ProtogaLattice.Exec.Memory.WholeRun.RunApp.complete",
        "ProtogaLattice.Export.MemoryRun.fastStepWords_eq",
        "ProtogaLattice.Export.MemoryRun.fastCarries_eq",
        "ProtogaLattice.Exec.Memory.ofWords_initRootWords",
        "ProtogaLattice.Tests.ExecMemory.runFirstPlan"]))]
  IO.FS.writeFile (dir / "memory_run_v1.json") (info.pretty ++ "\n")
  say t0 ("wrote memory_run_v1.json, joined_pad.json and the blocks', run's and joined cells' " ++
    "files")
  return 0

/-- With no argument, the first plan's blocks and run into `../vectors/memory_run`. With `step NAME
WIDTH DIR STEPS`, the named geometry's step block of `STEPS ≥ 1` steps with the free application of
`WIDTH` state words into `DIR/step/`; with `close NAME WIDTH DIR`, its close block into
`DIR/close/`. `automatic WIDTH DIR R MU ROWS N S_MAX` emits the step block of one step and the close
block of the validated geometry: `R` and `MU` are base-two logarithms of the image sizes, `N` counts
steps per segment and `S_MAX` bounds the segments. Invalid arguments return exit code 2 before any
file is written. -/
def run' (args : List String) : IO UInt32 := do
  let usage : IO UInt32 := do
    IO.eprintln ("usage: pgl-memory-run [step PROFILE WIDTH DIR STEPS | " ++
      "close PROFILE WIDTH DIR | segment-close PROFILE WIDTH DIR | " ++
      "automatic WIDTH DIR R MU ROWS N S_MAX]")
    return 2
  match args with
  | [] => emitFirstPlan "../vectors/memory_run"
  | ["step", name, width, dir, count] =>
    match named name, width.toNat?, count.toNat? with
    | some p, some w, some n =>
      if h : w < fieldModulus ∧ 0 < n then emitStep name p (freeApp p w h.1) n dir else usage
    | _, _, _ => usage
  | ["close", name, width, dir] =>
    match named name, width.toNat? with
    | some p, some w => if h : w < fieldModulus then emitClose name p (freeApp p w h) dir else usage
    | _, _ => usage
  | ["segment-close", name, width, dir] =>
    match named name, width.toNat? with
    | some p, some w =>
      if h : w < fieldModulus then emitSegmentClose name p (freeApp p w h) dir else usage
    | _, _ => usage
  | ["automatic", width, dir, r, μ, rows, n, sMax] =>
    let some [w, r, μ, rows, n, sMax] := [width, r, μ, rows, n, sMax].mapM String.toNat?
      | return ← usage
    let some ⟨p, _⟩ := automaticGeometry r μ rows n sMax
      | IO.eprintln "memory run: invalid automatic WASM geometry"; return 2
    if h : w < fieldModulus then
      let code ← emitStep "automatic" p (freeApp p w h) 1 dir sparseBlockCells automaticTheorems
      if code != 0 then return code
      emitClose "automatic" p (freeApp p w h) dir sparseBlockCells automaticTheorems
    else usage
  | _ => usage

end ProtogaLattice.Export.MemoryRun
