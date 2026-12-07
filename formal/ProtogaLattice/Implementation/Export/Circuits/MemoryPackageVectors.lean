import ProtogaLattice.Implementation.Export.Circuits.PackageCommon
import ProtogaLattice.Implementation.Export.Vectors.Fill
import ProtogaLattice.Implementation.Nebula.Circuit.JoinedCells
import ProtogaLattice.Proofs.Nebula.Circuit.HonestStep
import ProtogaLattice.Implementation.Nebula.Circuit.FreeApp
import ProtogaLattice.Spec.Parameters.Memory
import ProtogaLattice.Proofs.Nebula.Memory.Completeness

/-!
# `vectors/memory_package/`: the memory block of a geometry, and the first plan's golden segment

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3,
`paper/decisions/DR-030-hybrid-encoding.md`, unit H7b2, and
`paper/decisions/DR-033-superneo-configuration.md`, items 2 and 7. Lean emits the memory block
(`Exec.Memory.MemoryApp.block`) of a geometry with an application, what Rust loads as a step's
application block: its CCS, its prover's recipes and the forms of its next state. The block holds
`n ≥ 1` Nebula steps in turn, by default a segment's `N` (`n = N`, the geometry's), so one IVC step
proves one segment. A named geometry's block may take another `n`: Starstream's Medium and Large
take `n = 1`, one IVC step a Nebula step, since their segment's block does not fit `2^19` with
`F'` (DR-033, item 7). The run's claim then counts `steps · n = segments · N` (`ClaimChecks`).

* The first test plan (`Implementation.Nebula.Circuit.FirstPlan`) with its two-word machine, into
  `vectors/memory_package/`. For the golden vectors it also runs the honest prover on the
  machine's program `loadi 5; store 0`, one segment of two steps from the start carry, and emits
  the block's assignment of the segment. `vectors/memory_package_check.py` compresses the binary
  files and checks them.
* A named geometry (`named`) with the free application of `width` state words
  (`Exec.Memory.freeApp`), into any directory and without a golden segment, the block of `n`
  steps. Starstream's Small segment is `small` at 47 words, and its rows attach after the block's
  in Rust, a copy a step.

The files:
* `ccs.bin`: `ccsWords` of the block's cells (`Exec.Memory.MemoryApp.memoryCells`), its rows
  compiled on its own rows and local columns, in a CCS of a power of two of rows and columns
  (`cellsCCS`). Rust reads them back as `memoryCells` (`ccs_memoryCells`), the cells its joined
  attachment starts from (`Exec.Memory.MemoryApp.joinCells`).
* `witness.bin`: the prover's batches of the block's checks, `Export.Package.encBatches`' encoding,
  on the block's local columns. The first starts after the witness words.
* `next.bin`: the four forms of `z_{i+1}` on the block's local columns
  (`Exec.Memory.MemoryApp.nextForms`), each as `Export.Package.encLin` writes a form.
* `step0.bin`, the first plan's: the golden segment's local assignment, its one IVC step: `1`,
  `z_i`, `z_{i+1}`, the block's witness words, each Nebula step's `Exec.Memory.StepWitness.words`
  of `Honest.witness` on its words in the block (`Exec.Memory.Words.chained`), and the checks'
  columns.
* `joined_pad.bin`, `joined_pad.json`, the first plan's: Rust's joined cells
  (`Exec.Memory.MemoryApp.joinCells`) of one row on operation slot 0's pad
  (`Exec.Memory.MemoryApp.padCells`), a copy on each step's pad, which Rust's joined attachment
  must reproduce cell for cell: in each matrix its cell count, then each cell's row, column and
  value; and their sizes, the pad's cells and the theorems they rest on.
* `memory_v1.json`, the first plan's: the geometry, the application's shape, a step's word layout
  and the block's steps and words, the runs of the block's own columns by span, the checks' columns
  and rows, the block's sizes, and the golden segment's states and carries.
* `memory_<name>.json`, a named geometry's: the geometry, the word layout and its regions, the runs
  of the block's own columns by span, the checks' columns and rows, and the block's sizes.

The span runs are those of Lean's spans of the block (`Exec.Memory.MemoryApp.spans`), on which
every `lane` column is a bit in every valid witness (`Exec.Memory.MemoryApp.spans_fit`), so Rust
reads the layout of the memory block's columns from here and does not compute it.

Like the other exporters, this module is untrusted glue. The assignments come from `fillArr`. Each
step's next carry is the honest one (`Honest.finished`), since the model's `invoke` decides its
checks classically and does not run. Before it writes the first plan, the emitter checks that each
step function gives the next state's digest, that the forms of `z_{i+1}` give the last one, that the
segment closes, and every row of the block on the segment, which stand in for `invoke`. A failed
check writes no file. A named geometry's block has no golden step: Rust's loader checks its cells, and its rows
check every word of a step.
-/

namespace ProtogaLattice.Export.MemoryPackage

open Lean (Json toJson)
open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Memory
open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Export.Package
open Fin.CommRing

local notation "Q" => Params.v1Modulus

/-! ## The block of a geometry -/

/-- The block's operations, from where its checks start, for `n` steps. -/
def ops (p : Geometry) (app : PortApp p) (n : ℕ) : List (Op Q) :=
  (MemoryApp.program p app n).main.ops (MemoryApp.checksStart p app n)

/-- `MemoryApp.block` from its operations, so that the emitter computes them once. -/
def blockOf (p : Geometry) (app : PortApp p) (n : ℕ) (os : List (Op Q)) : Block Q 4 :=
  ⟨MemoryApp.wordCount p app n + width os, rows os⟩

example (p : Geometry) (app : PortApp p) (n : ℕ) :
    blockOf p app n (ops p app n) = MemoryApp.block p app n := rfl

/-! ## The block's cells -/

/-- Cells in a CCS of `n` rows and columns, those inside it, with the terms of rows
`a · b + s⁷ = c` and a state of 4: how `ccs.bin` holds a block's cells. -/
def cellsCCS (n : ℕ) (C : CellBlock Q) : FqCCS Q n n 4 where
  mats l := (C.mats l).filterMap fun t =>
    if h : t.1 < n ∧ t.2.1 < n then some ⟨⟨t.1, h.1⟩, ⟨t.2.1, h.2⟩, t.2.2⟩ else none
  terms := [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]
  w := 4

/-- The cells of `cellsCCS n C`, each its row, column and value as Rust reads them, are `C`'s,
when they lie on its rows and columns. -/
theorem cellsCCS_cells (n : ℕ) (C : CellBlock Q) (l : Fin 4)
    (h : ∀ t ∈ C.mats l, t.1 < n ∧ t.2.1 < n) :
    ((cellsCCS n C).mats l).map MemoryApp.cellTriple = C.mats l := by
  have key : ∀ L : List (ℕ × ℕ × Fin Q), (∀ t ∈ L, t.1 < n ∧ t.2.1 < n) →
      (L.filterMap fun t => if h : t.1 < n ∧ t.2.1 < n then
        some (⟨⟨t.1, h.1⟩, ⟨t.2.1, h.2⟩, t.2.2⟩ : FqCell Q n n) else none).map
          MemoryApp.cellTriple = L := by
    intro L
    induction L with
    | nil => exact fun _ => rfl
    | cons t L ih =>
      intro h
      have ht := h t List.mem_cons_self
      simp only [List.filterMap_cons, ht, and_self, ↓reduceDIte, List.map_cons]
      rw [ih fun s hs => h s (List.mem_cons_of_mem _ hs)]
      rfl
  exact key _ h

/-- `ccs.bin` holds the memory block's cells: the emitter writes `cellsCCS` of `memoryCells` at
the power of two at least the block's rows and local columns (`build`), and Rust reads its cells
back as `memoryCells`', the cells its joined attachment starts from (`MemoryApp.joinCells`). -/
theorem ccs_memoryCells (p : Geometry) (app : PortApp p) (n : ℕ) (l : Fin 4) :
    ((cellsCCS (padded (max (MemoryApp.block p app n).rows.length (MemoryApp.block p app n).width))
      (MemoryApp.memoryCells p app n)).mats l).map MemoryApp.cellTriple =
        (MemoryApp.memoryCells p app n).mats l := by
  refine cellsCCS_cells _ _ l fun t ht => ?_
  obtain ⟨-, hc, hr⟩ := (MemoryApp.memoryCells_wellFormed p app n l).2 t ht
  have hn : max (MemoryApp.block p app n).rows.length (MemoryApp.block p app n).width ≤
      padded (max (MemoryApp.block p app n).rows.length (MemoryApp.block p app n).width) :=
    le_trans (Nat.le_nextPowerOfTwo _) (le_max_right _ _)
  have h1 := le_max_left (MemoryApp.block p app n).rows.length (MemoryApp.block p app n).width
  have h2 := le_max_right (MemoryApp.block p app n).rows.length (MemoryApp.block p app n).width
  have hu : (MemoryApp.memoryCells p app n).used = (MemoryApp.block p app n).rows.length := rfl
  have hk : 1 + 4 + 4 + (MemoryApp.memoryCells p app n).k = (MemoryApp.block p app n).width := rfl
  exact ⟨by omega, by omega⟩

private def addTerm {M : ℕ} (acc : Std.TreeMap (Fin M) F) (t : ℕ × F) : Std.TreeMap (Fin M) F :=
  if h : t.1 < M then
    let c : Fin M := ⟨t.1, h⟩
    acc.insert c (acc.getD c 0 + t.2)
  else acc

theorem foldTerms_getD {M : ℕ} (ts : List (ℕ × F)) (acc : Std.TreeMap (Fin M) F)
    (c : Fin M) : (ts.foldl addTerm acc).getD c 0 =
      acc.getD c 0 + ((ts.filter fun t => t.1 = c.val).map Prod.snd).sum := by
  induction ts generalizing acc with
  | nil => simp
  | cons t ts ih =>
    simp only [List.foldl_cons, ih, addTerm, List.filter_cons]
    by_cases eq : t.1 = c.val
    · simp [eq, add_assoc]
    · split_ifs with h <;> simp_all [Std.TreeMap.getD_insert, Fin.ext_iff]

private def sparseCells {n M : ℕ} (j : Fin n) (f : Lin Q) : List (FqCell Q n M) :=
  let sums : Std.TreeMap (Fin M) F := ((0, f.const) :: f.terms).foldl addTerm ∅
  sums.keys.filterMap fun k =>
    let v := sums.getD k 0
    if v = 0 then none else some ⟨j, k, v⟩

theorem sparseCells_eq {n M : ℕ} (j : Fin n) (f : Lin Q) :
    sparseCells (M := M) j f = f.cells j := by
  let sums : Std.TreeMap (Fin M) F := ((0, f.const) :: f.terms).foldl addTerm ∅
  have value (k : Fin M) : sums.getD k 0 = f.coeffAt k := by
    simp only [sums, foldTerms_getD, Std.TreeMap.getD_emptyc, zero_add, List.filter_cons,
      Lin.coeffAt]
    by_cases h : k.val = 0 <;> simp [h, Ne.symm]
  have keys : (List.finRange M).filter (· ∈ sums) = sums.keys := by
    apply List.Pairwise.eq_of_mem_iff (r := (· < ·))
      ((List.sortedLT_finRange M).pairwise.filter _) (sums.ordered_keys.imp fun h => Std.compare_eq_lt.mp h)
    simp [Std.TreeMap.mem_keys]
  change sums.keys.filterMap _ = _
  rw [← keys, List.filterMap_filter, ← Lin.formCells_toForm, Poseidon2.formCells]
  apply List.filterMap_congr
  intro k _
  have coeff := (Lin.coeff_toForm f k).trans (value k).symm
  rw [coeff]
  by_cases hk : k ∈ sums
  · simp only [decide_eq_true hk, ite_true]
    rfl
  · simp [hk, Std.TreeMap.getD_eq_fallback hk]

/-- The cells compiled from each row, adding coefficients on the same column once. -/
def sparseBlockCells (B : Block Q 4) : CellBlock Q :=
  let rows := B.rows.length
  let matrices := Vector.ofFn fun l : Fin 4 => (B.rows.zipIdx).flatMap fun (row, i) =>
    if h : i < rows then
      (sparseCells (M := B.width) ⟨i, h⟩ (MemoryApp.rowForm l row)).map MemoryApp.cellTriple
    else []
  ⟨B.k, rows, fun l => matrices[l.val]'l.isLt⟩

theorem sparseBlockCells_eq (B : Block Q 4) : sparseBlockCells B = MemoryApp.blockCells B := by
  simp only [sparseBlockCells, MemoryApp.blockCells, CellBlock.mk.injEq, true_and]
  funext l
  rw [Vector.getElem_ofFn, MemoryApp.compileCells_mats]
  simp only [linRows, List.map_flatMap, List.zipIdx_map, List.flatMap_map]
  apply List.flatMap_congr
  rintro ⟨row, i⟩ _
  split <;> simp_all [sparseCells_eq]

/-- A block's package: the block, its cells, their CCS at `size` rows and columns, its batches'
words and the forms of `z_{i+1}`. -/
structure Built where
  block : Block Q 4
  cells : CellBlock Q
  size : ℕ
  ccs : FqCCS Q size size 4
  batches : List ℕ
  next : List (Lin Q)

/-- The block of `n` steps of `p` with `app` and its package, once every batch's Poseidon2 is
`v1`. -/
def build (t0 : ℕ) (p : Geometry) (app : PortApp p) (n : ℕ)
    (compile : Block Q 4 → CellBlock Q := MemoryApp.blockCells) : IO (Option Built) := do
  let os := ops p app n
  unless permsAreV1 os do
    IO.eprintln "memory package: a batch's Poseidon2 is not v1"
    return none
  let B := blockOf p app n os
  let cells := compile B
  let batches := encBatches os
  say t0 s!"block of {n} steps: {B.k} own columns, {B.rows.length} rows, {os.length} operations, {batches.length} witness words"
  let size := padded (max B.rows.length B.width)
  return some ⟨B, cells, size, cellsCCS size cells, batches, List.ofFn (MemoryApp.nextForms p app n)⟩

example (p : Geometry) (app : PortApp p) (n : ℕ) :
    MemoryApp.blockCells (blockOf p app n (ops p app n)) = MemoryApp.memoryCells p app n := rfl

/-- Writes `ccs.bin`, `witness.bin` and `next.bin` into `dir`. -/
def Built.write (b : Built) (dir : System.FilePath) : IO Unit := do
  IO.FS.createDirAll dir
  IO.FS.writeBinFile (dir / "ccs.bin") (ccsBytes b.ccs)
  writeWords (dir / "witness.bin") b.batches
  writeWords (dir / "next.bin") (b.next.flatMap encLin)

/-- The block's sizes. -/
def Built.json (b : Built) : Json :=
  Json.mkObj [("size", toJson b.size), ("own_columns", toJson b.block.k),
    ("used_rows", toJson b.block.rows.length), ("width", toJson b.block.width),
    ("ccs_words", toJson (ccsWordCount b.ccs)), ("witness_words", toJson b.batches.length)]

/-- The geometry. -/
def geometryJson (p : Geometry) : Json :=
  Json.mkObj [("r", toJson p.r), ("mu", toJson p.μ), ("w_ts", toJson p.wTs),
    ("b_ops", toJson p.bOps), ("b_scan", toJson p.bScan), ("n", toJson p.n),
    ("s_max", toJson p.sMax)]

/-- A step's word layout, and the block's steps and words (`Words.chained`). -/
def layoutJson (p : Geometry) (app : PortApp p) (n : ℕ) : Json :=
  let a := app.toAppShape
  Json.mkObj [("count", toJson (Words.count p a)), ("steps", toJson n),
    ("block_count", toJson (MemoryApp.wordCount p app n)), ("carry_in", toJson (Words.carryIn 0)),
    ("carry_out", toJson (Words.carryOut 0)), ("carry_words", toJson 42),
    ("proposal", toJson (Words.proposal 0)), ("is_open", toJson Words.isOpen),
    ("is_close", toJson Words.isClose), ("eta_fresh", toJson (Words.etaFresh 0)),
    ("seen_prev", toJson (Words.seenPrev 0)), ("idx_eff", toJson Words.idxEff),
    ("ops", toJson (Words.op p 0 0)), ("op_words", toJson (Words.opWords p)),
    ("initial", toJson (Words.initialStart p)), ("final", toJson (Words.finalStart p)),
    ("scan_width", toJson p.scanWidth), ("ts_bits", toJson (Words.tsBits p 0)),
    ("seg_bits", toJson (Words.segBits p 0)), ("ops_products", toJson (Words.opsProducts p 0 0)),
    ("scan_products", toJson (Words.scanProducts p 0 0)), ("cnt", toJson (Words.cnt p 0)),
    ("start", toJson (Words.start p 0 0)), ("gated_wt", toJson (Words.gatedWt p 0)),
    ("memory_count", toJson (Words.memoryCount p)), ("app_in", toJson (Words.appIn p 0)),
    ("app_out", toJson (Words.appOut p a 0)), ("aux", toJson (Words.aux p a 0)),
    ("app_width", toJson a.width), ("app_aux", toJson a.aux),
    ("word_column", toJson 9), ("checks_start", toJson (MemoryApp.checksStart p app n))]

/-- The checks' columns and rows, in order (`MemoryApp.checkColumns`, `MemoryApp.checkRows`): the
two state digests', then each step's five. -/
def checksJson (p : Geometry) (app : PortApp p) (n : ℕ) : Json :=
  Json.mkObj [("columns", toJson (MemoryApp.checkColumns p app n)),
    ("rows", toJson (MemoryApp.checkRows p app n))]

/-- The word regions in order, each its name, first word and length, as `Words` lays them out. -/
def regions (p : Geometry) (a : AppShape) : List (String × ℕ × ℕ) :=
  [("carry_in", Words.carryIn 0, 42), ("carry_out", Words.carryOut 0, 42),
    ("proposal", Words.proposal 0, 8), ("is_open", Words.isOpen, 1),
    ("open_inverse", Words.openInverse, 1), ("is_close", Words.isClose, 1),
    ("close_inverse", Words.closeInverse, 1), ("eta_fresh", Words.etaFresh 0, 3),
    ("seen_prev", Words.seenPrev 0, 12), ("idx_eff", Words.idxEff, 1),
    ("ops", Words.op p 0 0, p.bOps * Words.opWords p),
    ("initial", Words.initialStart p, p.bScan * p.scanWidth),
    ("final", Words.finalStart p, p.bScan * p.scanWidth), ("ts_bits", Words.tsBits p 0, p.wTs),
    ("seg_bits", Words.segBits p 0, p.segWidth), ("ops_products", Words.opsProducts p 0 0, 6 * p.bOps),
    ("scan_products", Words.scanProducts p 0 0, 6 * p.bScan), ("cnt", Words.cnt p 0, p.bOps),
    ("start", Words.start p 0 0, 12), ("gated_wt", Words.gatedWt p 0, p.bOps),
    ("app_in", Words.appIn p 0, a.width),
    ("app_out", Words.appOut p a 0, a.width), ("aux", Words.aux p a 0, a.aux)]

/-- Do the regions follow each other from word 0 and end at `count`? -/
def tiles (rs : List (String × ℕ × ℕ)) (count : ℕ) : Bool :=
  rs.foldl (fun next (_, start, len) => if next = some start then some (start + len) else none)
    (some 0) == some count

/-- A span's name in the metadata. -/
def spanName : Span → String
  | .lane => "lane"
  | .field => "field"

/-- The runs of the memory block's own columns by span, each its span, first local column and
length, of Lean's spans of a block of `n` steps and `k` own columns (`MemoryApp.spansOf`). Own
column `j` is local column `9 + j`. -/
def spanRuns (p : Geometry) (n k : ℕ) : List (String × ℕ × ℕ) :=
  ((MemoryApp.spansOf p n k).foldl (fun (acc : List (String × ℕ × ℕ) × ℕ) s =>
    match acc.1 with
    | (n, start, len) :: rest =>
      if n = spanName s then ((n, start, len + 1) :: rest, acc.2 + 1)
      else ((spanName s, acc.2, 1) :: acc.1, acc.2 + 1)
    | [] => ([(spanName s, acc.2, 1)], acc.2 + 1)) ([], 9)).1.reverse

example (p : Geometry) (app : PortApp p) (n : ℕ) :
    MemoryApp.spansOf p n (blockOf p app n (ops p app n)).k = MemoryApp.spans p app n := rfl

/-- Says how many own columns the spans put on one lane and on a field value's 41, and the ring
elements they take with `F'`'s at v1 (`spanElements` from `Circuit.v1LaneFirstColumn`), of
`2^19`. -/
def sayElements (t0 : ℕ) (p : Geometry) (n k : ℕ) : IO Unit := do
  let spans := MemoryApp.spansOf p n k
  say t0 (s!"spans: {spans.count .lane} lane and {spans.count .field} field columns; with F' " ++
    s!"they take {spanElements 64 41 Circuit.v1LaneFirstColumn spans} of {2 ^ 19} ring elements")

/-- Runs or regions as JSON objects, the name under `key`. -/
def runsJson (key : String) (rs : List (String × ℕ × ℕ)) : Json :=
  Json.arr (rs.map fun (n, start, len) =>
    Json.mkObj [(key, Json.str n), ("start", toJson start), ("len", toJson len)]).toArray

/-- The geometries the emitter takes by name: the WASM sizes (`Params.WasmSize`) and Starstream's
interleaving step (DR-029, S4, `Params.interleaving`). -/
def named : String → Option Geometry
  | "micro" => some Params.WasmSize.micro.geometry
  | "small" => some Params.WasmSize.small.geometry
  | "medium" => some Params.WasmSize.medium.geometry
  | "large" => some Params.WasmSize.large.geometry
  | "interleaving" => some Params.interleaving
  | _ => none

local instance (p : Geometry) : Decidable p.FieldValid :=
  decidable_of_iff
    (p.n * p.bScan = p.cells ∧ p.sMax * p.n * p.bOps < 2 ^ p.wTs ∧ p.wTs ≤ 31 ∧
      (0 < p.bOps ∧ 0 < p.bScan ∧ 0 < p.n ∧ 0 < p.sMax) ∧
      (p.bOps * p.opWidth < fieldModulus ∧ p.bScan * p.scanWidth < fieldModulus) ∧
      p.cells < fieldModulus)
    ⟨fun ⟨cover, ts, enc, pos, bits, cells⟩ => ⟨⟨cover, ts, enc, pos⟩, ⟨bits, cells⟩⟩,
     fun h => ⟨h.exactCover, h.timestampRange, h.fieldEncoding, h.positive, h.laneBits,
       h.belowModulus⟩⟩

/-- Validate a trace-selected WASM geometry for `MemoryApp.block_refines` and DR-033's
three-copy fingerprint. Bound the dimensions before computing powers of two. -/
def automaticGeometry (r μ rows n sMax : ℕ) :
    Option {p : Geometry // p.FieldValid ∧ p.FitsWord Q ∧ p.Secure Q ∧ p.n * p.sMax ≤ 64} := do
  guard (r ≤ Params.WasmSize.large.shape.r ∧ μ ≤ Params.WasmSize.large.shape.μ ∧
    rows ≤ Params.WasmSize.micro.shape.rows ∧ n * sMax ≤ 64)
  let p := Geometry.ofCounts r μ (rows * Params.WasmSize.rowSlots) n sMax
  if h : p.FieldValid ∧ p.FitsWord Q ∧ p.Secure Q ∧ p.n * p.sMax ≤ 64 then
    some ⟨p, h⟩
  else none

/-- Every accepted automatic geometry supplies the field hypotheses of `MemoryApp.block_refines`,
the tuple packing and fingerprint bounds, and the v1 light-fold cap. -/
theorem automaticGeometry_valid {r μ rows n sMax : ℕ} {p : Geometry}
    (accepted : (automaticGeometry r μ rows n sMax).map Subtype.val = some p) :
    p.FieldValid ∧ p.FitsWord Q ∧ p.Secure Q ∧ p.n * p.sMax ≤ 64 := by
  cases h : automaticGeometry r μ rows n sMax with
  | none => simp [h] at accepted
  | some checked =>
    simp only [h, Option.map_some, Option.some.injEq] at accepted
    subst p
    exact checked.property

/-- Emits the block of `n` steps of `p` with `app` into `dir`, with `memory_<name>.json`, whose
`geometry.n` is the segment's `N` and `layout.steps` the block's `n`. Its theorems are the block's,
each for every `n ≥ 1`, and `MemoryWasmBits`, which gives each named geometry's bits and, for a
WASM size, the `Geometry.FieldValid` that `MemoryApp.block_refines` takes. -/
def emitNamed (name : String) (p : Geometry) (app : PortApp p) (n : ℕ) (dir : System.FilePath) :
    IO UInt32 := do
  let t0 ← IO.monoMsNow
  let a := app.toAppShape
  unless tiles (regions p a) (Words.count p a) do
    IO.eprintln "memory package: the regions do not tile the words"
    return 1
  let compile := if name == "automatic" then sparseBlockCells else MemoryApp.blockCells
  let some b ← build t0 p app n compile | return 1
  b.write dir
  say t0 s!"wrote ccs.bin ({ccsWordCount b.ccs} words), witness.bin and next.bin"
  let geometryTheorem :=
    if name == "automatic" then "ProtogaLattice.Export.MemoryPackage.automaticGeometry_valid"
    else "ProtogaLattice.Tests.ExecMemory.memoryWasmBits"
  let info := Json.mkObj [
    ("schema", Json.str "pgl-vectors/memory_package/block/v1"), ("name", Json.str name),
    ("files", Json.mkObj [("ccs", Json.str "ccs.bin"), ("witness", Json.str "witness.bin"),
      ("next", Json.str "next.bin")]),
    ("geometry", geometryJson p), ("layout", layoutJson p app n),
    ("regions", runsJson "name" (regions p a)), ("spans", runsJson "span" (spanRuns p n b.block.k)),
    ("checks", checksJson p app n), ("block", b.json),
    ("theorems", toJson (["ProtogaLattice.Tests.ExecMemory.memoryBlockSound",
      "ProtogaLattice.Tests.ExecMemory.memoryBlockComplete",
      "ProtogaLattice.Tests.ExecMemory.memoryBlockRefines",
      "ProtogaLattice.Tests.ExecMemory.memoryBlockNext",
      "ProtogaLattice.Exec.Memory.MemoryApp.spans_fit",
      "ProtogaLattice.Tests.ExecMemory.v1LaneMemoryJoined",
      geometryTheorem]))]
  IO.FS.writeFile (dir / s!"memory_{name}.json") (info.pretty ++ "\n")
  say t0 s!"wrote memory_{name}.json"
  sayElements t0 p n b.block.k
  return 0

/-! ## The first test plan's golden segment -/

/-- The machine states of the golden segment: `(0, 0)`, after `loadi 5` `(1, 5)`, after `store 0`
`(2, 5)`. -/
def states : List Machine.State := [⟨0, 0⟩, ⟨1, 5⟩, ⟨2, 5⟩]

/-- The golden segment's ports: fetch `ROM[0] = 23` (`loadi 5`), then fetch `ROM[1] = 2`
(`store 0`) and write `5` over `RAM[0] = 0`. -/
def steps : List (List (Option PortAccess)) :=
  [[some (Machine.fetch ⟨0, 0⟩ 23), Machine.dataPort ⟨0, 0⟩ 23 0],
    [some (Machine.fetch ⟨1, 5⟩ 2), Machine.dataPort ⟨1, 5⟩ 2 0]]

/-- The application words of state `i`. -/
def stateWordsAt (i : ℕ) : Fin 2 → F := (states.getD i ⟨0, 0⟩).words

/-- The golden segment's invocations. -/
def run : List (Invocation (Fin 2 → F) Digest) :=
  honestRun (context FirstPlan.plan)
    (machineAt FirstPlan.geometry (initialMachine FirstPlan.plan) steps) stateWordsAt steps

/-- A digest's words. -/
def digestList (d : Digest) : List ℕ := (List.ofFn d).map (·.val)

/-- `carryVector c` as a list, built without `![…]`: compiled, reading entry `i` of a 42-entry
`![…]` evaluates every entry before it at every level, which takes time exponential in `i`. The
block's rows check every word, so a list that differed would fail a row. -/
def carryList (c : MemoryCarry) : List F :=
  [natWord c.segIdx, natWord c.idx, natWord c.ts, c.eta 0, c.eta 1, c.eta 2,
    c.products.read 0, c.products.read 1, c.products.read 2,
    c.products.write 0, c.products.write 1, c.products.write 2,
    c.products.initial 0, c.products.initial 1, c.products.initial 2,
    c.products.final 0, c.products.final 1, c.products.final 2] ++
  digestList' c.proposed.1 ++ digestList' c.proposed.2 ++ digestList' c.seen.ops ++
    digestList' c.seen.initial ++ digestList' c.seen.final ++ digestList' c.memRoot
where
  /-- A digest's four words. -/
  digestList' (d : Digest) : List F := [d 0, d 1, d 2, d 3]

/-- The same carry with every field read once into an array. A carry's challenges, products and
digests are functions, and a product over `Fin 3 → F` is a chain of them, so reading a word of a
carry that the model computed runs its transcript and its factors again. The block's rows check
every word, so a carry that differed would fail a row. -/
def memoCarry (c : MemoryCarry) : MemoryCarry :=
  let eta := Array.ofFn c.eta
  let read := Array.ofFn c.products.read
  let write := Array.ofFn c.products.write
  let initial := Array.ofFn c.products.initial
  let final := Array.ofFn c.products.final
  let ops := Array.ofFn c.proposed.1
  let fs := Array.ofFn c.proposed.2
  let seenOps := Array.ofFn c.seen.ops
  let seenInitial := Array.ofFn c.seen.initial
  let seenFinal := Array.ofFn c.seen.final
  let root := Array.ofFn c.memRoot
  { c with
    eta := fun k => eta.getD k 0
    products := ⟨fun k => read.getD k 0, fun k => write.getD k 0, fun k => initial.getD k 0,
      fun k => final.getD k 0⟩
    proposed := (fun k => ops.getD k 0, fun k => fs.getD k 0)
    seen := ⟨fun k => seenOps.getD k 0, fun k => seenInitial.getD k 0, fun k => seenFinal.getD k 0⟩
    memRoot := fun k => root.getD k 0 }

/-- A carry as JSON: its counters and its digests' words. -/
def carryJson (c : MemoryCarry) : Json :=
  Json.mkObj [("seg_idx", toJson c.segIdx), ("idx", toJson c.idx), ("ts", toJson c.ts),
    ("mem_root", toJson (digestList c.memRoot)), ("words", toJson ((carryList c).map (·.val)))]

/-- One honest step: its carry and next carry, its states and its witness words. -/
structure Golden where
  carryIn : MemoryCarry
  carryOut : MemoryCarry
  zIn : List F
  zOut : List F
  words : List F

/-- The same witness with every field read once into an array, so that reading a word does not
run the honest prover's transcripts again. -/
def memo {p : Geometry} {a : AppShape} (w : StepWitness p a) : StepWitness p a :=
  let cin := Array.ofFn w.carryIn
  let cout := Array.ofFn w.carryOut
  let prop := Array.ofFn w.proposal
  let eta := Array.ofFn w.etaFresh
  let seen := Array.ofFn w.seenPrev
  let ops := Array.ofFn w.ops
  let ini := Array.ofFn w.initial
  let fin := Array.ofFn w.final
  let ts := Array.ofFn w.tsBits
  let seg := Array.ofFn w.segBits
  let opsP := Array.ofFn fun j => Array.ofFn (w.opsProducts j)
  let scanP := Array.ofFn fun j => Array.ofFn (w.scanProducts j)
  let ai := Array.ofFn w.appIn
  let ao := Array.ofFn w.appOut
  let ax := Array.ofFn w.aux
  { carryIn := fun i => cin.getD i 0, carryOut := fun i => cout.getD i 0,
    proposal := fun i => prop.getD i 0, isOpen := w.isOpen, openInverse := w.openInverse,
    isClose := w.isClose, closeInverse := w.closeInverse, etaFresh := fun i => eta.getD i 0,
    seenPrev := fun i => seen.getD i 0, idxEff := w.idxEff, ops := fun j => ops.getD j (w.ops j),
    initial := fun j => ini.getD j (w.initial j), final := fun j => fin.getD j (w.final j),
    tsBits := fun k => ts.getD k 0, segBits := fun k => seg.getD k 0,
    opsProducts := fun j c => (opsP.getD j #[]).getD c 0,
    scanProducts := fun j c => (scanP.getD j #[]).getD c 0,
    appIn := fun i => ai.getD i 0, appOut := fun i => ao.getD i 0, aux := fun i => ax.getD i 0 }

/-- One slot's six running products, `3 · pair + copy`, from each copy's read and write products. -/
def productWords (after : Fin 3 → F × F) : Array F :=
  #[(after 0).1, (after 1).1, (after 2).1, (after 0).2, (after 1).2, (after 2).2]

/-- Runs the golden step `i` from carry `c`: the honest witness, its words and the step function.
The running products are `Honest.opsAfter`'s and `Honest.scanAfter`'s on the step-start carry read
once (`memoCarry`), and the next carry is `Honest.finished` read once. -/
def goldenStep (c : MemoryCarry) (i : ℕ) : Except String Golden := do
  let p := FirstPlan.geometry
  let app := FirstPlan.app
  let some inv := run[i]? | throw s!"no invocation {i}"
  let c' := memoCarry (Honest.finished p c inv)
  let s := memoCarry (Honest.start p c inv)
  let cin := (carryList c).toArray
  let cout := (carryList c').toArray
  let seen := ((carryList s).drop 26).toArray
  let opsP : Array (Array F) := Array.ofFn fun j : Fin p.bOps => productWords fun copy =>
    (s.products.read copy * (opsFactors p (s.eta copy) c.ts (inv.records.ops.take (j.val + 1))).1,
      s.products.write copy * (opsFactors p (s.eta copy) c.ts (inv.records.ops.take (j.val + 1))).2)
  let scanP : Array (Array F) := Array.ofFn fun j : Fin p.bScan => productWords fun copy =>
    (s.products.initial copy * scanFactor p (s.eta copy) (s.idx * p.bScan)
        (inv.records.initialScan.take (j.val + 1)),
      s.products.final copy * scanFactor p (s.eta copy) (s.idx * p.bScan)
        (inv.records.finalScan.take (j.val + 1)))
  let honest : StepWitness p app.toAppShape :=
    Honest.witness p c inv (stateWordsAt i) (stateWordsAt (i + 1)) fun _ => 0
  let w := memo { honest with
    carryIn := fun k => cin.getD k 0, carryOut := fun k => cout.getD k 0,
    seenPrev := fun k => seen.getD k 0,
    opsProducts := fun j k => (opsP.getD j #[]).getD k 0,
    scanProducts := fun j k => (scanP.getD j #[]).getD k 0 }
  let ws := w.words
  let zIn := stateWords (List.ofFn (stateWordsAt i)) (carryList c)
  let zOut := MemoryApp.step p app zIn ws
  unless zOut = stateWords (List.ofFn (stateWordsAt (i + 1))) (carryList c') do
    throw s!"the step function's state at step {i} is not the next state's digest"
  return ⟨c, c', zIn, zOut, ws⟩

/-- The block's witness words of `n` steps' words, each step's word `w` on the block's word
`Words.chained n k w`. A later step writes its input words over the step before it's output
words, which the rows check equal. -/
def blockWords (p : Geometry) (app : PortApp p) (steps : List (List F)) : List F :=
  let n := steps.length
  let a := app.toAppShape
  (steps.zipIdx.foldl (fun (acc : Array F) (ws, k) =>
    ws.zipIdx.foldl (fun acc (x, w) => acc.set! (Words.chained p a n k w) x) acc)
    (Array.replicate (Words.chainCount p a n) 0)).toList

/-! ## The joined cells' cross-check -/

/-- Cells as words: in each matrix, its cell count, then each cell's row, column and value, as
`lane_package/region.bin` lays out a region. -/
def cellWords (C : CellBlock Q) : List ℕ :=
  (List.finRange 4).flatMap fun l =>
    (C.mats l).length :: (C.mats l).flatMap fun t => [t.1, t.2.1, t.2.2.val]

/-- Cells as JSON: each matrix's cells, each its row, column and value. -/
def cellsJson (C : CellBlock Q) : Json :=
  Json.arr ((List.finRange 4).map fun l =>
    toJson ((C.mats l).map fun t => [t.1, t.2.1, t.2.2.val])).toArray

example (p : Geometry) (app : PortApp p) (n : ℕ) :
    MemoryApp.joinOf (MemoryApp.blockCells (blockOf p app n (ops p app n)))
      (MemoryApp.copies p app n (MemoryApp.padCells p)) =
      MemoryApp.joinCells p app n (MemoryApp.padCells p) := rfl

/-- Writes the first plan's cross-check into `dir`: the joined cells of the pad's row, the memory
block `b`'s cells and then the pad's copies after their used rows, a copy a step, as
`joined_pad.bin`, with `joined_pad.json`. -/
def writeJoined (b : Built) (dir : System.FilePath) : IO Unit := do
  let p := FirstPlan.geometry
  let pad := MemoryApp.padCells p
  let cells := b.cells
  let copies := MemoryApp.copies p FirstPlan.app p.n pad
  let joined := MemoryApp.joinOf cells copies
  writeWords (dir / "joined_pad.bin") (cellWords joined)
  let info := Json.mkObj [
    ("schema", Json.str "pgl-vectors/memory_package/joined/v1"),
    ("files", Json.mkObj [("cells", Json.str "joined_pad.bin.xz")]),
    ("rule", Json.str ("the memory block's cells as ccs.bin holds them, then a copy a step of one " ++
      "row pad * pad = pad on that step's operation slot 0's pad, in matrices 0, 1 and 2, copy k " ++
      "on the step's word layout.ops in the block (Words.chained), local column 9 + that word, " ++
      "and on row k after the memory block's used rows")),
    ("memory", Json.mkObj [("own_columns", toJson cells.k), ("used_rows", toJson cells.used)]),
    ("app", Json.mkObj [("own_columns", toJson pad.k), ("used_rows", toJson pad.used),
      ("cells", cellsJson pad), ("copies", toJson p.n)]),
    ("own_columns", toJson joined.k), ("used_rows", toJson joined.used),
    ("cell_counts", toJson ((List.finRange 4).map fun l => (joined.mats l).length)),
    ("theorems", toJson ["ProtogaLattice.Export.MemoryPackage.ccs_memoryCells",
      "ProtogaLattice.Exec.Memory.MemoryApp.joinCells_joined",
      "ProtogaLattice.Exec.Memory.MemoryApp.joinCells_wellFormed",
      "ProtogaLattice.Exec.Memory.MemoryApp.joinCells_padCells",
      "ProtogaLattice.Exec.Memory.MemoryApp.padCells_valid",
      "ProtogaLattice.Tests.ExecMemory.v1LaneMemoryJoined",
      "ProtogaLattice.Tests.ExecMemory.memoryFirstPlan"])]
  IO.FS.writeFile (dir / "joined_pad.json") (info.pretty ++ "\n")

/-- Emits the first plan's memory package into `dir`, after running and checking the golden
segment, the block of its two steps. -/
def emitFirstPlan (dir : System.FilePath) : IO UInt32 := do
  let t0 ← IO.monoMsNow
  let p := FirstPlan.geometry
  let app := FirstPlan.app
  let n := p.n
  let some b ← build t0 p app n | return 1
  let c0 := memoCarry (startCarry (context FirstPlan.plan))
  let g0 ← match goldenStep c0 0 with
    | .ok g => pure g
    | .error e => do IO.eprintln s!"memory package: {e}"; return 1
  let g1 ← match goldenStep g0.carryOut 1 with
    | .ok g => pure g
    | .error e => do IO.eprintln s!"memory package: {e}"; return 1
  let ws := blockWords p app [g0.words, g1.words]
  unless ws.length = MemoryApp.wordCount p app n do
    IO.eprintln s!"memory package: the block has {ws.length} words, not {MemoryApp.wordCount p app n}"
    return 1
  for (g, k) in [(g0, 0), (g1, 1)] do
    unless MemoryApp.stepOf p app n ws k = g.words do
      IO.eprintln s!"memory package: step {k}'s words in the block are not its own"
      return 1
  let zOut := MemoryApp.step p app [] (MemoryApp.stepOf p app n ws (n - 1))
  unless zOut = g1.zOut do
    IO.eprintln "memory package: the block's state out is not the last step's"
    return 1
  let start := (#[1] ++ g0.zIn.toArray ++ zOut.toArray ++ ws.toArray : Array F)
  let z := ProtogaLattice.Export.Circuit.fillArr (ops p app n) start
  unless z.size = b.block.width do
    IO.eprintln s!"memory package: the segment fills {z.size} of {b.block.width} columns"
    return 1
  let bad := failingRows b.ccs z
  unless bad.isEmpty do
    IO.eprintln s!"memory package: {bad.length} rows fail on the segment, the first {bad.take 5}"
    return 1
  unless b.next.map (fun f => f.eval fun c => z.getD c 0) = zOut do
    IO.eprintln "memory package: the next state's forms do not give z_(i+1)"
    return 1
  unless g1.carryOut.segIdx = 1 ∧ g1.carryOut.idx = p.n do
    IO.eprintln "memory package: the golden segment does not close"
    return 1
  say t0 "every row of the block holds on the golden segment, and the segment closes"
  b.write dir
  writeWords (dir / "step0.bin") (z.toList.map (·.val))
  let golden : Json := Json.mkObj [
    ("z_in", toJson (g0.zIn.map (·.val))), ("z_out", toJson (zOut.map (·.val))),
    ("carry_in", carryJson g0.carryIn), ("carry_mid", carryJson g0.carryOut),
    ("carry_out", carryJson g1.carryOut), ("assignment_words", toJson z.size)]
  let info := Json.mkObj [
    ("schema", Json.str "pgl-vectors/memory_package/v1"),
    ("files", Json.mkObj [("ccs", Json.str "ccs.bin.xz"), ("witness", Json.str "witness.bin.xz"),
      ("next", Json.str "next.bin.xz"), ("step0", Json.str "step0.bin.xz")]),
    ("geometry", geometryJson p), ("rom", toJson FirstPlan.romImage), ("ram", toJson [0, 0, 0, 0]),
    ("layout", layoutJson p app n), ("spans", runsJson "span" (spanRuns p n b.block.k)),
    ("checks", checksJson p app n), ("block", b.json), ("golden", Json.arr #[golden]),
    ("theorems", toJson ["ProtogaLattice.Tests.ExecMemory.memoryBlockSound",
      "ProtogaLattice.Tests.ExecMemory.memoryBlockComplete",
      "ProtogaLattice.Tests.ExecMemory.memoryBlockRefines",
      "ProtogaLattice.Tests.ExecMemory.memoryBlockNext",
      "ProtogaLattice.Tests.ExecMemory.v1LaneMemoryBlock",
      "ProtogaLattice.Exec.Memory.MemoryApp.spans_fit",
      "ProtogaLattice.Tests.ExecMemory.v1LaneMemoryJoined",
      "ProtogaLattice.Tests.ExecMemory.memoryFirstPlan"])]
  IO.FS.writeFile (dir / "memory_v1.json") (info.pretty ++ "\n")
  say t0 s!"wrote memory_v1.json: {ccsWordCount b.ccs} CCS words, {b.batches.length} witness words"
  writeJoined b dir
  say t0 "wrote joined_pad.bin and joined_pad.json"
  sayElements t0 p n b.block.k
  return 0

/-- With no argument, the first plan's package into `../vectors/memory_package`; with a name, a
width and a directory, the named geometry's block of a segment's `N` steps with that many state
words into the directory, and with a step count `n ≥ 1` after them, the block of `n` steps.
`automatic WIDTH DIR R MU ROWS N S_MAX` emits one step of the validated geometry, where `R` and
`MU` are base-two logarithms of the image sizes, `N` counts steps per segment and `S_MAX` bounds
the segments. Invalid arguments return exit code 2 before any package files are written. -/
def run' (args : List String) : IO UInt32 := do
  let usage : IO UInt32 := do
    IO.eprintln "usage: pgl-memory-package [PROFILE WIDTH DIR [STEPS]] or automatic WIDTH DIR R MU ROWS N S_MAX"
    return 2
  let emit (name width : String) (dir : System.FilePath) (steps : Option String) : IO UInt32 :=
    match named name, width.toNat?, steps.map String.toNat? with
    | some p, some w, none =>
      if h : w < fieldModulus then emitNamed name p (freeApp p w h) p.n dir else usage
    | some p, some w, some (some n) =>
      if h : w < fieldModulus ∧ 0 < n then emitNamed name p (freeApp p w h.1) n dir else usage
    | _, _, _ => usage
  match args with
  | ["automatic", width, dir, r, μ, rows, n, sMax] =>
    let some [w, r, μ, rows, n, sMax] := [width, r, μ, rows, n, sMax].mapM String.toNat?
      | return ← usage
    let some ⟨p, _⟩ := automaticGeometry r μ rows n sMax
      | IO.eprintln "memory package: invalid automatic WASM geometry"; return 2
    if h : w < fieldModulus then emitNamed "automatic" p (freeApp p w h) 1 dir else usage
  | [] => emitFirstPlan "../vectors/memory_package"
  | [name, width, dir] => emit name width dir none
  | [name, width, dir, steps] => emit name width dir (some steps)
  | _ => usage

end ProtogaLattice.Export.MemoryPackage
