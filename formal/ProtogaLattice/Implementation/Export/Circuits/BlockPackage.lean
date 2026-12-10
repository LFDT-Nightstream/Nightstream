import ProtogaLattice.Implementation.Export.Circuits.PackageCommon
import ProtogaLattice.Implementation.Export.Vectors.Fill
import ProtogaLattice.Implementation.Folding.Lane.Computation.Layout
import ProtogaLattice.Implementation.Nebula.Circuit.BlockCells
import ProtogaLattice.Spec.Parameters.Memory

/-!
# A memory block's package files

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3,
`paper/decisions/DR-033-superneo-configuration.md`, items 2 and 7, and
`paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The parts of a memory block's package
that `pgl-memory-run` writes for the whole-run step and close blocks.

* `cellsCCS`: a block's cells in a CCS of `n` rows and columns, as `ccs.bin` holds them; Rust
  reads back the cells that lie on its rows and columns (`cellsCCS_cells`).
* `sparseBlockCells`: the block's cells compiled one row at a time, adding the coefficients on one
  column once, equal to `MemoryApp.blockCells` (`sparseBlockCells_eq`).
* `named`, `automaticGeometry`: the geometries the emitter takes by name, and a trace-selected WASM
  geometry with the hypotheses that the blocks' theorems take (`automaticGeometry_valid`).
* `Built`, `geometryJson`, `runsJson`, `cellWords`, `cellsJson`: a block's package and the JSON and
  word encodings of its files.

Like the other exporters, this module is untrusted glue, except where a theorem says otherwise.
-/

namespace ProtogaLattice.Export.MemoryPackage

open Lean (Json toJson)
open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Memory
open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Export.Package
open Fin.CommRing

local notation "Q" => Params.v1Modulus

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

/-- The geometry. -/
def geometryJson (p : Geometry) : Json :=
  Json.mkObj [("r", toJson p.r), ("mu", toJson p.μ), ("w_ts", toJson p.wTs),
    ("b_ops", toJson p.bOps), ("b_scan", toJson p.bScan), ("n", toJson p.n),
    ("s_max", toJson p.sMax)]

/-- Do the regions follow each other from word 0 and end at `count`? -/
def tiles (rs : List (String × ℕ × ℕ)) (count : ℕ) : Bool :=
  rs.foldl (fun next (_, start, len) => if next = some start then some (start + len) else none)
    (some 0) == some count

/-- A span's name in the metadata. -/
def spanName : Span → String
  | .lane => "lane"
  | .field => "field"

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

/-- Validate a trace-selected WASM geometry for `RunBlock.block_refines` and DR-033's
three-copy fingerprint. Bound the dimensions before computing powers of two. -/
def automaticGeometry (r μ rows n sMax : ℕ) :
    Option {p : Geometry // p.FieldValid ∧ p.FitsWord Q ∧ p.Secure Q ∧ p.n * p.sMax ≤ 64} := do
  guard (r ≤ Params.WasmSize.large.shape.r ∧ μ ≤ Params.WasmSize.large.shape.μ ∧
    rows ≤ Params.WasmSize.micro.shape.rows ∧ n * sMax ≤ 64)
  let p := Geometry.ofCounts r μ (rows * Params.WasmSize.rowSlots) n sMax
  if h : p.FieldValid ∧ p.FitsWord Q ∧ p.Secure Q ∧ p.n * p.sMax ≤ 64 then
    some ⟨p, h⟩
  else none

/-- Every accepted automatic geometry supplies the field hypotheses of `RunBlock.block_refines`,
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

/-- A digest's words. -/
def digestList (d : Digest) : List ℕ := (List.ofFn d).map (·.val)

/-- Cells as words: in each matrix, its cell count, then each cell's row, column and value, as
`lane_package/region.bin` lays out a region. -/
def cellWords (C : CellBlock Q) : List ℕ :=
  (List.finRange 4).flatMap fun l =>
    (C.mats l).length :: (C.mats l).flatMap fun t => [t.1, t.2.1, t.2.2.val]

/-- Cells as JSON: each matrix's cells, each its row, column and value. -/
def cellsJson (C : CellBlock Q) : Json :=
  Json.arr ((List.finRange 4).map fun l =>
    toJson ((C.mats l).map fun t => [t.1, t.2.1, t.2.2.val])).toArray

end ProtogaLattice.Export.MemoryPackage
