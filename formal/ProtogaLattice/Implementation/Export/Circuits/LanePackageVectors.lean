
import ProtogaLattice.Implementation.Circuits.Lane.Package
import ProtogaLattice.Proofs.IVC.Scheme.Complete
import ProtogaLattice.Implementation.Export.Circuits.PackageCommon
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactPackage

/-!
# `vectors/lane_package/`: `F'` on the lane cube and its golden base step at v1

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, units H4 and H7b2,
`paper/decisions/DR-033-superneo-configuration.md`, item 4, and
`paper/decisions/DR-018-recursive-verifier.md`, Phases 6b and 9b, as DR-027's
`Export.StackPackage`. v1 is the step on the lane cube in one slot, for at most 64 folds, at
`κ = 17` on `2^19` ring elements of 64 coefficients, with one step circuit, `F'` on the lane cube
(`Implementation.FPrime.CCS`). Its CCS has `2^25` rows and `2^17` columns here, enough for `F'`
and the reference block, and the span layout (`spanLayoutC`) puts each of `F'`'s columns but the
constant one on 41 lanes in balanced ternary digits, then the block's own columns by their spans,
the reference block's on `field` spans, the lanes packed in column order 64 to a ring element.
Lean emits it with no application, what Rust loads to prove
a step of any application: its CCS, its prover's recipes, its input layout and where an
application's block goes. For the golden vectors it also emits the reference application as a
block, the decider key's seed and `pp`, and the golden base step's assembly, which Rust's assembler
must reproduce.

* `ccs.bin`: `ccsWords` of `F'` alone, the link rows and its rows moved past the public columns, as
  8-byte little-endian words. It is `laneFprimeAlone` (`xc_alone`), at v1 `v1LaneAlone`
  (`xc_alone_v1`), the CCS Rust's assembly widens to `2^ℓz` columns (`v1LaneAlone_eq_padCols`) and
  starts from (`v1_laneAssembleCells`).
* `witness.bin`: the prover's batches in order, `Export.Package.encBatches`' encoding of `F'`'s
  operations (`laneFprimeRowsOf_v1Base`), the same for every block (`lfOps_app`). Circuit column
  `c` is CCS column `9 + c`.
* `app.bin`: `ccsWords` of the reference block's CCS.
* `assignment.bin`: the golden base step's assembled assignment: `1`, the public states, the
  circuit's columns, then the block's own columns. The step is the honest prover's step `0`
  (`LaneIVC.proveStep`): the key `pp`'s 4 elements, `i = 0`, `z_i = z_0`, the running instance
  `u_⊥ = laneInitAcc`, every entry `0`, the zero fresh instance and the zero proof, which the base
  case does not read (`LaneIVC.transition_base`). Its output is `z_1`, `U_1 = u_⊥` and `x`.
* `region.bin`: the block's region of that assembly: in each matrix, its cell count from the
  block's first row on, then each such cell's row, column and value, as words.
* `fprime_v1.json`: the sizes; the span layout's rule, its head and the reference block's spans;
  the input layout, `laneInSlot`'s inputs with each one's first circuit column and width, the
  accumulator's and the proof's parts; the interface, `z_i` from CCS column 26; the reference
  block's rule and sizes; the golden assembly's word count and sizes; the seed, `pp` and the key;
  `z_0`, `z_1`, `u_⊥`'s digest, the public states `h_in` and `x`; a mixed layout of the reference
  block, its own columns `field` at every tenth and `lane` elsewhere, with each own column's
  first lane and width (`spanPlace`) and its `pp`; and the theorems the package rests on.

`pp` is the assembled decider key's, `ppDigest` of the seed, `κ = 17`, the key's `2^19` ring
elements, the assembled CCS and the layout's words (`pp_laneFprimeIVC`, `ppDigestS_pp`). `h_in` and `x` are
`LaneIVC.stateHash` of the step's input and output on that IVC, and `F'` holds them on its public
columns for every block that fits (`laneFprime_v1_encodes`).

Like the other exporters, this module is untrusted glue. The assignment comes from `fillArr`, which
is not proved equal to `fill`. Before it writes, the emitter checks that `F'` and the reference
block fit, which v1 proves (`laneFprimeOn_v1_fits`), that the block's local columns land in order,
that the layout's widths are `laneInSlot`'s, and every used row of the assembled CCS and of the
block on the golden step; a failed check writes no file. It never builds a CCS through `compile`.
-/

-- `F'`'s program and `pp` take minutes, so they run when `run` does, after its first message, not
-- as closed constants computed before `main`.
set_option compiler.extract_closed false

namespace ProtogaLattice.Export.LanePackage

open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC Lean
open ProtogaLattice.Export.Package (seed ccsWordCount ccsBytes ppDigestS ppDigestS_eq encBatches
  permsAreV1 zOf padded readsLocal regionWords failingRows columnsJson referenceJson writeWords say)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_nonSquare_v1

/-! ## `F'` at v1 -/

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (B : Block Q 4) (spans : List Span)

/-- The shape `F'` is built against at v1 and `2^{ℓz}` columns, for the block `B` on a state of 4
and its spans: `v1LaneBase`'s sponge, parameter words, span layout and its words, `b`, `L`, `T`,
coefficient slots and readings' points, the empty seed, and `compileCells`'s CCS of the link rows
as its CCS (`laneShape_eq`). The emitter computes on it, not on `laneFprimeShape`, whose CCS is the
link rows' through `compile`. -/
def laneShape : LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1 where
  sponge := Duplex.v1
  params := Params.v1.words
  dk := ⟨[], compileCells (2 ^ (6 + 19)) (2 ^ ℓz) 4 (linkRows 4), h8⟩
  lay := spanLayoutC ℓz (2 ^ 19) 64 41 v1LaneFirstColumn spans
  layWords := spanWords v1LaneFirstColumn spans
  b := 2
  L := 64
  T := 128
  idx := binEquiv 6
  bits := Protocols.binBits (by norm_num : 4 + 2 ≤ 2 ^ 3)
  zw := 4
  app := B

/-- The emitter's shape is `F'`'s shape, so its input slot is `F'`'s. -/
theorem laneShape_eq (seed : List UInt8) :
    laneShape h8 B spans = laneFprimeShape (v1LaneBase h8 seed B spans) h8 := by
  rw [laneFprimeShape_eq]
  rfl

/-- `F'`'s operations, from the first column past its inputs, built against the emitter's shape. No
seed, no application and no spans enter them (`lfOps_app`). -/
def lfOps : List (Op Q) :=
  (laneFPrimeFC (laneShape h8 B spans) fprime_hN 6 v1_hk
    (laneInputForms (laneShape h8 B spans))).main.ops (laneInSlot (laneShape h8 B spans)).width

/-- `F'` reads no application and no spans: its operations are the same for every block. -/
theorem lfOps_app (B' : Block Q 4) (spans' : List Span) : lfOps h8 B spans = lfOps h8 B' spans' :=
  (show lfOps h8 B spans = lfOps h8 ⟨0, []⟩ [] from rfl).trans
    (show lfOps h8 ⟨0, []⟩ [] = lfOps h8 B' spans' from rfl)

/-- The first circuit column past `F'`'s: its inputs, then its own. -/
def lfEnd : ℕ :=
  (laneInSlot (laneShape h8 B spans)).width + width (lfOps h8 B spans)

/-- `F'`'s rows and its end are the emitter's, for every seed. -/
theorem laneFprimeRowsOf_v1Base (seed : List UInt8) :
    laneFprimeRowsOf (v1LaneBase h8 seed B spans) h8 6 v1_hk = rows (lfOps h8 B spans) ∧
      laneFprimeEnd (v1LaneBase h8 seed B spans) h8 6 v1_hk = lfEnd h8 B spans := by
  have hmain : ∀ (c c' : FqCCS Q (2 ^ (6 + 19)) (2 ^ ℓz) 4) (h : c.w + c.w < 2 ^ ℓz)
      (h' : c'.w + c'.w < 2 ^ ℓz), c = c' →
      (laneFPrimeFC ((laneShape h8 B spans).withCCS [] c h) fprime_hN 6 v1_hk
          (laneInputForms ((laneShape h8 B spans).withCCS [] c h))).main.ops
          (laneInSlot ((laneShape h8 B spans).withCCS [] c h)).width =
        (laneFPrimeFC ((laneShape h8 B spans).withCCS [] c' h') fprime_hN 6 v1_hk
          (laneInputForms ((laneShape h8 B spans).withCCS [] c' h'))).main.ops
          (laneInSlot ((laneShape h8 B spans).withCCS [] c' h')).width ∧
      (laneFPrimeFC ((laneShape h8 B spans).withCCS [] c h) fprime_hN 6 v1_hk
          (laneInputForms ((laneShape h8 B spans).withCCS [] c h))).main.next
          (laneInSlot ((laneShape h8 B spans).withCCS [] c h)).width =
        (laneFPrimeFC ((laneShape h8 B spans).withCCS [] c' h') fprime_hN 6 v1_hk
          (laneInputForms ((laneShape h8 B spans).withCCS [] c' h'))).main.next
          (laneInSlot ((laneShape h8 B spans).withCCS [] c' h')).width := by
    rintro c _ _ _ rfl
    exact ⟨rfl, rfl⟩
  have e : linkedCCS (2 ^ (6 + 19)) 4 [] (2 ^ ℓz) =
      compileCells (2 ^ (6 + 19)) (2 ^ ℓz) 4 (linkRows (q := Q) 4) := by
    simp only [linkedCCS, List.map_nil, List.append_nil, compile_eq]
  obtain ⟨hops, hnext⟩ := hmain _ _ h8 h8 e
  refine ⟨congrArg rows hops, ?_⟩
  rw [laneFprimeEnd, laneFprimeOn]
  refine hnext.trans ?_
  rw [FormalCircuit.next_eq]
  rfl

/-- The IVC under `seed` with the CCS `compileCells` compiles from the link rows and `rs`, moved
past the public columns. On the assembly of `F'`'s rows with `B` it is `laneFprimeIVC`
(`xc_eq`). -/
def xc (seed : List UInt8) (rs : List (Row Q)) : LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1 :=
  (laneShape h8 B spans).withCCS seed
    (compileCells (2 ^ (6 + 19)) (2 ^ ℓz) 4 (linkRows 4 ++ rs.map (Row.shift (1 + 4 + 4)))) h8

/-- The IVC the emitter computes with, on the assembly of `F'`'s rows and `B`, is v1's IVC on the
lane cube of `F'` with `B` under `seed`, so its `pp` is the assembled decider key's. -/
theorem xc_eq (seed : List UInt8) :
    xc h8 B spans seed (assemble (rows (lfOps h8 B spans)) (laneZiColumn (laneShape h8 B spans)) (lfEnd h8 B spans) B) =
      laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk := by
  obtain ⟨hrows, hend⟩ := laneFprimeRowsOf_v1Base h8 B spans seed
  have hcs : compileCells (2 ^ (6 + 19)) (2 ^ ℓz) 4 (linkRows 4 ++
      (assemble (rows (lfOps h8 B spans)) (laneZiColumn (laneShape h8 B spans)) (lfEnd h8 B spans) B).map
        (Row.shift (1 + 4 + 4))) = laneFprimeCCS (v1LaneBase h8 seed B spans) h8 6 v1_hk := by
    rw [laneFprimeCCS_eq, hrows, hend]
    rfl
  have h : ∀ (c c' : FqCCS Q (2 ^ (6 + 19)) (2 ^ ℓz) 4) (h : c.w + c.w < 2 ^ ℓz)
      (h' : c'.w + c'.w < 2 ^ ℓz), c = c' →
      (laneShape h8 B spans).withCCS seed c h = (v1LaneBase h8 seed B spans).withCCS seed c' h' := by
    rintro c _ _ _ rfl
    rfl
  exact h _ _ _ _ hcs

/-- On `F'`'s rows, the CCS of `xc`, which `ccs.bin` holds, is `F'` alone, for every seed. -/
theorem xc_alone (seed : List UInt8) :
    (xc h8 B spans seed (rows (lfOps h8 B spans))).dk.cs =
      laneFprimeAlone (v1LaneBase h8 seed B spans) h8 6 v1_hk := by
  rw [laneFprimeAlone, linkedCCS, compile_eq, (laneFprimeRowsOf_v1Base h8 B spans seed).1]
  rfl

/-- At v1, the CCS `ccs.bin` holds is `v1LaneAlone`, the CCS Rust's assembly widens and starts from
(`v1_laneAssembleCells`). -/
theorem xc_alone_v1 (seed : List UInt8) :
    (xc h8 B spans seed (rows (lfOps h8 B spans))).dk.cs = v1LaneAlone h8 := by
  rw [xc_alone h8 B spans seed, v1LaneAlone_eq]

/-- `pp` of v1's IVC on the lane cube, through `ppDigestS`, with the key's `2^19` ring elements and
the layout's words. -/
theorem ppDigestS_pp (X : LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1) :
    ppDigestS X.sponge X.params X.dk.seed 17 (2 ^ 19) X.dk.cs X.layWords = X.pp :=
  ppDigestS_eq _ _ _ _ _ _ _

/-! ## The golden base step -/

/-- The honest prover's step `0` at `F'`'s shape (`LaneIVC.proveStep`) under the key `key`:
`i = 0`, `z_i = z_0`, the running instance `laneInitAcc`, the zero fresh instance and the zero
proof. Its witness is not one of `F'`'s input columns, so it is `0` here; the block's own columns
come from the block's fill. -/
def inp (key : Fin 4 → Fin Q) : Protocols.IVC.Input (laneShape h8 B spans).types :=
  ⟨key, 0, Package.z0, Package.z0, laneInitAcc, (fun _ => 0, fun _ => 0), fun _ => 0,
    (laneShape h8 B spans).zeroProof⟩

/-- `F'`'s input columns at the golden step under the key `key`, with `z_{i+1}` and the public
states `sIn` and `sOut`. Not inlined, as `Export.Package.inputColumns` is not. -/
@[noinline] def inputColumns (key : Fin 4 → Fin Q) (zNext sIn sOut : Fin 4 → Fin Q) :
    Array (Fin Q) :=
  let sl := laneInSlot (laneShape h8 B spans)
  let vals := laneInputVals (laneShape h8 B spans) (inp h8 B spans key) zNext sIn sOut
  ((List.range sl.width).map fun j => sl.coord vals j).toArray

/-! ## The files -/

/-- The theorems the package rests on: the CCS's cells, the shape, `F'` the same for every block,
`ccs.bin` as `F'` alone, Rust's assembly on cells as the assembled CCS, the assembled CCS and `pp`;
and at v1, `F'`'s sizes, the layout, the fit, and `F'` sound and complete for every block that fits
with its public columns `h_in = stateHash` of the input and `x` (`laneFprime_v1_encodes`), Rust's
assembly of every block of cells that meets `StepBuilder`'s invariants and fits as the CCS of v1's
IVC (`v1_laneAssembleCells`), the base case (`transition_base`), and that IVC knowledge sound and
complete (`v1Lane_knowledgeSound`, `v1Lane_complete`). -/
def theorems : List String :=
  ["ProtogaLattice.Exec.Circuit.compile_eq",
    "ProtogaLattice.Exec.Circuit.laneFprimeShape_eq",
    "ProtogaLattice.Export.LanePackage.laneShape_eq",
    "ProtogaLattice.Export.LanePackage.lfOps_app",
    "ProtogaLattice.Export.LanePackage.laneFprimeRowsOf_v1Base",
    "ProtogaLattice.Export.LanePackage.xc_eq", "ProtogaLattice.Export.LanePackage.xc_alone",
    "ProtogaLattice.Export.LanePackage.xc_alone_v1",
    "ProtogaLattice.Exec.Circuit.laneFprimeCCS_eq",
    "ProtogaLattice.Exec.Circuit.pp_laneFprimeIVC",
    "ProtogaLattice.Exec.Circuit.assembleCells_laneFprimeCCS",
    "ProtogaLattice.Export.LanePackage.ppDigestS_pp", "ProtogaLattice.Export.Package.ccsBytes_eq",
    "ProtogaLattice.Exec.Circuit.laneFPrime_v1_sized",
    "ProtogaLattice.Exec.Circuit.laneInSlot_width_v1",
    "ProtogaLattice.Exec.Circuit.v1LaneFits_iff_first",
    "ProtogaLattice.Exec.Circuit.spanLayout_laneEncodes",
    "ProtogaLattice.Exec.Circuit.laneFprime_v1_encodes",
    "ProtogaLattice.Exec.Circuit.v1_laneAssembleCells",
    "ProtogaLattice.Exec.IVC.LaneIVC.transition_base",
    "ProtogaLattice.Exec.IVC.v1Lane_knowledgeSound",
    "ProtogaLattice.Exec.IVC.v1Lane_complete"]

/-- The theorems v1's package rests on: `theorems`, and for the reference block and the golden
assembly its rows (`appBlock`). -/
def packageTheorems : List String :=
  theorems ++ ["ProtogaLattice.Tests.ExecLaneFPrime.appBlock"]

/-- The accumulator's parts in generator form, in `laneAccSlot`'s order: each part's name and
width. -/
def accParts : List (String × ℕ) :=
  [("cm", (rSlot.vec 17).width), ("r", ((eSlot 2).vec (6 + 19)).width),
    ("lam", ((eSlot 2).vec 3).width), ("mu0", (eSlot 2).width),
    ("K", (((eSlot 2).vec 64).vec 4).width), ("Y", (rSlot.vec 2).width),
    ("beta", (rSlot.vec 1).width), ("e", rSlot.width), ("u", rSlot.width)]

/-- The proof's parts, in `proofSlot`'s order at degree `degree`, every round of
`max(2b, deg + 1)` elements: each part's name and width. -/
def proofParts (degree : ℕ) : List (String × ℕ) :=
  [("lo", (((eSlot 2).vec (mergedKh 2 degree)).vec 6).width),
    ("hi", (((eSlot 2).vec (mergedKh 2 degree)).vec 19).width),
    ("v1", ((eSlot 2).vec (4 + 2)).width), ("v0", ((eSlot 2).vec (4 + 2)).width),
    ("Y1", (rSlot.vec 2).width), ("Y0", (rSlot.vec 2).width), ("F", (rSlot.vec 1).width)]

/-- `F'`'s input layout: each input's name, width and parts, in `laneInSlot`'s order, for a CCS of
degree `degree`: the public states, the key, `i`, `z_0`, `z_i`, `z_{i+1}`, the running instance
`U_i` in generator form, `u_i`'s commitment and public states, and the proof. -/
def layout (degree : ℕ) (compact : Bool := false) : List (String × ℕ × List (String × ℕ)) :=
  let parts := if compact then
      accParts.filterMap fun (name, width) =>
        if name = "Y" then none else some (if name = "e" then "c0" else name, width)
    else accParts
  [("h_in", 4, []), ("x", 4, []), ("key", 4, []), ("iteration", 1, []), ("z0", 4, []),
    ("zi", 4, []), ("z_next", 4, []), ("acc", (parts.map (·.2)).sum, parts),
    ("fresh_cm", (rSlot.vec 17).width, []), ("fresh_x", 4 + 4, []),
    ("proof", (proofSlot 2 6 19 (mergedKh 2 degree) (mergedKh 2 degree) (4 + 2) 1).width,
      proofParts degree)]

/-- Every width adds up: the layout's to `inputs`, and each input's parts to its width. -/
def layoutAdds (lay : List (String × ℕ × List (String × ℕ))) (inputs : ℕ) : Bool :=
  (lay.map (·.2.1)).sum == inputs &&
    lay.all fun (_, w, ps) => ps.isEmpty || (ps.map (·.2)).sum == w

/-- Names with their first columns from `0`, as JSON, each with its parts' columns from `0`. -/
def layoutJson (l : List (String × ℕ × List (String × ℕ))) : Json :=
  Json.arr (l.foldl (fun (acc : List Json × ℕ) (n, w, ps) =>
    (acc.1 ++ [Json.mkObj ([("name", Json.str n), ("column", toJson acc.2), ("width", toJson w)] ++
      if ps.isEmpty then [] else [("parts", columnsJson ps)])], acc.2 + w)) ([], 0)).1.toArray

/-- The rows that fail at `z` among the first `used`: `A z ∘ B z + S z^7 ≠ C z`, and every
cell past them as a failure at its row. The CCS's other rows are empty and hold. Only the used
rows are kept, since the CCS has `2^25`. -/
def failingRowsUpTo {n M : ℕ} (cs : FqCCS Q n M 4) (z : Array (Fin Q)) (used : ℕ) : List ℕ :=
  let vals (l : Fin 4) : Array (Fin Q) :=
    (cs.mats l).foldl (fun acc c => acc.modify c.row.val (· + c.val * z.getD c.col.val 0))
      (Array.replicate used 0)
  let a := vals 0
  let b := vals 1
  let c := vals 2
  let s := vals 3
  let past := (List.finRange 4).flatMap fun l =>
    ((cs.mats l).filter fun c => used ≤ c.row.val).map (·.row.val)
  ((List.range used).filter fun i =>
    a.getD i 0 * b.getD i 0 + s.getD i 0 ^ 7 ≠ c.getD i 0) ++ past

/-- A span list as runs of one span each: its span, first own column and length. -/
def spanRuns (spans : List Span) : List (String × ℕ × ℕ) :=
  let name : Span → String := fun | .lane => "lane" | .field => "field"
  (spans.zipIdx.foldl (fun (acc : List (String × ℕ × ℕ)) (sp, j) =>
    match acc with
    | (n, start, len) :: rest => if n = name sp then (n, start, len + 1) :: rest
      else (name sp, j, 1) :: acc
    | [] => [(name sp, j, 1)]) []).reverse

/-- Span runs as JSON objects. -/
def spanRunsJson (spans : List Span) : Json :=
  Json.arr ((spanRuns spans).map fun (n, start, len) =>
    Json.mkObj [("span", Json.str n), ("start", toJson start), ("len", toJson len)]).toArray

/-- The span layout from `v1LaneFirstColumn` on `spans`: its rule, head, digits, spans, the
elements it takes and its word count in `pp`. -/
def lanesJson (spans : List Span) (head : ℕ := v1LaneFirstColumn) : List (String × Json) :=
  [("rule", Json.str ("the lanes in column order: column c in 1..head on lanes 41 (c - 1) to " ++
      "41 c - 1, its balanced ternary digit i on lane 41 (c - 1) + i; column head + j by span j " ++
      "after them and the spans before it, a field span on 41 lanes and a lane span on one; " ++
      "lane l is coefficient l mod 64 of ring element l / 64; every other column on no lane")),
    ("digits", toJson (41 : ℕ)), ("head", toJson head), ("spans", spanRunsJson spans),
    ("elements", toJson (spanElements 64 41 head spans)),
    ("words", toJson (spanWords head spans).length)]

def compactPackageTheorems : List String :=
  ["ProtogaLattice.Exec.Circuit.CompactLane.slotFC_sound",
   "ProtogaLattice.Exec.Circuit.CompactLane.slotFC_complete",
   "ProtogaLattice.Exec.Circuit.CompactLane.sound",
   "ProtogaLattice.Exec.Circuit.CompactLane.complete",
   "ProtogaLattice.Exec.Circuit.CompactLane.packageAssembly",
   "ProtogaLattice.Exec.Circuit.CompactLane.packagePp",
   "ProtogaLattice.Export.LanePackage.compactAlone_eq",
   "ProtogaLattice.Exec.IVC.CompactLane.compactStateHash_binds"]

/-- The circuit's metadata: the sizes, the span layout of the reference block, the input layout,
the interface, the encodings' word counts, the reference block, the golden step and the mixed
layout. The interface gives CCS columns and rows: `z_i`'s first column, `z_{i+1}`'s, and the
block's first column and row. The binary files are named compressed, as
`stack_package_check.py --pack` leaves them. -/
def metadata (ℓz : ℕ) (spans : List Span) (lay : List (String × ℕ × List (String × ℕ)))
    (inputs columns rowCount zc ccsLen witLen : ℕ) (golden : List (String × Json)) (compact : Bool := false) : Json :=
  let file (n : String) := Json.str (n ++ ".bin.xz")
  Json.mkObj ([
    ("schema", Json.str (if compact then "pgl-vectors/lane_package_v2/fprime_v2/v2" else "pgl-vectors/lane_package/fprime_v1/v1")),
    ("q", Json.str (toString Q)), ("rows", toJson (2 ^ (6 + 19) : ℕ)),
    ("columns", toJson (2 ^ ℓz : ℕ)), ("ring_elements", toJson (2 ^ 19 : ℕ)),
    ("ring_degree", toJson (64 : ℕ)), ("kappa", toJson (17 : ℕ)),
    ("lanes", Json.mkObj (lanesJson spans (1 + 4 + 4 + columns))),
    ("matrices", toJson (4 : ℕ)), ("state_width", toJson (4 : ℕ)),
    ("circuit_offset", toJson (1 + 4 + 4 : ℕ)), ("circuit_inputs", toJson inputs),
    ("circuit_columns", toJson columns), ("circuit_rows", toJson rowCount),
    ("ccs_words", toJson ccsLen), ("witness_words", toJson witLen),
    ("layout", layoutJson lay),
    ("interface", Json.mkObj [("state_width", toJson (4 : ℕ)),
      ("zi_column", toJson (1 + 4 + 4 + zc)), ("z_next_column", toJson (1 + 4 + 4 + zc + 4)),
      ("first_column", toJson (1 + 4 + 4 + columns)), ("first_row", toJson (4 + 4 + rowCount))]),
    ("files", Json.mkObj [("ccs", file "ccs"), ("witness", file "witness"),
      ("reference", file "app"), ("assignment", file "assignment"), ("region", file "region")])] ++
    golden ++ [("theorems", Json.arr ((if compact then compactPackageTheorems else packageTheorems).map Json.str).toArray)])

/-- The mixed layout of a block of `k` own columns: own column `j` on a `field` span when `10`
divides `j`, on a `lane` span otherwise. -/
def mixedSpans (k : ℕ) : List Span :=
  (List.range k).map fun j => if j % 10 = 0 then .field else .lane

/-- `F'` alone on its operations `ops`, the CCS `ccs.bin` holds (`xc_alone`). It is not inlined,
so its rows are built again when the file is written, not kept from the assembly. -/
@[noinline] def aloneOf (ops : List (Op Q)) : FqCCS Q (2 ^ (6 + 19)) (2 ^ ℓz) 4 :=
  (xc h8 B spans seed (rows ops)).dk.cs

def compactOps : List (Op Q) :=
  let shape := laneShape h8 B spans
  KaratsubaBasis.encodedOps (Circuit.CompactLane.inputSlot shape).width 2
    ((Circuit.CompactLane.slotFC shape fprime_hN Nat.zero_lt_one 6 v1_hk
    (Circuit.CompactLane.inputForms shape)).main.ops (Circuit.CompactLane.inputSlot shape).width)

theorem compactAlone_eq :
    aloneOf h8 B spans (compactOps h8 B spans) = Circuit.CompactLane.packageAlone h8 := by
  have hr : rows (compactOps h8 B spans) =
      Circuit.CompactLane.rowsOf (Circuit.CompactLane.base h8 [] ⟨0, []⟩ []) h8 := by
    unfold compactOps
    rw [laneShape_eq h8 B spans []]
    rfl
  unfold aloneOf xc Circuit.CompactLane.packageAlone linkedCCS
  rw [compile_eq, hr]
  rfl

/-- Emits `F'` on the lane cube at v1 into `dir`, after assembling the reference block into it and
checking every used row of the assembly on the golden base step, with the reference block and the
golden assembly. `F'`'s CCS alone is built again for its file, and no CCS's words are a list
(`ppDigestS`, `ccsBytes`). -/
def emit (dir : System.FilePath) (compact : Bool := false) : IO UInt32 := do
  let t0 ← IO.monoMsNow
  let B := chainApp.block
  let spans := B.fields
  let shape := laneShape h8 B spans
  let ops := if compact then compactOps h8 B spans else lfOps h8 B spans
  unless permsAreV1 ops do
    IO.eprintln "lane package: a batch's Poseidon2 is not v1"
    return 1
  say t0 s!"ops {ops.length}"
  let rs := rows ops
  let nrows := rs.length
  let inputs := if compact then (Circuit.CompactLane.inputSlot shape).width else (laneInSlot shape).width
  let columns := inputs + width ops
  let zc := laneZiColumn (laneShape h8 B spans)
  say t0 s!"F' rows {nrows}, columns {columns}; with the link rows, the constant, the public \
    columns and the reference block, {4 + 4 + nrows + B.rows.length} rows of {2 ^ (6 + 19)} and \
    {1 + 4 + 4 + columns + B.k} columns of {2 ^ ℓz}"
  unless 4 + 4 + nrows + B.rows.length ≤ 2 ^ (6 + 19) ∧ 1 + 4 + 4 + columns + B.k ≤ 2 ^ ℓz do
    IO.eprintln s!"lane package: F' with the reference block does not fit"
    return 1
  unless zc + (4 + 4) ≤ columns ∧ readsLocal B do
    IO.eprintln "lane package: the block's columns do not land in order on F''s"
    return 1
  let head := 1 + 4 + 4 + columns
  let lay := layout shape.dk.cs.degree compact
  unless layoutAdds lay inputs do
    IO.eprintln s!"lane package: the layout's widths are not laneInSlot's {inputs}"
    return 1
  let X := xc h8 B spans seed (assemble rs zc columns B)
  let cs := X.dk.cs
  say t0 s!"assembled cells {(cs.mats 0).length} {(cs.mats 1).length} {(cs.mats 2).length}"
  let pp := ppDigestS X.sponge X.params X.dk.seed 17 (2 ^ 19) cs (spanWords head spans)
  say t0 s!"pp {ProtogaLattice.Export.hex pp}"
  let z0 := Package.z0
  let key : Fin 4 → Fin Q := Package.ofList (Duplex.elemsOfBytes pp)
  let U0 : LaneAccC (RqC Q 64) (Fq2 Q 2) 17 6 19 4 3 1 64 := laneInitAcc
  let d0 : Fin 4 → Fin Q := Package.ofList (if compact then Circuit.CompactLane.nativeDigest X.params (Exec.CompactLane.project U0)
    else Duplex.elemsOfBytes (X.xof.digest U0))
  let z1l := (Poseidon2.permute Poseidon2.v1 (List.ofFn z0 ++ List.replicate 12 0)).take 4
  let z1 : Fin 4 → Fin Q := Package.ofList z1l
  let stateLink (i : ℕ) (z : Fin 4 → Fin Q) : Fin 4 → Fin Q := if compact then
      IVC.CompactLane.compactStateHash X ⟨key, i, z0, z, Exec.CompactLane.project U0⟩
    else X.stateHash ⟨key, i, z0, z, U0⟩
  let sIn := stateLink 0 z0
  let sOut := stateLink 1 z1
  say t0 s!"states {(sIn 0).val} {(sOut 0).val}"
  let ins := if compact then
      let sl := Circuit.CompactLane.inputSlot shape
      let vals := Circuit.CompactLane.inputVals shape
        ⟨key, 0, z0, z0, Exec.CompactLane.project U0, (fun _ => 0, fun _ => 0), fun _ => 0,
          shape.zeroProof⟩ z1 sIn sOut
      ((List.range sl.width).map fun j => sl.coord vals j).toArray
    else inputColumns h8 B spans key z1 sIn sOut
  let circuit := ProtogaLattice.Export.Circuit.fillArr ops ins
  let blk := ProtogaLattice.Export.Circuit.fillArr chainApp.ops
    (#[1] ++ (List.ofFn z0).toArray ++ z1l.toArray)
  unless circuit.size = columns ∧ blk.size = B.width do
    IO.eprintln s!"lane package: the fills have {circuit.size} and {blk.size} columns"
    return 1
  let z := zOf circuit (blk.extract (1 + 4 + 4) B.width)
  let used := 4 + 4 + nrows + B.rows.length
  let bad := failingRowsUpTo cs z used
  unless bad.isEmpty do
    IO.eprintln s!"lane package: {bad.length} rows fail on the golden step, the first {bad.take 5}"
    return 1
  let n := padded (max B.rows.length B.width)
  let bcs : FqCCS Q n n 4 := compileCells n n 4 B.rows
  let badB := failingRows bcs blk
  unless badB.isEmpty do
    IO.eprintln s!"lane package: {badB.length} rows of the reference block fail, the first \
      {badB.take 5}"
    return 1
  say t0 "every row of F' holds on the golden base step"
  let aWords := ccsWordCount cs
  let regW := regionWords cs (4 + 4 + nrows)
  let appW := ccsWords bcs
  let golden := [("reference", referenceJson B n appW.length),
    ("golden", Json.mkObj [
      ("seed", Json.str (ProtogaLattice.Export.hex seed)),
      ("pp", Json.str (ProtogaLattice.Export.hex pp)), ("key", Package.elems key),
      ("ccs_words", toJson aWords), ("rows", toJson used),
      ("columns", toJson (1 + 4 + 4 + columns + B.k)), ("assignment_words", toJson z.size),
      ("z0", Package.elems z0), ("z1", Package.elems z1),
      ("u0", Json.mkObj [("digest", Package.elems d0)]),
      ("h_in", Package.elems sIn), ("x", Package.elems sOut)])]
  let mixed := mixedSpans B.k
  let ppMixed := ppDigestS X.sponge X.params X.dk.seed 17 (2 ^ 19) cs
    (spanWords head mixed)
  say t0 s!"mixed pp {ProtogaLattice.Export.hex ppMixed}"
  let places := (List.range B.k).map fun j =>
    let p := spanPlace 41 head mixed (head + j)
    Json.arr #[toJson p.1, toJson p.2]
  let golden := golden ++ [("mixed", Json.mkObj (lanesJson mixed head ++ [
    ("pp", Json.str (ProtogaLattice.Export.hex ppMixed)),
    ("own_columns", Json.arr places.toArray)]))]
  IO.FS.createDirAll dir
  let alone := aloneOf h8 B spans ops
  let ccsLen := ccsWordCount alone
  IO.FS.writeBinFile (dir / "ccs.bin") (ccsBytes alone)
  let witW := encBatches ops
  writeWords (dir / "witness.bin") witW
  writeWords (dir / "app.bin") appW
  writeWords (dir / "assignment.bin") (z.toList.map (·.val))
  writeWords (dir / "region.bin") regW
  let filename := if compact then "fprime_v2.json" else "fprime_v1.json"
  IO.FS.writeFile (dir / filename) ((metadata ℓz spans lay inputs columns nrows zc ccsLen
    witW.length golden compact).pretty ++ "\n")
  say t0 s!"wrote {filename}: {ccsLen} CCS words, {witW.length} witness words, the assembly \
    {aWords} words and {z.size} columns"
  return 0

/-- `2^17` columns hold `F'` and the reference block, `4 + 4 < 2^17`. -/
theorem lane_h8 : 4 + 4 < 2 ^ 17 := by norm_num

/-- Emits v1's package on the lane cube, at `2^17` columns, into `../vectors/lane_package`. -/
def run (args : List String) : IO UInt32 := do
  match args with
  | [] => emit (ℓz := 17) lane_h8 "../vectors/lane_package"
  | ["--compact"] => emit (ℓz := 17) lane_h8 "../vectors/lane_package_v2" true
  | _ =>
    IO.eprintln "usage: lake exe pgl-lane-package [--compact]"
    return 2

end ProtogaLattice.Export.LanePackage
