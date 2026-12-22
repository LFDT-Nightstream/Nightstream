import ProtogaLattice.Proofs.FPrime.V2Key28
import ProtogaLattice.Implementation.Export.Circuits.LanePackageVectors

/-! # The radix-7 lane package and its golden base step -/

set_option compiler.extract_closed false

namespace ProtogaLattice.Export.LanePackageKey28

open ProtogaLattice.Export.LanePackage (layoutJson layoutAdds spanRunsJson mixedSpans failingRowsUpTo)
open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC Lean
open ProtogaLattice.Export.Package (seed ccsWordCount ccsBytes ppDigestS ppDigestS_eq encBatches
  permsAreV1 zOf padded readsLocal regionWords failingRows columnsJson referenceJson writeWords say)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_nonSquare_v1
variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (B : Block Q 4) (spans : List Span)

def laneShape := v2Key28LaneBase h8 seed B spans

def xc (seed : List UInt8) (rs : List (Row Q)) : LaneIVC Q 2 64 64 16 6 18 ℓz 4 3 1 :=
  (laneShape h8 B spans).withCCS seed
    (compileCells (2 ^ (6 + 18)) (2 ^ ℓz) 4 (linkRows 4 ++ rs.map (Row.shift (1 + 4 + 4)))) h8

theorem xc_eq (rs : List (Row Q)) :
    xc h8 B spans seed rs = (laneShape h8 B spans).withCCS seed
      (linkedCCS (2 ^ (6 + 18)) 4 rs (2 ^ ℓz)) h8 := by
  have eq : ∀ (c c' : FqCCS Q (2 ^ (6 + 18)) (2 ^ ℓz) 4) (h : c.w + c.w < 2 ^ ℓz)
      (h' : c'.w + c'.w < 2 ^ ℓz), c = c' →
      (laneShape h8 B spans).withCCS seed c h = (laneShape h8 B spans).withCCS seed c' h' := by
    rintro c _ _ _ rfl
    rfl
  exact eq _ _ _ _ (compile_eq _ _ _ _).symm

def inp (key : Fin 4 → Fin Q) : Protocols.IVC.Input (laneShape h8 B spans).types :=
  ⟨key, 0, Package.z0, Package.z0, laneInitAcc, (fun _ => 0, fun _ => 0), fun _ => 0,
    (laneShape h8 B spans).zeroProof⟩

def firstNonce (ys : List (Fin Q)) : Option (Fin Q) :=
  (List.range 256).findSome? fun n =>
    let nonce := Fin.ofNat Q n
    let c : RqC Q 64 := challengeOfDraw (boundedNonceDraw (drawBytes ys) nonce)
    let coeffs := fun j => centre (c.coeff j)
    if (List.finRange 32).all (fun k => eval32SqQ15 coeffs k ≤ (q15ThresholdSq 27 : ℤ))
    then some nonce else none

@[noinline] def inputColumns (key : Fin 4 → Fin Q) (zNext sIn sOut : Fin 4 → Fin Q) :
    Option (Array (Fin Q)) := do
  let shape := laneShape h8 B spans
  let input := inp h8 B spans key
  let outs := SamplerContract.requests shape
    ⟨Duplex.bytesOfElems (List.ofFn key), Q - 1, input.running, input.fresh.1, input.fresh.2⟩ input.proof
  let nonces ← (List.range 4).mapM fun i => firstNonce (outs.getD (28 + i) [])
  let sl := Key28.slot shape
  let vals := (laneInputVals shape input zNext sIn sOut, fun (i : Fin 4) (_ : Fin 1) => nonces.getD i.val 0)
  return ((List.range sl.width).map fun j => sl.coord vals j).toArray

def packageTheorems : List String :=
  ["ProtogaLattice.Export.LanePackageKey28.xc_eq", "ProtogaLattice.Exec.Circuit.Key28.circuit_eq", "ProtogaLattice.Exec.Circuit.v2Key28_fprime_sound",
   "ProtogaLattice.Exec.Circuit.v2Key28_fprime_encodes", "ProtogaLattice.Exec.Circuit.v2Key28_fprime_base"]

def accParts : List (String × ℕ) :=
  [("cm", (rSlot.vec 16).width), ("r", ((eSlot 2).vec (6 + 18)).width),
    ("lam", ((eSlot 2).vec 3).width), ("mu0", (eSlot 2).width),
    ("K", (((eSlot 2).vec 64).vec 4).width), ("Y", (rSlot.vec 2).width),
    ("beta", (rSlot.vec 1).width), ("e", rSlot.width), ("u", rSlot.width)]

def proofParts (degree : ℕ) : List (String × ℕ) :=
  [("lo", (((eSlot 2).vec (mergedKh 4 degree)).vec 6).width),
    ("hi", (((eSlot 2).vec (mergedKh 4 degree)).vec 18).width),
    ("v1", ((eSlot 2).vec (4 + 2)).width), ("v0", ((eSlot 2).vec (4 + 2)).width),
    ("Y1", (rSlot.vec 2).width), ("Y0", (rSlot.vec 2).width), ("F", (rSlot.vec 1).width)]
def layout (degree : ℕ) : List (String × ℕ × List (String × ℕ)) :=
  let parts := accParts
  [("h_in", 4, []), ("x", 4, []), ("key", 4, []), ("iteration", 1, []), ("z0", 4, []),
    ("zi", 4, []), ("z_next", 4, []), ("acc", (parts.map (·.2)).sum, parts),
    ("fresh_cm", (rSlot.vec 16).width, []), ("fresh_x", 4 + 4, []),
    ("proof", (proofSlot 2 6 18 (mergedKh 4 degree) (mergedKh 4 degree) (4 + 2) 1).width,
      proofParts degree), ("nonces", 4, [])]

def lanesJson (spans : List Span) (head : ℕ) : List (String × Json) :=
  [("rule", Json.str ("the lanes in column order: column c in 1..head on lanes 23 (c - 1) to " ++
      "23 c - 1, its balanced base-7 digit i on lane 23 (c - 1) + i; column head + j by span j " ++
      "after them and the spans before it, a field span on 23 lanes and a lane span on one; " ++
      "lane l is coefficient l mod 64 of ring element l / 64; every other column on no lane")),
    ("digits", toJson (23 : ℕ)), ("head", toJson head), ("spans", spanRunsJson spans),
    ("elements", toJson (spanElements 64 23 head spans)),
    ("words", toJson (spanWords head spans).length)]

def metadata (ℓz : ℕ) (spans : List Span) (lay : List (String × ℕ × List (String × ℕ)))
    (inputs columns rowCount zc ccsLen witLen : ℕ) (golden : List (String × Json)) : Json :=
  let file (n : String) := Json.str (n ++ ".bin.xz")
  Json.mkObj ([
    ("schema", Json.str "pgl-vectors/lane_package_key28/fprime_key28/v1"),
    ("q", Json.str (toString Q)), ("rows", toJson (2 ^ (6 + 18) : ℕ)),
    ("columns", toJson (2 ^ ℓz : ℕ)), ("ring_elements", toJson (2 ^ 18 : ℕ)),
    ("ring_degree", toJson (64 : ℕ)), ("kappa", toJson (16 : ℕ)),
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
    golden ++ [("theorems", Json.arr (packageTheorems.map Json.str).toArray)])

@[noinline] def aloneOf (ops : List (Op Q)) : FqCCS Q (2 ^ (6 + 18)) (2 ^ ℓz) 4 :=
  (xc h8 B spans seed (rows ops)).dk.cs

def emit (dir : System.FilePath) : IO UInt32 := do
  let t0 ← IO.monoMsNow
  let B := chainApp.block
  let spans := B.fields
  let shape := laneShape h8 B spans
  let ops := Key28.ops shape
  unless permsAreV1 ops do
    IO.eprintln "lane package: a batch's Poseidon2 is not v1"
    return 1
  say t0 s!"ops {ops.length}"
  let rs := rows ops
  let nrows := rs.length
  let inputs := (Key28.slot shape).width
  let columns := inputs + width ops
  let zc := laneZiColumn (laneShape h8 B spans)
  say t0 s!"F' rows {nrows}, columns {columns}; with the link rows, the constant, the public \
    columns and the reference block, {4 + 4 + nrows + B.rows.length} rows of {2 ^ (6 + 18)} and \
    {1 + 4 + 4 + columns + B.k} columns of {2 ^ ℓz}"
  unless 4 + 4 + nrows + B.rows.length ≤ 2 ^ (6 + 18) ∧ 1 + 4 + 4 + columns + B.k ≤ 2 ^ ℓz do
    IO.eprintln s!"lane package: F' with the reference block does not fit"
    return 1
  unless zc + (4 + 4) ≤ columns ∧ readsLocal B do
    IO.eprintln "lane package: the block's columns do not land in order on F''s"
    return 1
  let head := 1 + 4 + 4 + columns
  unless head = v2Key28LaneFirstColumn ∧ spanElements 64 23 head spans ≤ 2 ^ 18 do
    return 1
  let lay := layout shape.dk.cs.degree
  unless layoutAdds lay inputs do
    IO.eprintln s!"lane package: the layout's widths are not laneInSlot's {inputs}"
    return 1
  let X := xc h8 B spans seed (assemble rs zc columns B)
  let cs := X.dk.cs
  say t0 s!"assembled cells {(cs.mats 0).length} {(cs.mats 1).length} {(cs.mats 2).length}"
  let pp := ppDigestS X.sponge X.params X.dk.seed 16 (2 ^ 18) cs X.layWords
  say t0 s!"pp {ProtogaLattice.Export.hex pp}"
  let z0 := Package.z0
  let key : Fin 4 → Fin Q := Package.ofList (Duplex.elemsOfBytes pp)
  let U0 : LaneAccC (RqC Q 64) (Fq2 Q 2) 16 6 18 4 3 1 64 := laneInitAcc

  let d0 : Fin 4 → Fin Q := Package.ofList (Duplex.elemsOfBytes (X.xof.digest U0))
  let z1l := (Poseidon2.permute Poseidon2.v1 (List.ofFn z0 ++ List.replicate 12 0)).take 4
  let z1 : Fin 4 → Fin Q := Package.ofList z1l
  let stateLink (i : ℕ) (z : Fin 4 → Fin Q) : Fin 4 → Fin Q :=
    X.stateHash ⟨key, i, z0, z, U0⟩
  let sIn := stateLink 0 z0
  let sOut := stateLink 1 z1
  say t0 s!"states {(sIn 0).val} {(sOut 0).val}"
  let some ins := inputColumns h8 B spans key z1 sIn sOut | do
    IO.eprintln "base step exhausted the bounded nonce range"
    return 1
  say t0 s!"inputs {inputs}, nonces {(ins.extract (inputs - 4) inputs).map Fin.val}"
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
      ("nonces", toJson ((ins.extract (inputs - 4) inputs).map Fin.val)),
      ("u0", Json.mkObj [("digest", Package.elems d0)]),
      ("h_in", Package.elems sIn), ("x", Package.elems sOut)])]
  let mixed := mixedSpans B.k
  let ppMixed := ppDigestS X.sponge X.params X.dk.seed 16 (2 ^ 18) cs
    (spanWords head mixed)
  say t0 s!"mixed pp {ProtogaLattice.Export.hex ppMixed}"
  let places := (List.range B.k).map fun j =>
    let p := spanPlace 23 head mixed (head + j)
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
  let filename := "fprime_key28.json"
  IO.FS.writeFile (dir / filename) ((metadata ℓz spans lay inputs columns nrows zc ccsLen
    witW.length golden).pretty ++ "\n")
  say t0 s!"wrote {filename}: {ccsLen} CCS words, {witW.length} witness words, the assembly \
    {aWords} words and {z.size} columns"
  return 0

end ProtogaLattice.Export.LanePackageKey28
