import scripts.Create.PublicRegistration
import Lean.Data.Json
import scripts.Create.FPrime
import scripts.Create.Key
import scripts.Create.Prove
import ProtogaLattice.Implementation.Compression.Files.DirectReplay
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes
import ProtogaLattice.Proofs.Compression.Lib.Cube

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane
open CompressedArgument CompressedTranscript CompressedPrefix DirectFile
open CreateHistory (Assembly Cell)
open CreateHistory.Prover (toWord ofWord equality endRow)
attribute [local instance] Circuit.fact_nonSquare_v1

private abbrev Proof := DirectFile.File 3 live valid22

private structure RegisteredLane where
  pp : State
  statement : Statement
  circuit : Assembly
  uncovered : Array Nat

open CreateHistory.PublicRegistration

-- DR-034, DirectFresh.bool_row_nc and folding/setup.rs::LaneSetup::build.
private def uncoveredLanes (circuit : Assembly) : Array Nat := Id.run do
  let count := endRow circuit.cells
  let invalid := circuit.spans.size
  let mut a := Array.replicate count 0
  let mut b := Array.replicate count 0
  let mut minusOne := Array.replicate count false
  for c in circuit.cells[0]! do
    a := a.set! c.row (if c.col > 8 && c.value == 1 && a[c.row]! == 0 then c.col else invalid)
  for c in circuit.cells[1]! do
    if c.col == 0 && c.value == Params.v1Modulus - 1 && !minusOne[c.row]! then
      minusOne := minusOne.set! c.row true
    else
      b := b.set! c.row (if c.col > 8 && c.value == 1 && b[c.row]! == 0 then c.col else invalid)
  for matrix in circuit.cells[2...*] do
    for c in matrix do a := a.set! c.row invalid
  let mut covered := Array.replicate circuit.spans.size false
  for x in a, y in b, neg in minusOne do
    if x > 8 && x < invalid && x == y && neg then covered := covered.set! x true
  let mut result := #[]
  for j in [9:circuit.spans.size] do
    if circuit.spans[j]! == 1 && !covered[j]! then result := result.push j
  return result

private def registration (dir path : System.FilePath) : IO (Fin 3 → RegisteredLane) := do
  let fields ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))
  let pp ← IO.ofExcept (fields.getObjValAs? (Array (Array Nat)) "pp")
  let ends ← IO.ofExcept (fields.getObjValAs? (Array (Array (Array Nat))) "endpoints")
  unless pp.size == 3 && ends.size == 3 do throw (IO.userError "expected the three create lanes")
  let mut tasks := #[]
  for words in pp, endpoints in ends, i in [:3] do
    let #[prior, next] := endpoints | throw (IO.userError "expected a pair of endpoints")
    let statement : Statement := ⟨1, ← state prior, ← state next⟩
    let params ← state words
    let task ← IO.asTask do
      let assembly ← IO.ofExcept (decode (← IO.FS.readBinFile (dir / s!"lane-{i}.bin")))
      unless (← CreateHistory.parameterDigest assembly.cells assembly.spans) == words do
        throw (IO.userError s!"lane {i} registration digest mismatch")
      let uncovered := uncoveredLanes assembly
      unless !uncovered.isEmpty && assembly.spans.size ≥ 2^15 do
        throw (IO.userError s!"lane {i} does not have the live direct profile")
      return (⟨params, statement, assembly, uncovered⟩ : RegisteredLane)
    tasks := tasks.push task
  let registered ← tasks.mapM fun task => IO.ofExcept task.get
  let #[a,b,c] := registered | throw (IO.userError "incomplete registration")
  return ![a,b,c]

private def project (lane : RegisteredLane) (batch : Batch) (named : Chunk 5)
    (publicWords : Array UInt64) (omega : E) (columns : CreateHistory.Prover.Table) (offset : Nat) : E × E := Id.run do
  let a := lane.circuit
  let rows := equality (batch.rho.toArray.map toWord) (max (endRow a.cells) a.spans.size)
  let mut selector : CreateHistory.Prover.E := 0
  let mut weight : CreateHistory.Prover.E := 0
  for j in lane.uncovered do
    selector := selector + rows[j]!
    weight := weight + rows[j]! * columns[offset+j]!
  let mut values := #[]
  let mut power := toWord omega
  for matrix in a.cells do
    let mut known : CreateHistory.Prover.E := 0
    let mut privatePart : CreateHistory.Prover.E := 0
    for c in matrix do
      let coeff := rows[c.row]!.scale c.value.toUInt64
      if c.col == 0 then known := known + coeff
      else if c.col ≤ 8 then known := known + coeff.scale publicWords[c.col-1]!
      else privatePart := privatePart + coeff * columns[offset+c.col]!
    values := values.push (ofWord known)
    weight := weight + power * privatePart
    power := power * toWord omega
  let _ : Inhabited E := ⟨0⟩
  let m := fun j : Fin 4 => named j.succ + values[j.val]!
  let x := named 0
  let fresh := ofWord selector * (x^3 - x) + batch.gamma * (m 0 * m 1 - m 2 + m 3^7)
  return (fresh, ofWord weight)

private def terminal (lanes : Fin 3 → RegisteredLane) (f : Proof) (d : Replay) : Except String Unit := do
  let [wasm, interleaving] := d.fresh | throw "expected the two create batches"
  let chunk := 2^15
  let width := fun i => ((lanes i).circuit.spans.size + chunk - 1) / chunk * chunk
  let size := width 0 + width 1 + width 2
  unless Nat.clog 2 size == live.witnessVars && d.rho.length == live.witnessVars do
    throw "unexpected direct witness layout"
  let columns := equality (d.rho.toArray.map toWord) size
  let mut offset := 0
  let mut main : E := 0
  let mut fresh : E := 0
  for i in List.finRange 3 do
    let lane := lanes i
    let s := lane.statement
    let batch := if i == 2 then interleaving else wasm
    let rounds := Nat.clog 2 (max lane.circuit.spans.size (endRow lane.circuit.cells))
    unless batch.rho.length == rounds && batch.alpha.length == rounds do
      throw s!"lane {i} has a different direct sum-check shape"
    let output := LaneCost.UpdateInput.Fresh.hash lane.pp 1 s.z0 s.zn laneInitAcc
    let publicWords := (Array.ofFn (Fin.append (f.input i) output)).map (·.val.toUInt64)
    let (term, weight) := project lane batch (f.named i) publicWords d.omega columns offset
    fresh := if i == 1 then fresh + batch.beta * term else term
    if i != 0 && batch.value != Compression.Lib.eqEval batch.alpha batch.rho * fresh then
      throw s!"fresh terminal rejected at lane {i}"
    main := main + d.mu^i.val * weight
    offset := offset + width i
  unless d.mainValue == f.witnessValue * main do throw "main terminal rejected"

private def check (lanes : Fin 3 → RegisteredLane) (bytes : Bytes) : Except String (Proof × Replay) := do
  let some key := Key.read key30Bytes | throw "malformed registered key"
  let st := fun i => (lanes i).statement
  let pp := fun i => (lanes i).pp
  let some f := DirectFile.read live valid22 st bytes | throw "rejected direct file"
  for i in List.finRange 3 do
    let initial := LaneCost.UpdateInput.Fresh.hash (pp i) 0 (st i).z0 (st i).z0 laneInitAcc
    unless Array.ofFn (f.input i) == Array.ofFn initial do throw s!"lane {i} initial hash mismatch"
  let some d := replay key pp st f | throw "replay failed"
  terminal lanes f d
  return (f, d)

private def request (f : Proof) (d : Replay) : Lean.Json :=
  let pair := fun x : E => [x.re.val,x.im.val]
  Lean.Json.mkObj [
    ("session", Lean.toJson (d.session.map UInt8.toNat)),
    ("commitment", Lean.toJson (f.witnessCommitment.val.2.val.map UInt8.toNat)),
    ("opening", Lean.toJson (f.opening.2.val.map UInt8.toNat)),
    ("point", Lean.toJson (d.rho.map pair)),
    ("value", Lean.toJson (pair f.witnessValue))]

def main (args : List String) : IO Unit := do
  let test := args.head? == some "--test"
  let [dir,path,proof,output] := if test then args.drop 1 else args
    | throw (IO.userError "expected [--test] public-directory registration.json joint.bin request.json")
  let lanes ← registration dir path
  for i in List.finRange 3 do
    let lane := lanes i
    IO.println s!"Lane {i} registered {lane.circuit.spans.size} columns and {lane.uncovered.size} uncovered lanes"
  let bytes := (← IO.FS.readBinFile proof).data.toList
  let (f,d) ← IO.ofExcept (check lanes bytes)
  IO.FS.writeFile output ((request f d).compress ++ "\n")
  IO.println "Accepted both fresh terminals and the main matrix equation. Akita opening pending."
  if test then
    let inputOffset := DirectFile.header.length
    let freshOffset := inputOffset + 3*32
    let namedOffset := freshOffset + live.rounds.sum*7*16
    let commitmentOffset := namedOffset + 3*5*16
    let countOffset := commitmentOffset + 8 + live.commitmentBytes
    let mainOffset := countOffset + 8
    let valueOffset := mainOffset + live.witnessVars*2*16
    let noncanonical := DirectFile.header ++ List.replicate 8 255 ++ bytes.drop (inputOffset+8)
    for altered in [bytes.set 3 15, bytes.set 4 2, noncanonical, bytes.set commitmentOffset 0,
        bytes.set (commitmentOffset+8) 0, bytes.set countOffset 0, bytes.dropLast, bytes ++ [0]] do
      let .error "rejected direct file" := check lanes altered
        | throw (IO.userError "expected malformed framing to fail decoding")
    IO.println "Rejected eight malformed files."
    let longer := fun i => { lanes i with statement := { (lanes i).statement with
      steps := if i == 2 then 2 else 1 } }
    let .error "rejected direct file" := check longer bytes
      | throw (IO.userError "expected the second fold to fail decoding")
    let changed := fun i => { lanes i with statement := { (lanes i).statement with
      zn := fun j => (lanes i).statement.zn j + 1 } }
    let .error "fresh terminal rejected at lane 1" := check changed bytes
      | throw (IO.userError "expected different endpoints to fail the WASM terminal")
    IO.println "Rejected a second fold and changed public endpoints."
    for (index, expected) in [(inputOffset, "lane 0 initial hash mismatch"),
        (freshOffset, "fresh terminal rejected at lane 1"),
        (namedOffset + 5*16, "fresh terminal rejected at lane 1"),
        (namedOffset + 10*16, "fresh terminal rejected at lane 2"),
        (mainOffset, "main terminal rejected"), (valueOffset, "main terminal rejected")] do
      let .error reason := check lanes (bytes.modify index (· ^^^ 1))
        | throw (IO.userError s!"accepted mutation at byte {index}")
      unless reason == expected do throw (IO.userError s!"unexpected rejection at {index}: {reason}")
      IO.println s!"Rejected mutation at {index} ({reason})."
