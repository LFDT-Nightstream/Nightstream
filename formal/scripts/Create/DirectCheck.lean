import scripts.Create.W22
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
open CreateHistory.Prover (endRow)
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

private def eqTable : List E → Array E
  | [] => #[1]
  | r :: rest =>
    let tail := eqTable rest
    Array.ofFn fun i : Fin (2 * tail.size) =>
      let w := tail[i.val / 2]?.getD 0
      if i.val % 2 = 1 then r * w else (1 - r) * w

private def readAt (t : Array E) (i : ℕ) : E := t[i]?.getD 0

private def width (lane : RegisteredLane) : ℕ :=
  ((lane.circuit.spans.size + 2^15 - 1) / 2^15) * 2^15

private def rounds (lane : RegisteredLane) : ℕ :=
  Nat.clog 2 (max lane.circuit.spans.size (endRow lane.circuit.cells))

private def offset (lanes : Fin 3 → RegisteredLane) : Fin 3 → ℕ :=
  ![0,width (lanes 0),width (lanes 0) + width (lanes 1)]

private def initialHash (lane : RegisteredLane) : State :=
  LaneCost.UpdateInput.Fresh.hash lane.pp 0 lane.statement.z0 lane.statement.z0 laneInitAcc

private def publicColumn (lane : RegisteredLane) (input : State) : ℕ → E :=
  let s := lane.statement
  let output := LaneCost.UpdateInput.Fresh.hash lane.pp 1 s.z0 s.zn laneInitAcc
  let words := Array.ofFn (Fin.append input output)
  fun col => if col = 0 then 1 else Fq2.ofBase (words[col-1]?.getD 0)

private def laneEntries (lane : RegisteredLane) (j : Fin 5) : Array Cell :=
  if j.val = 0 then lane.uncovered.map (fun i => ⟨i,i,1⟩)
  else lane.circuit.cells[j.val - 1]?.getD #[]

private def coefficient (c : Cell) : E := Fq2.ofBase (Fin.ofNat Params.v1Modulus c.value)

private def project (lane : RegisteredLane) (input : State) (start : ℕ)
    (rows columns : ℕ → E) (j : Fin 5) : E × E :=
  let known := publicColumn lane input
  (laneEntries lane j).foldl (fun (p : E × E) c =>
    let w := rows c.row * coefficient c
    if c.col ≤ 8 then (p.1 + w * known c.col, p.2)
    else (p.1, p.2 + w * columns (start + c.col))) (0,0)

private def select (lane : RegisteredLane) (rows : ℕ → E) : E :=
  lane.uncovered.foldl (fun s i => s + rows i) 0

private def freshResidual (gamma mask : E) (v : Fin 5 → E) : E :=
  mask * (v 0 ^ 3 - v 0) + gamma * (v 1 * v 2 - v 3 + v 4 ^ 7)

private def evaluateLane (lane : RegisteredLane) (input : State) (named : Chunk 5)
    (start : ℕ) (b : Batch) (omega : E) (columns : Array E) : E × E :=
  let rows := readAt (eqTable b.rho)
  let values := Array.ofFn (project lane input start rows (readAt columns))
  let v := fun j : Fin 5 => values[j.val]?.getD (0,0)
  (freshResidual b.gamma (select lane rows) (fun j => (v j).1 + named j),
   ∑ j : Fin 5, (v j).2 * omega ^ j.val)

private def terminal {profile : Profile} {valid : Bytes → Bool} (lanes : Fin 3 → RegisteredLane)
    (f : DirectFile.File 3 profile valid) (d : Replay) : Except String Unit := do
  let [wasm, interleaving] := d.fresh | throw "expected the two create batches"
  let size := offset lanes 2 + width (lanes 2)
  unless Nat.clog 2 size == profile.witnessVars && d.rho.length == profile.witnessVars do
    throw "unexpected direct witness layout"
  let [n,m] := profile.rounds | throw "expected two create batches"
  unless rounds (lanes 0) == n && rounds (lanes 1) == n && rounds (lanes 2) == m &&
      wasm.rho.length == n && wasm.alpha.length == n && interleaving.rho.length == m &&
      interleaving.alpha.length == m do throw "unexpected direct sum-check shape"
  let columns := eqTable d.rho
  let atLane := fun i b => evaluateLane (lanes i) (f.input i) (f.named i)
    (offset lanes i) b d.omega columns
  let a := atLane 0 wasm
  let b := atLane 1 wasm
  unless wasm.value == Compression.Lib.eqEval wasm.alpha wasm.rho * (a.1 + wasm.beta * b.1) do
    throw "fresh terminal rejected at lane 1"
  let c := atLane 2 interleaving
  unless interleaving.value == Compression.Lib.eqEval interleaving.alpha interleaving.rho * c.1 do
    throw "fresh terminal rejected at lane 2"
  unless d.mainValue == f.witnessValue * (a.2 + d.mu * b.2 + d.mu^2 * c.2) do
    throw "main terminal rejected"

private def checkInitial {profile : Profile} {valid : Bytes → Bool} (lanes : Fin 3 → RegisteredLane)
    (f : DirectFile.File 3 profile valid) (i : Fin 3) :
    Except String Unit := do
  unless Array.ofFn (f.input i) == Array.ofFn (initialHash (lanes i)) do
    throw s!"lane {i} initial hash mismatch"

private def checkProfile (profile : Profile) (valid : Bytes → Bool)
    (lanes : Fin 3 → RegisteredLane) (bytes : Bytes) :
    Except String (DirectFile.File 3 profile valid × Replay) := do
  let some key := Key.read key30Bytes | throw "malformed registered key"
  let st := fun i => (lanes i).statement
  let pp := fun i => (lanes i).pp
  let some f := DirectFile.read profile valid st bytes | throw "rejected direct file"
  checkInitial lanes f 0
  checkInitial lanes f 1
  checkInitial lanes f 2
  let some d := replay key pp st f | throw "replay failed"
  terminal lanes f d
  return (f, d)

private def check := checkProfile live valid22

private def checkWithOpening (lanes : Fin 3 → RegisteredLane) (bytes : Bytes)
    (opening : Bytes → Bytes → List E → E → Bytes → Bool) : Except String Unit := do
  let (f,d) ← check lanes bytes
  unless opening d.session f.witnessCommitment.val.2.val d.rho f.witnessValue f.opening.2.val do
    throw "Akita opening rejected"

private def verifyOpening (session commitment : Bytes) (point : List E) (v : E)
    (proof : Bytes) : Bool :=
  (W22.verify session commitment point v proof).isSome

private def testOpening (f : Proof) (d : Replay) : IO Unit := do
  let cm := f.witnessCommitment.val.2.val
  let proof := f.opening.2.val
  let alter := fun (bs : Bytes) i => bs.modify i (· ^^^ 1)
  let reject := fun (name : String) (result : Bool) => do
    if result then throw (IO.userError s!"accepted altered W22 {name}")
  let check := verifyOpening
  reject "session" (check (alter d.session 0) cm d.rho f.witnessValue proof)
  reject "commitment" (check d.session (alter cm (cm.length-1)) d.rho f.witnessValue proof)
  reject "point" (check d.session cm (d.rho.modify 21 (· + 1)) f.witnessValue proof)
  reject "value" (check d.session cm d.rho (f.witnessValue + 1) proof)
  for index in [0, proof.length/2, proof.length-1] do
    reject s!"opening byte {index}" (check d.session cm d.rho f.witnessValue (alter proof index))
  reject "truncated opening" (check d.session cm d.rho f.witnessValue proof.dropLast)
  reject "trailing data" (check d.session cm d.rho f.witnessValue (proof ++ [0]))
  IO.println "Rejected nine changes to the W22 opening and its public inputs."

private def request (f : Proof) (d : Replay) : Lean.Json :=
  let pair := fun x : E => [x.re.val,x.im.val]
  Lean.Json.mkObj [
    ("session", Lean.toJson (d.session.map UInt8.toNat)),
    ("commitment", Lean.toJson (f.witnessCommitment.val.2.val.map UInt8.toNat)),
    ("opening", Lean.toJson (f.opening.2.val.map UInt8.toNat)),
    ("point", Lean.toJson (d.rho.map pair)),
    ("value", Lean.toJson (pair f.witnessValue))]

def CreateHistory.checkDirectTerminal (args : List String) : IO Unit := do
  let test := args.head? == some "--test"
  let (dir,path,proof,output) ← match (if test then args.drop 1 else args) with
    | [dir,path,proof] => pure (dir,path,proof,none)
    | [dir,path,proof,output] => pure (dir,path,proof,some output)
    | _ => throw (IO.userError "expected [--test] public-directory registration.json joint.bin [request.json]")
  let lanes ← registration dir path
  for i in List.finRange 3 do
    let lane := lanes i
    IO.println s!"Lane {i} registered {lane.circuit.spans.size} columns and {lane.uncovered.size} uncovered lanes"
  let bytes := (← IO.FS.readBinFile proof).data.toList
  IO.ofExcept (checkWithOpening lanes bytes verifyOpening)
  IO.println "Accepted both fresh terminals, the main matrix equation and the W22 opening."
  if test || output.isSome then
    let (f,d) ← IO.ofExcept (check lanes bytes)
    if let some file := output then IO.FS.writeFile file ((request f d).compress ++ "\n")
    if !test then return
    testOpening f d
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
