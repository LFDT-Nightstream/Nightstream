import ProtogaLattice.Spec.Nebula.Memory.Reference
import VCVio.Algorithms.Sha2
import ProtogaLattice.Implementation.Export.Vectors.LaneFsVectors
import ProtogaLattice.Proofs.Security.StateHash.Lane
import Lean.Data.Json
import scripts.Create
import scripts.Create.FPrime
import scripts.Create.Key
import scripts.Create.KeyCommit
import scripts.Create.Prove
import scripts.Create.JointOrdered
import ProtogaLattice.Implementation.Nebula.Circuit.JointOrdered
import scripts.Create.DirectProve

open ProtogaLattice ProtogaLattice.Protocols.Memory
open ProtogaLattice.Exec.Memory
open ProtogaLattice.Exec.Memory.Joint.Endpoints (Root)
open Lean (Json toJson)

open CreateHistory
open private updateCommitment in CreateHistory.commitment
open private Compress.prepareCompression in Compress.compress

private def checkCapture (wire : ByteArray) (digest : Array ℕ) : IO Unit := do
  let bytes := (VCVio.Algorithms.Sha2.sha256 wire).data.map UInt8.toNat
  unless bytes == digest do throw (IO.userError "wrong create contract digest")

def applicationOutput (c : Capture) (rows : Rows) : IO (Array ℕ) := do
  let eval := fun (form : Form) => do
    let mut x := form.1
    for (column, coefficient) in form.2 do
      let some word := c.values[column]? | throw (IO.userError "invalid application column")
      x := x + coefficient * word
    pure (x % Params.v1Modulus)
  unless rows.size == c.circuit_rows && c.values.all (· < Params.v1Modulus) do
    throw (IO.userError s!"invalid application witness in {c.name}")
  let mut output := #[]
  for row in rows, i in [:rows.size] do
    let [a, b, d] := row | throw (IO.userError "expected three R1CS forms")
    unless (← eval a) * (← eval b) % Params.v1Modulus == (← eval d) do
      throw (IO.userError s!"{c.name} failed application row {i}")
    if let [(0, [(dst, 1)]), (1, []), (0, [(src, 1)])] := row then
      if c.app_out.1 ≤ dst && dst < c.app_out.2 then
        unless dst == c.app_out.1 + output.size && c.app_aux.1 ≤ src && src < c.app_aux.2 do
          throw (IO.userError s!"unexpected output link in {c.name}")
        output := output.push c.values[src]!
  unless output.size == c.app_out.2 - c.app_out.1 do
    throw (IO.userError s!"missing output link in {c.name}")
  return output

def replayMemory (c : Capture) (g : Geometry) : IO (Array (List ℕ) × Array ℕ) := do
  unless c.rom.size == g.romSize && c.ram.size == g.ramSize && c.ops.size == g.bOps &&
      c.rom.all (· < 2^32) && c.ram.all (· < 2^32) do
    throw (IO.userError s!"invalid images or slot count in {c.name}")
  let mut m := initialMachine ⟨g, fun i => c.rom[i]!, fun i => c.ram[i]!⟩
  let mut ops := #[]
  let mut column := c.op_slots.1
  for slot in c.ops do
    let [pad, write, ram, addr, _, value, _] := slot
      | throw (IO.userError "invalid operation width")
    let mut op := OpSlot.padSlot
    let prior := m.ts
    if pad == 0 then
      unless addr < (if ram == 1 then g.ramSize else g.romSize) do
        throw (IO.userError s!"invalid address in {c.name}")
      let cell := m.memory (if ram == 1 then g.romSize + addr else addr)
      let port : PortAccess := ⟨write == 1, ram == 1, addr, cell.value,
        if write == 1 then value else cell.value⟩
      let some next := access g m port | throw (IO.userError s!"invalid access in {c.name}")
      op := ⟨false, port.isWrite, port.isRam, addr, port.vr, port.vw, cell.stamp⟩
      m := next
    let gap := if op.pad then 0 else prior - op.rt
    for bit in op.bits g ++ bitsLE g.wTs gap do
      unless c.values[column]? == some bit.toNat do
        throw (IO.userError s!"{c.name} operation bit differs at column {column}")
      column := column + 1
    ops := ops.push [op.pad.toNat, op.isWrite.toNat, op.isRam.toNat, op.addr, op.vr, op.vw, op.rt]
  unless column == c.op_slots.2 && m.ts == c.final_ts && ops == c.ops do
    throw (IO.userError s!"reference memory disagrees with {c.name}")
  return (ops, Array.ofFn fun i : Fin g.ramSize => (m.memory (g.romSize + i.val)).value)

private structure LaneTrace where
  description : Json
  start : Root
  states : Array Root
  deriving Inhabited

private def laneTrace (c : Capture) (aux : ℕ) (rows : Rows) : IO LaneTrace := do
  let [r, mu, ts, slots, scan, 1, capacity] := c.geometry
    | throw (IO.userError "expected a single step per create")
  let (ops, ram) ← replayMemory c ⟨r, mu, ts, slots, scan, 1, capacity⟩
  let app ← applicationOutput c rows
  let start := c.values.extract c.app_in.1 c.app_in.2
  let boundary (image state : Array ℕ) : Array F :=
    let app := state.toList.map natWord
    let shape := [c.rom.size, image.size, slots, state.size, aux].map natWord
    let program := Joint.digest JointProgram.Domain.rom.tag (c.rom.toList.map natWord)
    let memory := Joint.digest JointProgram.Domain.ram.tag (image.toList.map natWord)
    (Joint.digest JointProgram.Domain.committed.tag (shape ++ program ++ memory ++ app)).toArray
  let initial := boundary c.ram start
  let terminal := boundary ram app
  let root (words : Array F) : Root := fun i => words[i.val]!
  let mut history := #[]
  let mut prior : Root := 0
  for _ in [:3] do
    prior := Joint.Ordered.link prior (root initial) 1 (root terminal)
    history := history.push prior
  let states := history.map fun h => (List.ofFn h).map Fin.val
  return ⟨Json.mkObj [("initial", toJson (initial.map Fin.val)), ("terminal", toJson (terminal.map Fin.val)),
    ("history", toJson states), ("ram", toJson ram), ("app", toJson app), ("ops", toJson ops)], root initial, history⟩

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC
open Lane Lane.CompressedPrefix
open Circuit
open LaneCost.UpdateInput.Fresh (hash)
attribute [local instance] Circuit.fact_nonSquare_v1

private def three {α : Type} (xs : Array α) : IO (Fin 3 → α) := do
  if h : xs.size = 3 then return arrayFn xs h
  else throw (IO.userError "expected three lanes with three history states each")

private def state (xs : Array ℕ) : IO State := do
  unless xs.size == 4 && xs.all (· < Params.v1Modulus) do
    throw (IO.userError "expected four canonical field words")
  return fun i => Fin.ofNat Params.v1Modulus xs[i.val]!

private def words (s : State) := (List.ofFn s).map Fin.val

private structure LaneResult extends Compress.FinalLane where
  folds : Json
  messages : List UInt8
  firstAssignment : Array Nat

private def writeWitness (path : System.FilePath) (witness : Array Nat) (rings : Nat) : IO Unit := do
  let batch := 4096
  IO.FS.withFile path .write fun file => do
    for start in [:rings:batch] do
      let n := min batch (rings - start) * 64
      let words := Prover.arrayOf n fun i => witness[64 * start + i]!.toUInt64
      file.write (Akita.encodeWords words)

private def sameRegistration (a b : JointCircuit.Registration) : Bool :=
  a.inputs == b.inputs && a.spans == b.spans && a.defines == b.defines &&
    a.cells.isEqv b.cells fun m n => m.isEqv n fun x y =>
      x.row == y.row && x.col == y.col && x.value == y.value

private structure LanePlan where
  layout : JointCircuit.Layout
  fragment : JointCircuit.Fragment
  rom : Vector Nat layout.rom

private def samePlan (a b : LanePlan) : Bool :=
  let l := a.layout
  let r := b.layout
  let eq (x y : JointCircuit.Linear) := x.const == y.const && x.terms == y.terms
  l.rom == r.rom && l.ram == r.ram && l.slots == r.slots && l.width == r.width &&
    l.inputs == r.inputs && l.bits == r.bits && a.rom.toArray == b.rom.toArray &&
    a.fragment.output.isEqv b.fragment.output eq &&
    a.fragment.gates.isEqv b.fragment.gates fun x y =>
      eq x.a y.a && eq x.b y.b && eq x.c y.c && eq x.s y.s

private abbrev LaneBlock :=
  JointCircuit.Registration × (JointCircuit.Registration → State → State → IO Block)

private def laneBlock (c : Capture) (app : JointCircuit.Application) (start : Root)
    (layout : JointCircuit.Layout) (registration : Task (Except String JointCircuit.Registration)) :
    IO LaneBlock := do
  let inputs ← (JointCircuit.captureInputs layout c app).toBaseIO
  let registered ← IO.wait registration
  let inputs ← EIO.ofExcept inputs
  let circuit ← IO.ofExcept registered
  return (circuit, fun circuit prior next => do
    let before := (words prior).toArray
    let witness := inputs ++ before ++ (words start).toArray ++ Array.replicate JointProgram.indexBits 0
    let z ← IO.ofExcept (circuit.execute before witness)
    unless z.extract 5 9 == (words next).toArray do throw (IO.userError s!"{c.name} incorrect joint output")
    return ⟨circuit.cells, circuit.spans, circuit.defines.size, z.extract 9 z.size⟩)

private def prepareLane (circuit : CircuitData) (batchWidth : Nat) (r : JointCircuit.Registration) :
    IO (Assembly × State) := do
  let assembly ← assembleMatrices circuit r.cells r.spans r.defines.size
  let pp ← state (← parameterDigest assembly.cells assembly.spans batchWidth)
  return (assembly, pp)

private def traceLane (circuit : CircuitData) (preparation : Task (Except IO.Error (Assembly × State)))
    (blockAt : State → State → IO Block) (history : Fin 3 → State)
    (witnessPath : Nat → System.FilePath) : IO LaneResult := do
  let first ← (blockAt 0 (history 0)).toBaseIO
  let second ← (blockAt (history 0) (history 1)).toBaseIO
  let third ← (blockAt (history 1) (history 2)).toBaseIO
  let prepared ← IO.wait preparation
  let block ← EIO.ofExcept first
  unless block.spans.size == block.values.size do throw (IO.userError "invalid application dimensions")
  let (assembly, pp) ← EIO.ofExcept prepared
  let rings := (assembly.spans.foldl (· + ·) 0 + 63) / 64
  let shape := CreateHistory.Shape
  let kh := mergedKh shape.b shape.dk.cs.degree
  let mut step := initial
  let mut running : Running := laneInitAcc
  let mut witness := #[]
  let mut input := withTab (hash pp 0 0 0 running) id
  let mut folds := #[]
  let mut messages := []
  let mut firstAssignment := #[]
  let mut previousDigits := ByteArray.empty
  let mut previousCommitment := #[]
  for i in List.finRange 3, result in [.ok block, second, third] do
    let next := history i
    let own := (← EIO.ofExcept result).values
    let output := withTab (hash pp (i.val + 1) 0 next running) id
    let vals := columns circuit step pp next input output
    let assignment := #[1] ++ (vals.extract 0 8).map Fin.val ++ vals.map Fin.val ++ own
    if i.val == 0 then firstAssignment := assignment
    let digits ← encode assembly.spans assignment
    let cm ← updateCommitment digits previousDigits previousCommitment
    previousDigits := digits
    previousCommitment := cm
    let fresh : Commitment := fun j => RqC.ofFn fun k =>
      Fin.ofNat Params.v1Modulus cm[64*j.val+k.val]!
    let freshBytes := Duplex.bytesOfElems (q := Params.v1Modulus)
      (cm.toList.map (Fin.ofNat Params.v1Modulus))
    messages := messages ++ freshBytes
    if i.val == 2 then
      return ⟨⟨pp, output, ⟨running, fresh, input⟩, assembly, witness, digits⟩, toJson folds, messages, firstAssignment⟩
    let statement : FoldStatement := ⟨Duplex.bytesOfElems (List.ofFn pp), i.val,
      running, fresh, Fin.append input output⟩
    let proof ← prove statement assembly.cells assembly.spans witness digits
    messages := messages ++ proof
    let some π := decodeStackProof (q := Params.v1Modulus) (r := 2) 64 6 19 kh kh (4 + 2) 1 proof
      | throw (IO.userError "could not decode generated fold proof")
    match laneFsCheck shape.xof shape.dk.cs shape.b shape.L shape.idx shape.bits statement proof with
    | .error reason => throw (IO.userError s!"fold {i} rejected {repr reason}")
    | .ok (folded, _) =>
      let ch := laneChallenges shape.xof statement π
      let digest := Circuit.laneAccDigest 2 Params.v1.words folded
      folds := folds.push (Json.mkObj [
        ("input", toJson (words input)), ("output", toJson (words output)),
        ("challenges", Export.LaneFs.challengesJson ch),
        ("digest", toJson (digest.map Fin.val)),
        ("accumulator", toJson ((Circuit.laneAccElems 2 folded).map Fin.val))])
      step := ⟨i.val + 1, next, running, fresh, statement.state, π⟩
      witness ← carry witness digits ch.c
      writeWitness (witnessPath i.val) witness rings
      running := folded
      input := output
  throw (IO.userError "missing final assignment")

open Std.Internal.Parsec Std.Internal.Parsec.String in
private def compactArray {α : Type} (item : Parser α) : Parser (Array α) := do
  skipChar '['
  let mut xs := #[]
  if (← peek!) != ']' then
    xs := xs.push (← item)
    while (← peek!) == ',' do
      skip
      xs := xs.push (← item)
  skipChar ']'
  return xs

open Std.Internal.Parsec.String in
private def compactPair {α : Type} (value : Parser α) : Parser (Nat × α) := do
  skipChar '['
  let key ← Json.Parser.nat
  skipChar ','
  let x ← value
  skipChar ']'
  return (key, x)

open Std.Internal.Parsec Std.Internal.Parsec.String in
private def parseRows (text : String) : Except String (Array Rows) :=
  let terms := compactArray (compactPair Json.Parser.nat)
  let forms := compactArray (compactPair (Array.toList <$> terms))
  let rows := compactArray (Array.toList <$> forms)
  match Parser.run (compactArray rows <* eof) text with
  | .ok xs => .ok xs
  | .error _ => Json.parse text >>= Lean.fromJson?

private def prepareLanes (dir : System.FilePath) (captures : Array Capture) (text : String) :
    IO (Array Nat × (Fin 3 → Fin 3 → State) × Array (Task (Except IO.Error LaneBlock))) := do
  let #[wasm, interleaving] ← IO.ofExcept (parseRows text)
    | throw (IO.userError "expected WASM and interleaving constraints")
  let constraints := #[wasm, wasm, interleaving]
  let preparing ← (captures.zip constraints).mapM fun (c, rows) => IO.asTask do
    let app ← JointCircuit.application c rows
    let candidate := Task.spawn fun _ =>
      let plan := JointCircuit.captureFragment c app
      (⟨plan.1, plan.2, ⟨c.rom, rfl⟩⟩ : LanePlan)
    let trace ← (laneTrace c app.inputs.size rows).toBaseIO
    return (app, candidate, trace)
  let prepared ← (preparing.mapM IO.wait).toIO
  let lanes ← prepared.mapM liftExcept
  let widths := lanes.map (·.1.inputs.size)
  let traces ← lanes.mapM fun lane => liftExcept lane.2.2
  let histories ← three (← traces.mapM fun t => three t.states)
  IO.FS.writeFile (dir / "history.json") ((Json.mkObj [("lanes", toJson (traces.map LaneTrace.description))]).compress ++ "\n")
  let mut plans := #[]
  let mut registrations := #[]
  for c in captures, (app, candidate, _) in lanes, trace in traces do
    let key := candidate.get
    let registration := match plans.find? (fun p => samePlan p.1 key) with
      | some p => p.2
      | none => Task.spawn fun _ => JointCircuit.registerOrdered key.layout key.fragment key.rom
    plans := plans.push (key, registration)
    registrations := registrations.push (← IO.asTask (laneBlock c app trace.start key.layout registration))
  return (widths, histories, registrations)

def main (args : List String) : IO Unit := do
  let [directory] := args | throw (IO.userError "expected the create fixture directory")
  let dir : System.FilePath := directory
  let commitment := Task.spawn fun _ => Akita.commitSetup
  let input ← IO.ofExcept (Json.parse (← IO.FS.readFile (dir / "input.json")))
  checkCapture (← IO.FS.readBinFile (dir / "authorized-amount.wasm"))
    (← IO.ofExcept (input.getObjValAs? (Array ℕ) "digest"))
  let captures ← IO.ofExcept (input.getObjValAs? (Array Capture) "lanes")
  unless captures.map (·.name) == #["Coord(1)", "Utxo(0)", "interleaving"] do
    throw (IO.userError "expected the coordinator, UTXO and interleaving in order")
  let rows ← IO.FS.readFile (dir / "rows.json")
  let lanesTask ← IO.asTask do
    let lanes ← prepareLanes dir captures rows
    let setup ← IO.asTask do
      discard (IO.wait commitment)
      Compress.prepareCompression
    return (lanes, setup)
  let circuit := circuitData ()
  let ((widths, histories, registrations), setupTask) ← EIO.ofExcept (← IO.wait lanesTask)
  let registered ← (registrations.mapM IO.wait).toIO
  let blocks ← try registered.mapM liftExcept catch e =>
    discard (IO.wait setupTask)
    throw e
  let batchWidth := circuit.firstColumn + blocks.foldl (fun n block => max n block.1.spans.size) 0
  let mut preparations := #[]
  let mut tasks := #[]
  for (r, blockAt) in blocks, i in List.finRange 3 do
    let (registration, preparation) ← match preparations.find? (fun p => sameRegistration p.1 r) with
      | some p => pure p
      | none => pure (r, ← IO.asTask (prepareLane circuit batchWidth r) Task.Priority.max)
    preparations := preparations.push (registration, preparation)
    let task ← IO.asTask <| traceLane circuit preparation (blockAt registration) (histories i) fun j =>
      dir / s!"witness-{i}-{j}.bin"
    tasks := tasks.push task
  let outcomes ← (tasks.mapM IO.wait).toIO
  let setup ← IO.wait setupTask
  let results ← outcomes.mapM liftExcept
  let parameters := Json.mkObj [("aux", toJson widths), ("pp", toJson (results.map (words ·.pp)))]
  let all := results.toList.flatMap LaneResult.messages
  let folds := results.map LaneResult.folds
  let fresh := results.map (words ·.output)
  let lanes ← three results
  let wire := CompressedPrefix.header ++ CompressedPrefix.bytes 3 Compress.steps (fun i => (lanes i).part)
  let direct := withTab (fun i : Fin 3 =>
    let lane := lanes i
    (⟨lane.assembly, lane.pp, histories i 0, lane.firstAssignment⟩ : DirectProve.LaneInput)) id
  let final := withTab (fun i => (lanes i).toFinalLane) id
  let directTask ← IO.asTask (DirectProve.prove direct)
  let compressed ← (EIO.ofExcept setup >>= fun compress =>
    compress final (fun i => histories i 2)).toBaseIO
  let directBytes ← EIO.ofExcept (← IO.wait directTask)
  IO.FS.writeBinFile (dir / "direct.bin") directBytes
  IO.FS.writeFile (dir / "parameters.json") (parameters.compress ++ "\n")
  IO.FS.writeBinFile (dir / "messages.bin") ⟨all.toArray⟩
  let (proof, session) ← EIO.ofExcept compressed
  let argument := (CompressedArgument.argumentCodec Compress.steps (fun _ => true)).encode proof
  IO.FS.writeBinFile (dir / "joint.bin") ⟨(wire ++ argument).toArray⟩
  let json := Json.mkObj [("lanes", toJson folds), ("fresh", toJson fresh), ("session", toJson session)]
  IO.FS.writeFile (dir / "folds.json") (json.compress ++ "\n")
