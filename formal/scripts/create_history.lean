import ProtogaLattice.Spec.Nebula.Memory.Reference
import tests.Exec.ExecChange
import VCVio.Algorithms.Sha2
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes
import ProtogaLattice.Implementation.Compression.Transcript.Replay
import ProtogaLattice.Implementation.Export.Vectors.LaneFsVectors
import ProtogaLattice.Proofs.Security.StateHash.Lane
import Lean.Data.Json

open ProtogaLattice ProtogaLattice.Tests.ExecChange ProtogaLattice.Protocols.Memory
open ProtogaLattice.Exec.Memory
open Lean (Json toJson)

structure Capture where
  name : String
  geometry : List ℕ
  circuit_rows : ℕ
  app_aux : ℕ × ℕ
  op_slots : ℕ × ℕ
  rom : Array ℕ
  ram : Array ℕ
  app_in : ℕ × ℕ
  app_out : ℕ × ℕ
  values : Array ℕ
  ops : Array (List ℕ)
  final_ts : ℕ
  deriving Lean.FromJson

def transactionId (wire : ByteArray) (digest : Array ℕ) : IO Id := do
  let bytes := (VCVio.Algorithms.Sha2.sha256 wire).data.map UInt8.toNat
  unless bytes == digest do throw (IO.userError "wrong create transaction digest")
  return fun i =>
    let start := 4 * i.val
    natWord ((bytes.extract start (start + 4)).foldr (fun b n => b + 256 * n) 0)

abbrev Form := ℕ × List (ℕ × ℕ)
abbrev Rows := Array (List Form)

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

def laneTrace (tx : Id) (c : Capture) (aux : ℕ) (rows : Rows) : IO (Json × Array Root) := do
  let [r, mu, ts, slots, scan, 1, capacity] := c.geometry
    | throw (IO.userError "expected a single step per create")
  let (ops, ram) ← replayMemory c ⟨r, mu, ts, slots, scan, 1, capacity⟩
  let app ← applicationOutput c rows
  let start := c.values.extract c.app_in.1 c.app_in.2
  let boundary (image state : Array ℕ) : Array F :=
    (Joint.root slots aux c.rom.toList image.toList (state.toList.map natWord)).toArray
  let initial := boundary c.ram start
  let terminal := boundary ram app
  let root (words : Array F) : Root := fun i => words[i.val]!
  let mut history := #[]
  let mut prior := Array.replicate 4 (0 : F)
  for _ in [:3] do
    prior := Array.ofFn (advance (root prior) ⟨tx, root initial, root terminal⟩)
    history := history.push (root prior)
  let states := history.map fun h => (List.ofFn h).map Fin.val
  return (Json.mkObj [("initial", toJson (initial.map Fin.val)), ("terminal", toJson (terminal.map Fin.val)),
    ("history", toJson states), ("ram", toJson ram), ("app", toJson app), ("ops", toJson ops)], history)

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

structure FoldTrace where
  folds : Json
  output : List ℕ
  part : Part

private def replayLane (lane : Fin 3) (pp : State) (history : Fin 3 → State) :
    StateT (List UInt8) IO FoldTrace := do
  let cm := (LaneAccCodec.ringWord (q := Params.v1Modulus) (N := 64) (by decide)).vector 17
  -- VerifierCompact.check_fold reduces the registered v1 CCS to its public link rows.
  let shape := v1LaneBase (ℓz := 17) (by decide) [] ⟨0, []⟩ []
  let xof := shape.xof
  let kh := mergedKh shape.b shape.dk.cs.degree
  let size := stackProofLen 64 6 19 kh kh (4 + 2) 1
  let mut running : Running := laneInitAcc
  let mut input := withTab (hash pp 0 0 0 running) id
  let mut folds := #[]
  for i in List.finRange 2 do
    let some (fresh, bytes) := readFixed cm (← get)
      | throw (IO.userError s!"lane {lane} fold {i} has an invalid commitment")
    let (proof, rest) := bytes.splitAt size
    set rest
    let output := withTab (hash pp (i.val + 1) 0 (history i.castSucc) running) id
    let statement := LaneStatement.mk (Duplex.bytesOfElems (List.ofFn pp)) i.val running fresh
      (Fin.append input output)
    match laneFsCheck xof shape.dk.cs shape.b shape.L shape.idx shape.bits statement proof with
    | .error reason => throw (IO.userError s!"lane {lane} fold {i} rejected {repr reason}")
    | .ok (folded, _) =>
      let some π := decodeStackProof (q := Params.v1Modulus) (r := 2) 64 6 19 kh kh (4 + 2) 1 proof
        | throw (IO.userError "accepted fold failed to decode")
      let digest := Circuit.laneAccDigest 2 Params.v1.words folded
      folds := folds.push (Json.mkObj [
        ("input", toJson (words input)), ("output", toJson (words output)),
        ("challenges", Export.LaneFs.challengesJson (laneChallenges xof statement π)),
        ("digest", toJson (digest.map Fin.val)),
        ("accumulator", toJson ((Circuit.laneAccElems 2 folded).map Fin.val))])
      running := folded
      input := output
  let some (fresh, rest) := readFixed cm (← get)
    | throw (IO.userError s!"lane {lane} has an invalid last commitment")
  set rest
  return ⟨toJson folds, words (hash pp 3 0 (history 2) running), ⟨running, fresh, input⟩⟩

def main (args : List String) : IO Unit := do
  let [directory] := args | throw (IO.userError "expected the create fixture directory")
  let dir : System.FilePath := directory
  let read := fun name : String => do IO.ofExcept (Json.parse (← IO.FS.readFile (dir / name)))
  let input ← read "input.json"
  let tx ← transactionId (← IO.FS.readBinFile (dir / "create.cbor"))
    (← IO.ofExcept (input.getObjValAs? (Array ℕ) "digest"))
  let captures ← IO.ofExcept (input.getObjValAs? (Array Capture) "lanes")
  let params ← read "parameters.json"
  let widths ← IO.ofExcept (params.getObjValAs? (Array ℕ) "aux")
  unless captures.map (·.name) == #["Coord(1)", "Utxo(0)", "interleaving"] && widths.size == 3 do
    throw (IO.userError "expected the coordinator, UTXO and interleaving in order")
  let #[wasm, interleaving] ← IO.ofExcept (Lean.fromJson? (α := Array Rows) (← read "rows.json"))
    | throw (IO.userError "expected WASM and interleaving constraints")
  let traces ← ((captures.zip widths).zip #[wasm, wasm, interleaving]).mapM fun ((c, width), rows) =>
    laneTrace tx c width rows
  let histories ← three (← traces.mapM fun (_, states) => three states)
  let raw ← IO.ofExcept (params.getObjValAs? (Array (Array ℕ)) "pp")
  let pp ← three (← raw.mapM state)
  let statements := fun i : Fin 3 => (⟨3, 0, histories i 2⟩ : Statement)
  let some key := CompressedTranscript.Key.read CompressedTranscript.key30Bytes
    | throw (IO.userError "invalid registered verification key")
  let messages := (← IO.FS.readBinFile (dir / "messages.bin")).data.toList
  let (results, tail) ← ((List.finRange 3).mapM fun i =>
    replayLane i (pp i) (histories i)).run messages
  let parts ← three (results.map FoldTrace.part).toArray
  let steps := fun _ : Fin 3 => 3
  let codec := CompressedArgument.argumentCodec steps (fun _ => true)
  let some arg := codec.exact tail | throw (IO.userError "invalid compression messages")
  let some row := CompressedSchedule.pick (List.ofFn steps) | throw (IO.userError "no joint schedule")
  let registered := fun i => CompressedTranscriptStatement.registeredParts (pp i) (statements i) (parts i)
  let some draws := CompressedTranscript.replay key registered row arg
    | throw (IO.userError "invalid compression transcript")
  let json := Json.mkObj [
    ("lanes", toJson (results.map FoldTrace.folds)),
    ("fresh", toJson (results.map FoldTrace.output)),
    ("session", toJson ((List.ofFn draws.session).map Fin.val))]
  let wire := CompressedPrefix.header ++ CompressedPrefix.bytes 3 steps parts ++ codec.encode arg
  IO.FS.writeBinFile (dir / "joint.bin") ⟨wire.toArray⟩
  IO.FS.writeFile (dir / "history.json") ((Json.mkObj [("lanes", toJson (traces.map Prod.fst))]).compress ++ "\n")
  IO.FS.writeFile (dir / "folds.json") (json.compress ++ "\n")
