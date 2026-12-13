import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes
import ProtogaLattice.Implementation.Compression.Transcript.Replay
import tests.Exec.ExecChange
import Lean.Data.Json

/-! # Recompute the DR-039 public lane histories from Starstream transaction digests and roots. -/

open ProtogaLattice ProtogaLattice.Tests.ExecChange ProtogaLattice.Exec.IVC.Lane

def words (n : ℕ) (xs : Array ℕ) : IO (Fin n → Exec.Memory.F) := do
  unless xs.size == n && xs.all (· < Params.v1Modulus) do
    throw (IO.userError "wrong field width or noncanonical word")
  return fun i => Fin.ofNat Params.v1Modulus xs[i.val]!

def coin (j : Lean.Json) : IO Coin := do
  let digest ← IO.ofExcept (j.getObjValAs? (Array ℕ) "tx")
  let index ← IO.ofExcept (j.getObjValAs? ℕ "index")
  let amount ← IO.ofExcept (j.getObjValAs? ℕ "amount")
  let output ← IO.ofExcept (j.getObjValAs? (List ℕ) "output")
  unless output.all (· < 256) && digest.all (· < 2^32) do throw (IO.userError "invalid transaction digest")
  return ⟨← words 8 digest, index, output.map UInt8.ofNat, amount⟩

def spend (j : Lean.Json) : IO Spend := do
  let input ← coin (← IO.ofExcept (j.getObjVal? "input"))
  let change ← coin (← IO.ofExcept (j.getObjVal? "change"))
  let paid ← IO.ofExcept (j.getObjValAs? ℕ "paid")
  return ⟨input, change, paid⟩

def terminalRoots (source : Lean.Json) : IO (Array Root) := do
  let slots ← IO.ofExcept (source.getObjValAs? ℕ "slots")
  let aux ← IO.ofExcept (source.getObjValAs? ℕ "aux")
  let rom ← IO.ofExcept (source.getObjValAs? (List ℕ) "rom")
  let ends ← IO.ofExcept (source.getObjValAs? (Array Lean.Json) "ends")
  unless ends.size == 3 && rom.all (· < 2^32) do throw (IO.userError "invalid registered layout")
  let layout : Layout := ⟨slots, aux, rom⟩
  ends.mapM fun opening => do
    let ram ← IO.ofExcept (opening.getObjValAs? (List ℕ) "ram")
    let app ← IO.ofExcept (opening.getObjValAs? (Array ℕ) "app")
    unless ram.all (· < 2^32) do throw (IO.userError "invalid RAM word")
    let cells := ram.map UInt32.ofNat
    let state := List.ofFn (← words app.size app)
    if h : cells.length < Params.v1Modulus ∧ state.length < Params.v1Modulus then
      return endpointRoot layout ⟨cells, state, h.1, h.2⟩
    else throw (IO.userError "noncanonical boundary length")

def checkFile (path : String) (params ends : Array Root) : IO (List ℕ) := do
  let wire := (← IO.FS.readBinFile path).data.toList
  let steps := fun _ : Fin 4 => 3
  let some (parts, tail) := CompressedPrefix.read steps wire
    | throw (IO.userError "rejected four-lane prefix")
  let codec := CompressedArgument.argumentCodec steps (fun _ => true)
  let some arg := codec.exact tail | throw (IO.userError "rejected joint argument")
  unless CompressedPrefix.header ++ CompressedPrefix.bytes 4 steps parts ++ codec.encode arg == wire do
    throw (IO.userError "noncanonical proof")
  let some row := CompressedSchedule.pick (List.ofFn steps)
    | throw (IO.userError "no schedule fits the three spends")
  let keyBytes := (← IO.FS.readBinFile "../crates/protogalattice/artifacts/key30.vk").data.toList
  let some key := CompressedTranscript.Key.read keyBytes | throw (IO.userError "invalid key")
  unless key.bytes == CompressedTranscript.key30Bytes do throw (IO.userError "wrong key")
  let registered := fun i : Fin 4 => CompressedTranscriptStatement.registeredParts
    params[i.val]! ⟨3, 0, ends[i.val]!⟩ (parts i)
  let some draws := CompressedTranscript.replay key registered row arg
    | throw (IO.userError "rejected schedule or commitment profiles")
  return (List.ofFn draws.session).map Fin.val

def main (args : List String) : IO Unit := do
  let [input, proof, output] := args | throw (IO.userError "expected captures.json joint.bin histories.json")
  let data ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile input))
  let start ← coin (← IO.ofExcept (data.getObjVal? "start"))
  let txs ← IO.ofExcept (data.getObjValAs? (Array Lean.Json) "spends")
  let [a,b,c] := (← txs.mapM spend).toList | throw (IO.userError "wrong spend count")
  unless replay start a b c == some c.change do throw (IO.userError "change handoff failed")
  let ids := [a.change.tx, b.change.tx, c.change.tx]
  let lanes ← IO.ofExcept (data.getObjValAs? (Array (Array (Array (Array ℕ)))) "lanes")
  unless lanes.size == 4 do throw (IO.userError "expected three spends in four lanes")
  let pp ← IO.ofExcept (data.getObjValAs? (Array (Array ℕ)) "pp")
  unless pp.size == lanes.size do throw (IO.userError "missing lane parameters")
  let params ← pp.mapM (words 4)
  let sources ← IO.ofExcept (data.getObjValAs? (Array Lean.Json) "public")
  unless sources.size == lanes.size do throw (IO.userError "missing public openings")
  let mut ends := #[]
  let mut result := #[]
  for entries in lanes, source in sources do
    let terminals ← terminalRoots source
    unless entries.size == 3 do throw (IO.userError "wrong lane length")
    let mut history : Root := 0
    let mut states := #[]
    for id in ids, entry in entries, computed in terminals do
      unless entry.size == 3 do throw (IO.userError "wrong frame")
      let terminal ← words 4 entry[1]!
      unless computed == terminal do throw (IO.userError "wrong terminal opening")
      let updated := List.ofFn (advance history ⟨id, ← words 4 entry[0]!, terminal⟩)
      let recorded ← words 4 entry[2]!
      unless updated == List.ofFn recorded do
        throw (IO.userError "Rust history mismatch")
      history := recorded
      states := states.push (updated.map Fin.val)
    result := result.push states
    ends := ends.push history
  let session ← checkFile proof params ends
  let json := Lean.Json.mkObj [("histories", Lean.toJson result), ("session", Lean.toJson session)]
  IO.FS.writeFile output (json.compress ++ "\n")
