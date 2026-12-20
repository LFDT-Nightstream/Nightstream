import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes
import ProtogaLattice.Implementation.Compression.Transcript.Replay
import ProtogaLattice.Proofs.Compression.History.Change
import Lean.Data.Json
import VCVio.Algorithms.Sha2

/-! # Recompute the DR-039 public lane histories from Starstream transactions and roots. -/

open ProtogaLattice ProtogaLattice.Exec.IVC.Lane.Change ProtogaLattice.Exec.IVC.Lane

def words (n : ℕ) (xs : Array ℕ) : IO (Fin n → Exec.Memory.F) := do
  unless xs.size == n && xs.all (· < Params.v1Modulus) do
    throw (IO.userError "wrong field width or noncanonical word")
  return fun i => Fin.ofNat Params.v1Modulus xs[i.val]!

namespace ChangeFixture

open VCVio.Algorithms.Sha2 (sha256)
open VCVio.Algorithms.Encoding (natToBytesBE)

abbrev Bytes := List UInt8
abbrev Decoder := StateT Bytes Option

def expect (bytes : Bytes) : Decoder Unit := do
  let (actual, rest) := (← get).splitAt bytes.length
  guard (actual == bytes)
  set rest

def multihash (digest : ByteArray) : Bytes :=
  let alphabet := "abcdefghijklmnopqrstuvwxyz234567".toUTF8
  let n := digest.data.foldl (fun n b => 256 * n + b.toNat) 0x1220
  let digits := (List.range 55).map fun i => alphabet[((n <<< 3) >>> (5 * (54 - i))) % 32]!
  [0x78, 56, 'b'.toUInt8] ++ digits

def transactionId (digest : ByteArray) : Id := fun i =>
  let start := 4 * i.val
  let bytes := (digest.extract start (start + 4)).data
  Fin.ofNat Params.v1Modulus (bytes.foldr (fun b n => b.toNat + 256 * n) 0)

def coinHeader (program : ByteArray) : Bytes :=
  let methods := [0xcab58094dd6be150, 0x90f7871df2c74718, 0xd5fb455d457f4b6d, 0x6e1fd8cccf8b5cd7]
  [0x85] ++ multihash program ++ [0x64] ++ "coin".toUTF8.data.toList ++
    [0x81, 0x84] ++ methods.flatMap fun x => 0x1b :: natToBytesBE x 8

def smallUint (x : UInt8) : Bytes :=
  if x < 24 then [x] else [0x18, x]

def signedLEB (x : UInt8) : Bytes :=
  if x < 64 then [x] else [x + 128, 0]

def coinState (amount initial : UInt8) : Bytes :=
  let fields := [1, amount, 1, initial, 2]
  let storage := fields.flatMap signedLEB
  let globals := ([1] ++ fields).zipIdx.flatMap fun (x, i) =>
    [0x82, if i == 2 || i == 4 then 1 else 0, 0x81] ++ smallUint x
  let memory := fields.zipIdx.flatMap fun (x, i) =>
    [0x83, 0] ++ smallUint (8 * (i + 1)).toUInt8 ++ [0x41, x]
  [0x40 + storage.length.toUInt8] ++ storage ++
    [0x81, 0x83, 0x81, 1, 0x86] ++ globals ++ [0x85] ++ memory

def readCoin (header : Bytes) (id : Id) (index : ℕ) (initial : UInt8) : Decoder Coin := do
  expect header
  let _length :: 1 :: low :: _ ← get | failure
  let amount := low &&& 127
  let state := coinState amount initial
  expect state
  return ⟨id, index, header ++ state, amount.toNat⟩

def issuance (header : Bytes) (id : Id) : Decoder Coin := do
  expect [0x84, 0x80, 0x81]
  let start ← readCoin header id 0 100
  guard (start.amount == 100)
  return start

def spend (header : Bytes) (parent : ByteArray) (outputs : List Coin) (id : Id) :
    Decoder (Spend × List Coin) := do
  expect ([0x84, 0x81, 0x82] ++ multihash parent)
  let index :: 0x82 :: rest ← get | failure
  set rest
  let some input := outputs[index.toNat]? | failure
  let change ← readCoin header id 0 100
  let payment ← readCoin header id 1 10
  guard (payment.amount == 10)
  return (⟨input, change, payment.amount⟩, [change, payment])

def transaction {α : Type} (path : System.FilePath) (read : Id → Decoder α) : IO (ByteArray × α) := do
  let wire ← IO.FS.readBinFile path
  let digest := sha256 wire
  let some (result, [0x80, 0x40]) := (read (transactionId digest)).run wire.data.toList
    | throw (IO.userError s!"invalid Coin transaction {path}")
  return (digest, result)

def transactions (dir : System.FilePath) : IO (List Id) := do
  let header := coinHeader (sha256 (← IO.FS.readBinFile (dir / "coin.wasm")))
  let (tx0, start) ← transaction (dir / "tx0.bin") (issuance header)
  let (tx1, a, first) ← transaction (dir / "tx1.bin") (spend header tx0 [start])
  let (tx2, b, second) ← transaction (dir / "tx2.bin") (spend header tx1 first)
  let (_, c, _) ← transaction (dir / "tx3.bin") (spend header tx2 second)
  let ids := [a.change.tx, b.change.tx, c.change.tx]
  unless (start.tx :: ids).Nodup ∧ replay start a b c = some c.change do
    throw (IO.userError "change handoff failed")
  return ids

end ChangeFixture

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

def checkFile (path : System.FilePath) (params ends : Array Root) : IO (List ℕ) := do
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
  let [input, fixture, output] := args | throw (IO.userError "expected captures.json fixture histories.json")
  let dir : System.FilePath := fixture
  let ids ← ChangeFixture.transactions dir
  let data ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile input))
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
  let session ← checkFile (dir / "joint.bin") params ends
  let json := Lean.Json.mkObj [("histories", Lean.toJson result), ("session", Lean.toJson session)]
  IO.FS.writeFile output (json.compress ++ "\n")
