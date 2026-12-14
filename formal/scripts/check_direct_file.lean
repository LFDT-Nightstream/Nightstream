import ProtogaLattice.Implementation.Compression.Files.LiveSchedule
import VCVio.Algorithms.Sha2
import ProtogaLattice.Implementation.Compression.Files.DirectReplay
import Lean.Data.Json

/-!
# Compare an automatic Starstream create's kind-17 file and replay with Rust

Given the extracted joint proof, reconstruct the public transcript from three
registered parameter and endpoint sets. Compare with a Rust capture or emit the
golden transcript using `--emit`.
This checks parsing, reconstruction of public inputs and the squeeze sequence.
It does not check the terminal matrix equations or the Akita opening.
-/

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
  CompressedArgument CompressedTranscript DirectFile

def asState (xs : Array ℕ) : CompressedPrefix.State :=
  fun i => Fin.ofNat Params.v1Modulus xs[i.val]!

def transcript (path : String) (parameters : Array (Array ℕ))
    (inputs : Array (Array (Array ℕ))) : IO Lean.Json := do
  let bs := (← IO.FS.readBinFile path).data.toList
  let keyBytes := (← IO.FS.readBinFile "../crates/protogalattice/artifacts/key30.vk").data.toList
  let some key := Key.read keyBytes | throw (IO.userError "malformed key")
  let state := fun words : Array ℕ => words.size == 4 && words.all (· < Params.v1Modulus)
  unless parameters.size == 3 && parameters.all state &&
      inputs.size == 3 && inputs.all (fun pair => pair.size == 2 && pair.all state) do
    throw (IO.userError "wrong parameter or endpoint dimensions")
  let pp := fun i : Fin 3 => asState parameters[i.val]!
  let st := fun i : Fin 3 => (⟨1,asState (inputs[i.val]!)[0]!,asState (inputs[i.val]!)[1]!⟩ :
    CompressedPrefix.Statement)
  let parse := read live valid22 st
  let some f := parse bs | throw (IO.userError "rejected direct file")
  let encoded := header ++ (codec 3 live valid22).encode f
  unless encoded == bs do throw (IO.userError "canonical proof differs from the joint proof")
  let runs := (List.finRange 3).map fun i => (runWords (pp i) (st i) (f.input i)).map Fin.val
  let some draws := replay key pp st f | throw (IO.userError "replay failed")
  let prefixBytes := header.length + 3*4*8
  let cmOffset := prefixBytes + (live.rounds.sum*7 + 3*5)*16
  let countOffset := cmOffset + 8 + live.commitmentBytes
  for altered in [bs.set 3 15, bs.set 4 2, bs.take header.length ++
      List.replicate 8 255 ++ bs.drop (header.length+8), bs.set cmOffset 0, bs.set (cmOffset+8) 0, bs.set countOffset 0,
      bs.dropLast, bs ++ [0]] do
    if (parse altered).isSome then throw (IO.userError "accepted malformed direct proof")
  let long := fun i => { st i with steps := if i == 2 then 2 else 1 }
  if (read live valid22 long bs).isSome then throw (IO.userError "accepted a second fold")
  for index in [header.length,prefixBytes,countOffset+8] do
    let some changed := parse (bs.modify index (· ^^^ 1)) |
      throw (IO.userError "mutation unexpectedly failed parsing")
    if (replay key pp st changed).any (fun d => d.session == draws.session) then
      throw (IO.userError "mutation preserved the opening session")
  let different := fun i => { st i with zn := fun j => (st i).zn j + 1 }
  if (replay key pp different f).any (fun d => d.session == draws.session) then
    throw (IO.userError "changed endpoints preserved the session")
  IO.println s!"Checked {bs.length} bytes, three statements, {live.rounds.sum} fresh and {draws.rho.length} main rounds and thirteen mutations."
  return Lean.Json.mkObj [("counts", Lean.toJson (live.counts 3)), ("runs", Lean.toJson runs),
    ("key", Lean.toJson (keyBytes.map UInt8.toNat)), ("witness_vars", Lean.toJson live.witnessVars),
    ("session", Lean.toJson (draws.session.map UInt8.toNat))]

def readJson (path : String) : IO Lean.Json := do
  IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))

private abbrev unsigned {α : Type} (bits : ℕ) (convert : ℕ → α) : Lean.FromJson α where
  fromJson? json := do
    let n ← json.getNat?
    unless n < 2 ^ bits do throw s!"value outside {bits}-bit range"
    return convert n

open ProtogaLattice.Exec.IVC.Lane.Live in
private def methodHash (input : ByteArray) : Method :=
  let digest := VCVio.Algorithms.Sha2.sha256 input
  fun i =>
    let start := 4 * i.val
    let bytes := (digest.extract start (start + 4)).data
    bytes.foldr (fun b n => b.toUInt32 + 256 * n) 0

open ProtogaLattice.Exec.IVC.Lane.Live in
private def checkCreate (path joint : String) : IO Unit := do
  let _ : Lean.FromJson UInt8 := unsigned 8 UInt8.ofNat
  let _ : Lean.FromJson UInt16 := unsigned 16 UInt16.ofNat
  let _ : Lean.FromJson UInt32 := unsigned 32 UInt32.ofNat
  let fields ← readJson path
  let contract ← IO.ofExcept (fields.getObjValAs? (Array UInt8) "contract")
  let profiles ← IO.ofExcept (fields.getObjValAs? (List (UInt32 × UInt8)) "profiles")
  let counts ← IO.ofExcept (fields.getObjValAs? (List ℕ) "counts")
  let methods ← IO.ofExcept (fields.getObjValAs? (List (Array UInt32)) "methods")
  let widths ← IO.ofExcept (fields.getObjValAs? (Array UInt8) "widths")
  let rows ← IO.ofExcept (fields.getObjValAs? UInt16 "rows")
  let steps ← IO.ofExcept (fields.getObjValAs? UInt8 "steps")
  unless contract.size == 32 && widths.size == 11 && methods.all (·.size == 8) do
    throw (IO.userError "malformed create metadata")
  -- Starstream coordinator_abi.rs, identity for create() with no arguments or result.
  let script := methodHash ("starstream:coordinator:v1".toUTF8 ++ ⟨#[0] ++ contract ++
    #[6,0,0,0,0,0,0,0]⟩ ++ "create".toUTF8 ++ ⟨Array.replicate 9 0⟩)
  let registered : LiveSchedule := {
    profiles := [(2,1), (1,1)]
    automatic := some (![8,6,7,3,6,4,3,0,0,0,0], 204, 1)
    counts := [1,1,1]
    methods := createDictionary script [methodHash "amount".toUTF8, methodHash "spend".toUTF8]
  }
  let supplied : LiveSchedule := {
    profiles, counts
    automatic := some ((fun i => widths[i.val]!), rows, steps)
    methods := methods.map fun words i => words[i.val]!
  }
  let file := (← IO.FS.readBinFile joint).data.toList
  unless admits registered supplied file do throw (IO.userError "unregistered create schedule")

def main (args : List String) : IO Unit := do
  match args with
  | ["--emit", path, registration, schedule, output] =>
    checkCreate schedule path
    let json ← readJson registration
    let pp ← IO.ofExcept (json.getObjValAs? (Array (Array ℕ)) "pp")
    let inputs ← IO.ofExcept (json.getObjValAs? (Array (Array (Array ℕ))) "endpoints")
    let result ← transcript path pp inputs
    IO.FS.writeFile output (result.compress ++ "\n")
  | [path, capture, endpoints] =>
    let rust ← readJson capture
    let runs ← IO.ofExcept (rust.getObjValAs? (Array (Array ℕ)) "runs")
    let inputs ← IO.ofExcept (Lean.fromJson? (← readJson endpoints))
    let result ← transcript path (runs.map (·.extract 0 4)) inputs
    unless result == rust do throw (IO.userError "Rust transcript mismatch")
  | _ => throw (IO.userError "expected joint.bin statement.json endpoints.json or --emit joint.bin registration.json schedule.json output.json")
