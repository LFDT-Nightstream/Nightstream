import K30ChangeReadLayout
import K30ChangePrefixRaw
import Lean.Data.Json

open ProtogaLattice ProtogaLattice.Exec.IVC.Lane
open ProtogaLattice.Akita.K30.Change.Wire

private def root (words : Array ℕ) : IO CompressedPrefix.State := do
  unless words.size == 4 && words.all (· < Params.v1Modulus) do
    throw (IO.userError "invalid change root")
  return fun i => Fin.ofNat Params.v1Modulus words[i.val]!

def main : IO Unit := do
  let dir : System.FilePath := "../vectors/starstream/change"
  let digests ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (dir / "pp.json")))
  let expected ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (dir / "histories.json")))
  let pp ← (← IO.ofExcept (Lean.fromJson? (α := Array (Array ℕ)) digests)).mapM root
  let histories ← IO.ofExcept (expected.getObjValAs? (Array (Array (Array ℕ))) "histories")
  let session ← IO.ofExcept (expected.getObjValAs? (List ℕ) "session")
  unless pp.size == 4 && histories.size == 4 && histories.all (·.size == 3) do
    throw (IO.userError "expected four lanes of three steps")
  let ends ← histories.mapM fun h => root h[2]!
  let keyBytes := (← IO.FS.readBinFile "../crates/protogalattice/artifacts/key30.vk").data.toList
  let some key := CompressedTranscript.Key.read keyBytes | throw (IO.userError "invalid verification key")
  let bs := (← IO.FS.readBinFile (dir / "joint.bin")).data.toList
  let parse := read key (fun c => pp[c.val]!) (fun c => ends[c.val]!)
  let some file := parse bs | throw (IO.userError "rejected change proof")
  let some raw := parseRaw key bs | throw (IO.userError "raw decoder rejected change proof")
  unless raw.bytes == bs && encode file == bs && file.row == (29, 29) && file.arg.rounds.1.val == 29 &&
      file.arg.keyRounds.1.val == 25 && (List.ofFn file.draws.session).map Fin.val == session do
    throw (IO.userError "change file or transcript mismatch")
  for wrong in [bs.set 3 17, bs ++ [0], bs.dropLast] do
    unless (parse wrong).isNone && (parseRaw key wrong).isNone do
      throw (IO.userError "accepted wrong kind, trailing byte or truncated change proof")
  let opening := ByteArray.mk file.arg.opening.2.val.toArray
  let some written := Opening.readOpening opening | throw (IO.userError "invalid W29 opening frames")
  unless written.frames.size == 571 && (written.atStage 641).fields.size == 2048 &&
      (written.atStage 734).fields.size == 256 && (written.atStage 735).payload.size > 0 do
    throw (IO.userError "inconsistent opening or terminal dimensions")
  unless (Opening.readOpening (opening.push 0)).isNone &&
      (Opening.readOpening (opening.extract 0 (opening.size - 1))).isNone do
    throw (IO.userError "accepted trailing byte or truncated opening")
  IO.println s!"Kind 15, four lanes, row {file.row}, {bs.length} bytes, {file.arg.opening.2.val.length} opening bytes"
