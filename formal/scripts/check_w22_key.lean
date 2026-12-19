import W22ReplayKey
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes

open ProtogaLattice.Akita.W22
open ProtogaLattice.Akita.W22.Registered
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

private def checkArtifacts : IO Unit := do
  let dir : System.FilePath := "../crates/protogalattice/artifacts"
  let key ← IO.FS.readBinFile (dir / "key30.vk")
  unless key.data.toList == ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.key30Bytes do
    throw (IO.userError "key30.vk differs from the registered key")
  let prefixes ← IO.FS.readBinFile (dir / "key30_fresh.prefixes")
  unless prefixes == ProtogaLattice.Akita.Fresh24.verifierRegistry &&
      prefixes.extract 1 33 == Replay.Setup.sampleSeed do
    throw (IO.userError "wrong fresh setup registry or seed")
  let file ← IO.FS.readFile (dir / "key30_fresh.aks")
  K30Schedule.check file 3 15 24 schedule expectedTower
    (AkitaSchedules.terminalNumbers (31, 11) terminal normTerminal)
  let rows ← IO.ofExcept (Lean.Json.parse file >>= (·.getObjVal? "rows") >>= Lean.Json.getArr?)
  let groups ← IO.ofExcept (AkitaSchedules.field rows[3]!
    ["schedule", "terminal", "response_shape", "layout", "groups"] >>= Lean.Json.getArr?)
  let [g] := groups.toList | throw (IO.userError "expected one terminal group")
  unless (← IO.ofExcept (AkitaSchedules.nat g ["z_payload_bytes"])) == layout.terminal.zMax &&
      (← IO.ofExcept (AkitaSchedules.nat g ["z_rice_low_bits"])) == layout.terminal.rice do
    throw (IO.userError "terminal encoding differs")

private def checkRust (dir : System.FilePath) : IO Unit := do
  let lines := plan.toList.map fun r =>
    s!"{r.site}\t{r.loss}\t{r.bits}\t{r.nonceBits}\t{r.count}\t{r.setBits}\n"
  unless String.join lines == (← IO.FS.readFile (dir / "plan.tsv")) do
    throw (IO.userError "W22 grinding runs differ")
  unless descriptor == (← IO.FS.readBinFile (dir / "descriptor.bin")) do
    throw (IO.userError "W22 descriptor differs")
  let bytes ← IO.FS.readBinFile (dir / "commitment.bin")
  unless bytes.size == group.header.size + 8 * group.rows &&
      bytes.extract 0 group.header.size == group.header do
    throw (IO.userError "W22 commitment profile differs")

private def replayOpening (dir : System.FilePath) : IO Unit := do
  let raw ← IO.FS.readBinFile (dir / "point-value.bin")
  unless raw.size == (group.vars + 1) * 16 do throw (IO.userError "bad point and value length")
  let words ← (Array.range (raw.size / 8)).mapM fun i => do
    let some word := Fq.ofWord? (Wire.word raw (8 * i)) | throw (IO.userError "bad word")
    pure word
  let values := (Array.range (group.vars + 1)).map fun i => Ext.mk words[2*i]! words[2*i+1]!
  let claim : Statement := ⟨← IO.FS.readBinFile (dir / "commitment.bin"),
    values.extract 0 group.vars, values.extract group.vars values.size⟩
  let pub := publicInput (← IO.FS.readBinFile (dir / "session.bin")) claim
  let proof ← IO.FS.readBinFile (dir / "proof.bin")
  let .verdict .accept := verifyProof pub proof | throw (IO.userError "W22 replay rejected")
  IO.println s!"Accepted {proof.size} W22 opening bytes"

def main (args : List String) : IO Unit := do
  checkArtifacts
  match args with
  | [] => pure ()
  | [rust] => checkRust rust
  | [rust, opening] => checkRust rust; replayOpening opening
  | _ => throw (IO.userError "usage: check_w22_key.lean [rust-directory [opening-directory]]")
