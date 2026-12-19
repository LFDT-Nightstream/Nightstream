import K30ChangeSerializedInput
import ProtogaLattice.Implementation.Compression.Akita.Recursive.Switch
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Openings.Check

open ProtogaLattice ProtogaLattice.Exec.IVC.Lane
open ProtogaLattice.Akita.K30.Change
open NightstreamFPrime.Spec.Compression.Akita
open Live.Serialized Wire.Opening

private def require (ok : Bool) (error : String) : IO Unit :=
  unless ok do throw (IO.userError error)

private def terminal (raw : ByteArray) (x : Written) (tStart eStart : ℕ) : IO Unit := do
  let t := x.atStage 641
  let e := x.atStage 734
  let z := (x.atStage 735).payload
  let some (fields, _) := (AkitaRecursiveSwitch.payloadCodec .terminalT).read
      (raw.extract tStart raw.size).data.toList | throw (IO.userError "invalid terminal T")
  require (AkitaRecursiveSwitch.fieldWords .terminalT fields == t.fields.toList.map (·.word) &&
    fields.2.val == t.digest.data.toList && t.digest.size == 32) "terminal T mismatch"
  let codec := (Exec.IVC.ClearProofCodec.coefficient (q := Params.v1Modulus) (by decide)).vector
    AkitaTerminalCheck.eFieldElems
  let some (words, rest) := CompressedPrefix.readFixed codec (raw.extract eStart raw.size).data.toList
    | throw (IO.userError "invalid terminal E")
  require ((List.ofFn words).map (·.val.toUInt64) == e.fields.toList.map (·.word) &&
    rest.take 32 == e.digest.data.toList && e.digest.size == 32) "terminal E mismatch"
  let some (response, tail) := AkitaFoldResponseNonce.read 4096 (rest.drop 32)
    | throw (IO.userError "invalid terminal response")
  let some (work, body) := AkitaFoldResponseNonce.read 1024 tail
    | throw (IO.userError "invalid terminal counter")
  let some (payload, []) := AkitaTerminalCheck.readBounded body
    | throw (IO.userError "invalid terminal length or EOF")
  require (response == e.response && work.val == e.work.toNat && payload == z.data.toList)
    "terminal nonce or payload mismatch"
  let some coords := AkitaTerminalCheck.payload payload | throw (IO.userError "invalid Rice payload")
  require (coords.length == 16384) "wrong terminal coordinate count"
  IO.println s!"T and E digests at {tStart+16384}, {eStart+2048}, {z.size} terminal bytes"

private def rejectCounter (raw : ByteArray) (msg : Replay.Message) (limit : ℕ) : IO Unit := do
  let replaced := raw.extract 0 msg.offset ++ ByteArray.mk (AkitaFoldResponseNonce.leb 3 limit).toArray
  let mutated := replaced ++ raw.extract (msg.offset + msg.size) raw.size
  let .ok (_, 0) := Replay.decode (← IO.ofExcept program) mutated
    | throw (IO.userError "counter mutation broke wire framing")
  require ((readOpening mutated).isNone) s!"accepted out-of-range counter at byte {msg.offset}"

private def frames (p : Parsed) : IO Unit := do
  let raw := ByteArray.mk p.x.arg.opening.2.val.toArray
  let x := p.opening
  let ops ← IO.ofExcept program
  let .ok (msgs, 0) := Replay.decode ops raw | throw (IO.userError "opening EOF mismatch")
  require (x.frames.size == 571 && msgs.size == 1144) "unexpected frame or message count"
  let mut stage := 165
  let mut cuts := #[]
  let mut tStart := 0
  let mut eStart := 0
  for (op, msg) in (ops.filter Replay.Op.reads).zip msgs do
    let frame := x.atStage stage
    match op, msg.data with
    | .fields _ _, .fields _ =>
      if stage == 641 then tStart := msg.offset
      if stage == 734 then eStart := msg.offset
    | .work _ _ bits, .nonce n valid =>
      require (valid && bits > 0 && bits ≤ 57 && n < 2^(bits+7) && n == frame.work.toNat)
        s!"bad work counter at {stage}"
      if stage == 734 then
        require (bits == 3) "unexpected terminal work limit"
        rejectCounter raw msg 1024
      stage := stage + 1
    | .foldNonce level _, .nonce n valid =>
      require (valid && level == cuts.size && n < 4096 && n == frame.response.val)
        s!"bad sparse response at {stage}"
      rejectCounter raw msg 4096
      cuts := cuts.push stage
    | _, _ => pure ()
  require (stage == 735 && cuts == #[166,252,308,380,465,546,640,734]) "wrong sparse schedule"
  require (tStart + 16384 == 47448 && eStart + 2048 == 54213 &&
    (x.atStage 735).payload.size == 22170) "unexpected terminal offsets or payload size"
  terminal raw x tStart eStart
  require ((readOpening (raw.push 0)).isNone &&
    (readOpening (raw.extract 0 (raw.size-1))).isNone) "opening EOF not enforced"
  IO.println s!"{x.frames.size} frames, {stage-165} work counters, sparse cuts {cuts}"

def main : IO Unit := do
  let dir : System.FilePath := "../vectors/starstream/change"
  let wasm ← IO.FS.readBinFile (dir / "coin.wasm")
  let txs ← (List.range 4).mapM fun i => do
    return (← IO.FS.readBinFile (dir / s!"tx{i}.bin")).data.toList
  let layouts ← IO.FS.readBinFile (dir / "layouts.cbor")
  let claims ← IO.FS.readBinFile (dir / "openings.cbor")
  let proof ← IO.FS.readBinFile (dir / "joint.bin")
  let some (g, _) := Register.read wasm txs layouts claims | throw (IO.userError "registration failed")
  let raw : Live.Serialized.Submission := ⟨⟨wasm,txs,layouts,claims⟩,proof⟩
  let some p := parseAgainst g raw | throw (IO.userError "rejected change submission")
  let e := p.original.evidence
  require (e.moduleBytes == wasm && e.transactions == txs && e.layouts == layouts &&
    e.openings == claims && p.original.proof == proof) "submission bytes changed"
  require (p.x.bytes == proof.data.toList) "joint bytes changed on round trip"
  frames p
  require ((parseAgainst (Function.update g 0 (g 3)) raw).isNone) "accepted changed setup layout"
  for evidence in [{raw.evidence with moduleBytes := wasm.push 0},
      {raw.evidence with transactions := txs.reverse}, {raw.evidence with layouts := layouts.push 0},
      {raw.evidence with openings := claims.set! 1 131}, {raw.evidence with openings := claims.set! 3 2},
      {raw.evidence with openings := claims.push 0}] do
    require ((parseAgainst g {raw with evidence}).isNone) "accepted altered registration"
  for wrong in [proof.set! 3 17, proof.set! 4 2, proof.extract 0 (proof.size-1), proof.push 0] do
    require ((parseAgainst g {raw with proof := wrong}).isNone) "accepted malformed joint bytes"
  IO.println s!"Parsed {proof.size} joint bytes and rejected changed layouts, evidence and proof framing"
