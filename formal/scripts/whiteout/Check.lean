import tests.Whiteout.Packet

open Whiteout ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument

private def replaceBytes (source : Bytes) (atByte : Nat) (bs : Bytes) : Bytes :=
  source.take atByte ++ bs ++ source.drop (atByte + bs.length)

private def reject (label : String) (wire : Bytes) : IO Unit := do
  unless (Whiteout.Opening.decode wire).isNone do
    throw <| IO.userError s!"Accepted malformed {label}"

private def controls (wire : Bytes) (p : Whiteout.Opening.Payload) : IO Unit := do
  let tail := 520 + p.maskedPrefix.1.val
  let projection := tail + 1359
  let q := wordBytes 8 ProtogaLattice.Params.v1Modulus
  for i in [0, 232, 496, tail+8, tail+73, tail+2076, tail+2100,
            tail+2313, tail+2389, tail+3594] do
    reject s!"field at {i}" (replaceBytes wire i q)
  for i in [224, 488, 512, tail, tail+65, tail+393, tail+872, tail+1351,
            tail+2092, tail+2260, tail+2381, tail+3397, tail+3626] do
    reject s!"length at {i}" (replaceBytes wire i (List.replicate 8 255))
  for i in [tail+56, tail+2066, tail+2075, tail+2268, tail+2345, tail+3405] do
    reject s!"missing option at {i}" (replaceBytes wire i [0])
    reject s!"invalid option at {i}" (replaceBytes wire i [2])
  reject "trailing byte" (wire ++ [0])
  reject "truncated last byte" (wire.take (wire.length-1))
  reject "oversize" (List.replicate (256*1024+1) 0)
  reject "coordinate" (replaceBytes wire projection (List.replicate 5 255))
  reject "group norm" (replaceBytes wire projection (List.replicate 175 0))
  reject "response bound" (replaceBytes wire (projection+700) (List.replicate 6 255 ++ [3]))
  reject "padding bit" (replaceBytes wire (projection+706) [4])

private def audit (data frame key : ByteArray) : IO Unit := do
  let some (r, tail) := Adapter.readHeader frame.toList | throw <| IO.userError "header"
  unless r.key == key do throw <| IO.userError "unexpected key"
  let some (pub, []) := Adapter.readPublic (tail.drop 1824) | throw <| IO.userError "coefficients"
  let some c := Packet.prepare r (fun _ _ => pub) data.toList
    | throw <| IO.userError "registered replay"
  let digest := Adapter.transcript r c.trace
  unless digest == (tail.take 1824).toByteArray do throw <| IO.userError "transcript mismatch"
  let rows := Adapter.encode r c.trace c.rows
  unless rows.size = 12504 do throw <| IO.userError "row length"
  let header := (frame.extract 0 2972) ++ frame.extract 4796 5084
  let masked := (List.ofFn c.body.wire).flatMap element.encode
  let input := header ++ c.body.commitment ++ c.body.payload.padCommitment ++ masked.toByteArray
  unless Adapter.run input.toList == some rows do throw <| IO.userError "bridge mismatch"
  let bumped := Function.update (r.runs 0) 7 (r.runs 0 7 + 1)
  let wrong : Adapter.Registration := {r with runs := Function.update r.runs 0 bumped}
  unless (Packet.read wrong data.toList).isNone do throw <| IO.userError "changed run state"
  let corrupt := {pub with eq := ![pub.eq 0 + 1, pub.eq 1]}
  unless (c.body.instanceFor r corrupt).prepare.isNone do throw <| IO.userError "changed eq"
  unless (Adapter.read (input.toList ++ [0])).isNone do throw <| IO.userError "trailing frame"
  unless (Adapter.read (input.toList.drop 1)).isNone do throw <| IO.userError "short frame"

def main (args : List String) : IO Unit := do
  if args.isEmpty then throw <| IO.userError "missing samples"
  let key ← IO.FS.readBinFile "../crates/protogalattice/artifacts/key30.vk"
  for path in args do
    let raw ← IO.FS.readBinFile path
    let frame ← IO.FS.readBinFile ((System.FilePath.mk path).withExtension "trace")
    audit raw frame key
    let some f := Envelope.readOuter raw.toList | throw <| IO.userError "outer"
    let some (slots, p) := Whiteout.Opening.parse f | throw <| IO.userError "opening"
    let wire := f.opening.2.val
    unless wire == Whiteout.Opening.codec.encode p do throw <| IO.userError "opening round-trip"
    unless p.padCommitment == ((wire.drop 192).take 296).toByteArray do
      throw <| IO.userError "serialized pad commitment"
    unless (slots 358) = p.evaluation do throw <| IO.userError "evaluation"
    let edited := replaceBytes raw.toList 6124 [if raw[6124]? == some 0 then 1 else 0]
    let some bad := Envelope.readOuter edited | throw <| IO.userError "bad control frame"
    unless (Whiteout.Opening.parse bad).isNone do throw <| IO.userError "evaluation mismatch"
    controls wire p
    IO.println s!"{path} {wire.length} bytes, pad {p.padCommitment.size}, prefix {p.maskedPrefix.1.val}, opening {p.completion.opening.1.val}, 43 opening and 4 adapter controls rejected"
