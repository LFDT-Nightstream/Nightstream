import AcceptedReplay
import Fresh24NativeOracle
import Fresh24Replay
import NightstreamFPrime.Spec.Compression.Akita.Replay.RunProof
import NightstreamFPrime.Spec.Compression.Akita.Replay.Statement

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24

def readFixture (name : String) : IO ByteArray :=
  IO.FS.readBinFile ("fixture" ++ "/" ++ name)

def natural (s : String) : Except String Nat :=
  match s.toNat? with | some n => .ok n | none => .error ("invalid integer: " ++ s)

def readPlan : IO (Array Run) := do
  let text ← IO.FS.readFile "fixture/plan.tsv"
  IO.ofExcept do
    (text.splitOn "\n").filter (· != "") |>.toArray.mapM fun line => do
      match line.splitOn "\t" with
      | [site, loss, bits, nonceBits, count, setBits] =>
        return ⟨site, ← natural loss, ← natural bits, ← natural nonceBits, ← natural count, ← natural setBits⟩
      | _ => throw ("invalid plan line: " ++ line)

def readWords (name : String) : IO (Array Fq) := do
  let bytes ← readFixture name
  unless bytes.size % 8 = 0 do
    throw (IO.userError "invalid word stream size")
  (List.range (bytes.size / 8)).toArray.mapM fun i => do
    let n := (List.range 8).foldl (fun acc k => acc + (bytes.get! (i * 8 + k)).toNat * 256 ^ k) 0
    match Fq.ofWord? n.toUInt64 with
    | some w => pure w
    | none => throw (IO.userError s!"invalid word at {i}")


private abbrev AnswerCell := Option (List Duplex.Event × ByteArray)

private abbrev CapturedAnswers := Array AnswerCell
private abbrev Oracle := List Duplex.Event → Nat → ByteArray

private def readTable (raw : ByteArray) : IO CapturedAnswers := do
  let mut pos := 0
  let mut events := []
  let mut cells : Array AnswerCell := #[]
  for _ in [:raw.size] do
    if pos = raw.size then break
    if raw.size < pos+9 then throw (IO.userError "truncated event")
    let kind := raw.get! pos
    let count := (Wire.word raw (pos+1)).toNat
    if raw.size < pos+9+count then throw (IO.userError "truncated bytes")
    let piece := raw.extract (pos+9) (pos+9+count)
    if kind == 1 then
      cells := cells.push none
      events := .absorb piece :: events
    else if kind == 2 then
      cells := cells.push (some (events,piece))
      events := .squeeze count :: events
    else throw (IO.userError "invalid event")
    pos := pos+9+count
  return cells

private def answerAt (t : CapturedAnswers) (es : List Duplex.Event) (n : Nat) : Option ByteArray := do
  let (history, answer) ← (← t[es.length]?)
  guard (n == answer.size && sameEvents history es)
  return answer

private def sharedOracles (original changed : CapturedAnswers) (index : Nat)
    (expected : ByteArray → ByteArray → Bool) : IO (Oracle × Oracle) := do
  let some (some (history, left)) := original[index]? | throw (IO.userError "expected baseline squeeze")
  let some (some (history', right)) := changed[index]? | throw (IO.userError "expected fork squeeze")
  unless left.size == right.size && sameEvents history history' && expected left right do
    throw (IO.userError "unexpected replacement answer or query history")
  for cell in changed do
    if let some (es, answer) := cell then
      if let some other := answerAt original es answer.size then
        unless other == answer || atFork history left.size es answer.size do
          throw (IO.userError s!"conflicting answers at a second key after {es.length} events")
  let shared : Oracle := fun es n =>
    match answerAt original es n <|> answerAt changed es n with
    | some answer => answer
    | none => ByteArray.mk (Array.replicate n 0)
  let forked : Oracle := replaceAnswer shared history left.size right
  return (shared, forked)

private def readPublic : IO Public := do
  let txt ← IO.FS.readFile "fixture/terminal.txt"
  let [zMax, rice] := txt.trimAscii.toString.splitOn " " | throw (IO.userError "terminal")
  let layout := layout24 (← IO.ofExcept (natural zMax)) (← IO.ofExcept (natural rice))
  let commitment ← readFixture "commitment.bin"
  let words ← readWords "point-value.bin"
  unless words.size == 50 do throw (IO.userError "point and value must be 25 extension words")
  let values := (List.range 25).toArray.map fun i => Ext.mk words[2*i]! words[2*i+1]!
  let profile := Replay.Profile.ofShape (root.shape 0) (root.fold 0)
  let pub : Public := {
    layout
    plan := ← readPlan
    session := ← readFixture "session.bin"
    descriptor := ← readFixture "descriptor.bin"
    groups := #[⟨commitment, values.extract 0 24, values.extract 24 25⟩]
    slot := ← readFixture "setup-slot.bin"
    setupRows := ← readWords "setup-rows.bin"
    seed := ← readFixture "seed.bin"
    root := #[⟨profile.vars, profile.bytes, payloadCoefficients (root.shape 0)⟩]
  }
  unless pub.shaped do throw (IO.userError "bad statement")
  return pub

private def writeTrace (output : System.FilePath) (table : Oracle) (spongeEvents : List Duplex.Event) : IO Unit := do
  let handle ← IO.FS.Handle.mk output IO.FS.Mode.write
  let mut sponge : Duplex := { Duplex.empty with ideal := some table }
  for event in spongeEvents.reverse do
    let (kind, bytes, next) := match event with
      | .absorb b => ((1:UInt8),b,sponge.absorb b)
      | .squeeze n => let (out,s) := sponge.squeeze n; ((2:UInt8),out,s)
    sponge := next
    handle.write (ByteArray.mk #[kind] ++ le64 bytes.size ++ bytes)
  handle.flush

private def checkAccepted (pub : Public) (proof : ByteArray) (table : Oracle)
    (output nativeTrace : System.FilePath) : IO Unit := do
  let .ok ops := script pub.layout pub.plan | throw (IO.userError "schedule")
  let readers : Nat → W24.NativeWire.Pinned.GroupReader := fun _ =>
    ⟨true, true, fun _ => true, fun _ => false⟩
  let some (messages, 0) := W24.NativeWire.Pinned.readStream ops proof readers
    | throw (IO.userError "projected readers did not consume the opening")
  let sealedInput := pub.sealed.withSponge { Duplex.empty with ideal := some table }
  let .verdict .accept := verifyProof sealedInput proof | throw (IO.userError "full Lean verifier rejected")
  let (result, endState) := Replayer.runFrom sealedInput proof messages ops.zipIdx.toList (Replayer.channelStart sealedInput)
  unless result.isOk do throw (IO.userError s!"failed replay {repr result}")
  let (projected, state) := NativeDrawRun.nativeRun sealedInput proof messages ops.zipIdx.toList
    (Replayer.channelStart sealedInput)
  unless projected.isOk do throw (IO.userError s!"projected run failed {repr projected}")
  let projectedTrace := output.addExtension "projected"
  writeTrace projectedTrace table state.sponge.events
  unless (← IO.FS.readBinFile projectedTrace) == (← IO.FS.readBinFile nativeTrace) do
    throw (IO.userError s!"projected run differs from {nativeTrace}")
  writeTrace output table endState.sponge.events
  IO.println s!"{output}: full Lean verifier accepted {endState.sponge.events.length} absorbs and squeezes"

private def checkReads (run : String) (index level count : Nat) : IO Unit := do
  let pub ← readPublic
  let proof ← readFixture "proof.bin"
  let .ok ops := script pub.layout pub.plan | throw (IO.userError "schedule")
  let .ok (messages, 0) := decode ops proof | throw (IO.userError "incomplete decode")
  let some last := messages.back? | throw (IO.userError "empty proof")
  unless last.offset + last.size == proof.size do throw (IO.userError "decoder did not reach EOF")
  let some (.squeeze _ _ group) := ops.find? (fun
    | .squeeze l g _ => l == level && g == 0
    | _ => false) | throw (IO.userError "missing fold group")
  let original ← readTable (← IO.FS.readBinFile "native.trace")
  let changed ← readTable (← IO.FS.readBinFile (run ++ "/fork.trace"))
  let expected ← IO.FS.readBinFile (run ++ "/answer.bin")
  let (_, fork) ← sharedOracles original changed index fun a b =>
    match foldChallenges group a, foldChallenges group b with
    | some left, some right => b == expected && left != right
    | _, _ => false
  let input := pub.sealed.withSponge { Duplex.empty with ideal := some fork }
  let .verdict (.reject op site) := verifyProof input proof | throw (IO.userError "expected rejection")
  let (result, state) := Replayer.runFrom input proof messages ops.zipIdx.toList (Replayer.channelStart input)
  let .error (.reject replayOp replaySite) := result | throw (IO.userError "expected replay rejection")
  unless op == replayOp && site == replaySite && state.derived.foldMessages.any
      (fun (l, g, bytes) => l == level && g == 0 && bytes == expected) do
    throw (IO.userError "different fold challenge or stopping point")
  let replayTrace := run ++ "/replay.trace"
  writeTrace replayTrace fork state.sponge.events
  unless (← IO.FS.readBinFile replayTrace) == (← IO.FS.readBinFile (run ++ "/fork.trace")) do
    throw (IO.userError "native and logical replay sponge events differ")
  let some finalMessage := messages[state.next - 1]? | throw (IO.userError "missing last message")
  unless finalMessage.offset + finalMessage.size == count && count < proof.size - 1 do
    throw (IO.userError "unexpected logical cursor")
  let short := proof.extract 0 (proof.size - 1)
  let .error bad := decode ops short | throw (IO.userError "expected incomplete terminal message")
  let .malformed rejected := verifyProof input short | throw (IO.userError "decoder ran past malformed message")
  unless bad == rejected do throw (IO.userError "different decoding error")
  IO.println s!"{run}: decoded {proof.size}, used {count}, rejected at {op} {site}; truncated input malformed at {bad.op}, byte {bad.offset}"

def main (args : List String) : IO Unit := do
  if let ["reads", run, index, level, count] := args then
    return ← checkReads run (← IO.ofExcept (natural index)) (← IO.ofExcept (natural level))
      (← IO.ofExcept (natural count))
  let [value] := args | throw (IO.userError "expected the zero-based native event index")
  let index ← IO.ofExcept (natural value)
  let original ← readTable (← IO.FS.readBinFile "../native.trace")
  let changed ← readTable (← IO.FS.readBinFile "fork.trace")
  let (baseline, fork) ← sharedOracles original changed index fun a b =>
    a.size == 32 && a.set! 0 (a.get! 0 ^^^ 1) == b
  let pub ← readPublic
  checkAccepted pub (← IO.FS.readBinFile "../fixture/proof.bin") baseline "baseline-lean.trace" "../native.trace"
  checkAccepted pub (← readFixture "proof.bin") fork "fork-lean.trace" "fork.trace"
