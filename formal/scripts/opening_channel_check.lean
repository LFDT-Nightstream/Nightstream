import ProtogaLattice.Proofs.Compression.Opening.Keccak
import ProtogaLattice.Proofs.Compression.Opening.Pinned.Rows

/-!
# Lean's opening transcript against the log of Akita's verifier

The Lean side of the channel test of DR-053, section 12.

    lake env lean --run scripts/opening_channel_check.lean <map> <session> <opening> <log> <out>

`<map>` is `one_block`, `two_tables` or `one_accumulator`, `<session>` the session string of
the verifier's run, `<opening>` the opening proof and `<log>` the lines that the verifier's
transcript wrote while it accepted that proof: `<operation> <hex>` with the operations
`absorb-public`, `absorb-item`, `absorb-length`, `absorb-response`, `absorb-work`,
`squeeze-work`, `squeeze-fields` and `squeeze-message`.

The script takes from the log the instance descriptor and the public strings, in the place
where the verifier absorbed them. It replays the opening on `OpeningKeccak.channel` at the
pinned row's steps and writes, for each challenge and each word of a proof of work, whether
Lean's bytes are the log's.
-/

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.Lane.OpeningStream
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier ProtogaLattice.Exec.IVC.Lane.OpeningPinned
  ProtogaLattice.Exec.IVC.Lane.OpeningKeccak ProtogaLattice.Exec.IVC.Lane.CompressedArgument

def hexDigit (c : Char) : ℕ :=
  if c.isDigit then c.toNat - 48 else c.toNat - 87

def hexBytes (text : String) : Bytes :=
  let rec go : List Char → Bytes
    | hi :: lo :: rest => UInt8.ofNat (16 * hexDigit hi + hexDigit lo) :: go rest
    | _ => []
  go text.toList

def stepsOf : String → Option (List Step)
  | "one_block" => some OneBlock.steps
  | "two_tables" => some TwoTables.steps
  | "one_accumulator" => some OneAccumulator.steps
  | _ => none

/-- What the log holds: the first public string, the public strings after each number of
events, the challenges and the words of the proofs of work. -/
structure Logged where
  binding : Bytes := []
  publics : Array (List Bytes) := #[[]]
  challenges : Array Bytes := #[]
  works : Array Bytes := #[]
  lengthBefore : Bool := false
  seenInstance : Bool := false

def Logged.event (l : Logged) : Logged := { l with publics := l.publics.push [], lengthBefore := false }

def Logged.line (l : Logged) (operation : String) (bytes : Bytes) : Logged :=
  match operation with
  | "absorb-public" =>
    if l.seenInstance then
      { l with publics := l.publics.modify (l.publics.size - 1) (· ++ [bytes]), lengthBefore := false }
    else { l with binding := bytes, seenInstance := true }
  | "absorb-length" => { l.event with lengthBefore := true }
  | "absorb-item" => if l.lengthBefore then { l with lengthBefore := false } else l.event
  | "absorb-response" => l.event
  | "absorb-work" => l.event
  | "squeeze-work" => { l.event with works := l.works.push bytes }
  | _ => { l.event with challenges := l.challenges.push bytes }

/-- The state after the replay of `OpeningVerifier.replay`, which returns the transcript
without the words of the proofs of work. -/
def finalState (ch : Channel State) :
    (steps : List Step) → State → Values (slots steps) → Option State
  | [], st, _ => some st
  | .recv s :: rest, st, v => finalState ch rest (ch.absorb st s v.1) v.2
  | .grind bits s :: rest, st, v =>
      if grindAccepts bits (ch.work (ch.absorb st s v.1)).1 then
        finalState ch rest (ch.work (ch.absorb st s v.1)).2 v.2
      else none
  | .draw bytes :: rest, st, v => finalState ch rest (ch.squeeze st bytes).2 v

def tapeBytes (bytes : ℕ) (tape : Tape bytes) : Bytes :=
  (List.finRange bytes).map fun i => UInt8.ofNat (tape i).val

def main (args : List String) : IO UInt32 := do
  let [name, session, opening, log, out] := args
    | throw (IO.userError "usage: <map> <session> <opening> <log> <out>")
  let some steps := stepsOf name | throw (IO.userError "no such map")
  let bytes := (← IO.FS.readBinFile opening).toList
  let mut logged : Logged := {}
  for line in (← IO.FS.lines log) do
    match line.splitOn " " with
    | [operation, hex] => logged := logged.line operation (hexBytes hex)
    | [operation] => logged := logged.line operation []
    | _ => throw (IO.userError s!"no log line: {line}")
  let handle ← IO.FS.Handle.mk out .write
  let descriptorLength := (wordOf ((logged.binding.drop 32).take 8)).toNat
  let descriptor := (logged.binding.drop 40).take descriptorLength
  let preamble := AkitaRootSponge.preamble session.toUTF8.toList descriptor
  let boundInstance := preamble.drop (preamble.length - logged.binding.length)
  handle.putStrLn s!"descriptor {descriptor.length} bytes, instance binding {if boundInstance == logged.binding then "same" else "differs"}"
  let publics := logged.publics
  let between : List Event → List Bytes := fun events => publics.getD events.length []
  let ch := channel between
  let some values := (stream (slots steps)).exact bytes
    | do handle.putStrLn "opening refused"; return 1
  let replayed := (replay ch steps (start between preamble) values).isSome
  handle.putStrLn s!"replay {if replayed then "passes every proof of work" else "fails a proof of work"}"
  let some final := finalState ch steps (start between preamble) values
    | do handle.putStrLn "no final state"; return 1
  let mut challenge := 0
  let mut work := 0
  let mut sameChallenges := 0
  let mut sameWorks := 0
  for event in final.events.reverse do
    match event with
    | .item _ _ => pure ()
    | .challenge count tape =>
      let same := tapeBytes count tape == logged.challenges.getD challenge []
      if same then sameChallenges := sameChallenges + 1
      handle.putStrLn s!"challenge {challenge} {count} {if same then "same" else "differs"}"
      challenge := challenge + 1
    | .work word =>
      let same := bytesOf word.toUInt64 == logged.works.getD work []
      if same then sameWorks := sameWorks + 1
      handle.putStrLn s!"work {work} {if same then "same" else "differs"}"
      work := work + 1
  handle.putStrLn s!"challenges {sameChallenges} of {challenge} the same, the log has {logged.challenges.size}"
  handle.putStrLn s!"works {sameWorks} of {work} the same, the log has {logged.works.size}"
  handle.putStrLn s!"public strings {(publics.toList.map List.length).sum}"
  return 0
