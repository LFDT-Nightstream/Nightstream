import ProtogaLattice.Proofs.Compression.Opening.Keccak
import ProtogaLattice.Proofs.Compression.Opening.Pinned.Rows
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Openings.Check

/-!
# Lean's opening transcript and proofs of work on the mutants of a real opening

The Lean side of the mutant test of DR-053, section 12.

    lake env lean --run scripts/opening_mutant_check.lean <map> <session> <opening> <log> <mutants> <out>

`<map>`, `<session>`, `<opening>` and `<log>` are those of `opening_channel_check.lean`. A
line of `<mutants>` is `<name> <offset> <removed bytes> <inserted hex or ->`.

For each mutant that the stream decodes, the script replays it on `OpeningKeccak.channel`
with the public strings of the log of the unmutated run, from the saved state before the
first changed item. It writes `<name> work <items>` when a proof of work fails, `<items>`
being the number of items read up to that nonce, `<name> payload <items>` when every proof
of work passes and `AkitaTerminalCheck.payload` refuses the terminal payload, and
`<name> passes <items>` otherwise. A refused string is `<name> refuses -`.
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

def publicStrings (log : Array String) : Array (List Bytes) × Bytes := Id.run do
  let mut publics : Array (List Bytes) := #[[]]
  let mut binding : Bytes := []
  let mut seenInstance := false
  let mut lengthBefore := false
  for line in log do
    let parts := line.splitOn " "
    let operation := parts.headD ""
    if operation == "absorb-public" then
      if seenInstance then
        publics := publics.modify (publics.size - 1) (· ++ [hexBytes (parts.getD 1 "")])
      else
        binding := hexBytes (parts.getD 1 "")
        seenInstance := true
      lengthBefore := false
    else if operation == "absorb-item" && lengthBefore then
      lengthBefore := false
    else
      publics := publics.push []
      lengthBefore := operation == "absorb-length"
  return (publics, binding)

def itemStarts : (items : List Slot) → Values items → ℕ → List ℕ
  | [], _, _ => []
  | s :: rest, v, start => start :: itemStarts rest v.2 (start + (s.codec.encode v.1).length)

/-- The state before each step of an accepted replay. -/
def statesBefore (ch : Channel State) :
    (steps : List Step) → State → Values (slots steps) → Array State → Array State
  | [], _, _, saved => saved
  | .recv s :: rest, st, v, saved => statesBefore ch rest (ch.absorb st s v.1) v.2 (saved.push st)
  | .grind _ s :: rest, st, v, saved =>
      statesBefore ch rest (ch.work (ch.absorb st s v.1)).2 v.2 (saved.push st)
  | .draw bytes :: rest, st, v, saved => statesBefore ch rest (ch.squeeze st bytes).2 v (saved.push st)

/-- The replay from the saved state before step `first`: the number of items read when a
proof of work fails. -/
def failedWork (ch : Channel State) (saved : Array State) (first : ℕ) :
    (steps : List Step) → (index items : ℕ) → State → Values (slots steps) → Option ℕ
  | [], _, _, _, _ => none
  | .recv s :: rest, index, items, st, v =>
      if index < first then failedWork ch saved first rest (index + 1) (items + 1) st v.2
      else
        let st := if index = first then saved.getD index st else st
        failedWork ch saved first rest (index + 1) (items + 1) (ch.absorb st s v.1) v.2
  | .grind bits s :: rest, index, items, st, v =>
      if index < first then failedWork ch saved first rest (index + 1) (items + 1) st v.2
      else
        let st := if index = first then saved.getD index st else st
        let worked := ch.work (ch.absorb st s v.1)
        if grindAccepts bits worked.1 then
          failedWork ch saved first rest (index + 1) (items + 1) worked.2 v.2
        else some (items + 1)
  | .draw bytes :: rest, index, items, st, v =>
      if index < first then failedWork ch saved first rest (index + 1) items st v
      else
        let st := if index = first then saved.getD index st else st
        failedWork ch saved first rest (index + 1) items (ch.squeeze st bytes).2 v

def itemSteps : List Step → ℕ → List ℕ
  | [], _ => []
  | .draw _ :: rest, index => itemSteps rest (index + 1)
  | _ :: rest, index => index :: itemSteps rest (index + 1)

def main (args : List String) : IO UInt32 := do
  let [name, session, opening, log, mutants, out] := args
    | throw (IO.userError "usage: <map> <session> <opening> <log> <mutants> <out>")
  let some steps := stepsOf name | throw (IO.userError "no such map")
  let bytes := (← IO.FS.readBinFile opening).toList
  let (publics, binding) := publicStrings (← IO.FS.lines log)
  let descriptor := (binding.drop 40).take (wordOf ((binding.drop 32).take 8)).toNat
  let preamble := AkitaRootSponge.preamble session.toUTF8.toList descriptor
  let between : List Event → List Bytes := fun events => publics.getD events.length []
  let ch := channel between
  let some values := (stream (slots steps)).exact bytes | throw (IO.userError "opening refused")
  let saved := statesBefore ch steps (start between preamble) values #[]
  let starts := (itemStarts (slots steps) values 0).toArray
  let stepOfItem := (itemSteps steps 0).toArray
  let payloadStart := starts.getD (starts.size - 1) 0 + 4
  let handle ← IO.FS.Handle.mk out .write
  let honest := failedWork ch saved 0 steps 0 0 (start between preamble) values
  let honestPayload := (AkitaTerminalCheck.payload (bytes.drop payloadStart)).isSome
  handle.putStrLn s!"unmutated {match honest with | none => "passes" | some n => s!"work {n}"} payload {honestPayload}"
  handle.flush
  for line in (← IO.FS.lines mutants) do
    let [mutant, offset, removed, inserted] := line.splitOn " "
      | throw (IO.userError s!"no mutant: {line}")
    let offset := offset.toNat!
    let changed := bytes.take offset ++ hexBytes inserted ++ bytes.drop (offset + removed.toNat!)
    match (stream (slots steps)).exact changed with
    | none => handle.putStrLn s!"{mutant} refuses -"
    | some changedValues =>
      let item := (starts.toList.filter (· ≤ offset)).length - 1
      let first := stepOfItem.getD item 0
      match failedWork ch saved first steps 0 0 (start between preamble) changedValues with
      | some items => handle.putStrLn s!"{mutant} work {items}"
      | none =>
        if (AkitaTerminalCheck.payload (changed.drop payloadStart)).isSome then
          handle.putStrLn s!"{mutant} passes {starts.size}"
        else handle.putStrLn s!"{mutant} payload {starts.size}"
  return 0
