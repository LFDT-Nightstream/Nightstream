import ProtogaLattice.Proofs.Compression.Opening.Keccak
import ProtogaLattice.Proofs.Compression.Opening.Pinned.Rows
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Openings.Check

/-!
# Lean's opening transcript and proofs of work on the mutants of a real opening

The Lean side of the mutant test of DR-053, section 12.

    lake env lean --run scripts/opening_mutant_check.lean <map> <session> <opening> <log> <mutants> <out> [stream]

`<map>`, `<session>`, `<opening>` and `<log>` are those of `opening_channel_check.lean`. A
line of `<mutants>` is `<name> <offset> <removed bytes> <inserted hex or ->`.

The script replays each mutant on `OpeningKeccak.channel` with the public strings of the log
of the unmutated run, from the saved state before the first changed item, and reads the
items from the bytes one by one. It writes `<name> refuses <items>` when an item's codec
refuses, `<items>` being the number of items read before it, `<name> work <items>` when a
proof of work fails, `<items>` counting that nonce, `<name> payload <items>` when every
proof of work passes and `AkitaTerminalCheck.payload` refuses the terminal payload, and
`<name> passes <items>` otherwise. With `stream`, a mutant whose change lies in the terminal
payload or in its length is not run: `<name> skipped <items>`.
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

/-- What the replay of a string's tail finds first. -/
inductive Found where
  | refused (items : ℕ)
  | work (items : ℕ)
  | passes

/-- The replay of the bytes of the items from a step on: each item is read from the bytes
by its codec as `OpeningStream.stream` reads it, and the replay stops at the first item that
its codec refuses and at the first proof of work that fails. -/
def replayBytes (ch : Channel State) : List Step → ℕ → State → Bytes → Found
  | [], items, _, bs => if bs.isEmpty then .passes else .refused items
  | .recv s :: rest, items, st, bs =>
      match s.codec.read bs with
      | none => .refused items
      | some (value, tail) => replayBytes ch rest (items + 1) (ch.absorb st s value) tail
  | .grind bits s :: rest, items, st, bs =>
      match s.codec.read bs with
      | none => .refused items
      | some (value, tail) =>
        let worked := ch.work (ch.absorb st s value)
        if grindAccepts bits worked.1 then replayBytes ch rest (items + 1) worked.2 tail
        else .work (items + 1)
  | .draw bytes :: rest, items, st, bs => replayBytes ch rest items (ch.squeeze st bytes).2 bs

def itemSteps : List Step → ℕ → List ℕ
  | [], _ => []
  | .draw _ :: rest, index => itemSteps rest (index + 1)
  | _ :: rest, index => index :: itemSteps rest (index + 1)

def main (args : List String) : IO UInt32 := do
  let name :: session :: opening :: log :: mutants :: out :: more := args
    | throw (IO.userError "usage: <map> <session> <opening> <log> <mutants> <out> [stream]")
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
  let honest := replayBytes ch steps 0 (start between preamble) bytes
  let honestPayload := (AkitaTerminalCheck.payload (bytes.drop payloadStart)).isSome
  handle.putStrLn s!"unmutated {match honest with | .passes => "passes" | .work n => s!"work {n}" | .refused n => s!"refuses {n}"} payload {honestPayload}"
  handle.flush
  for line in (← IO.FS.lines mutants) do
    let [mutant, offset, removed, inserted] := line.splitOn " "
      | throw (IO.userError s!"no mutant: {line}")
    let offset := offset.toNat!
    let changed := bytes.take offset ++ hexBytes inserted ++ bytes.drop (offset + removed.toNat!)
    if more == ["stream"] && payloadStart ≤ offset + 4 then
      handle.putStrLn s!"{mutant} skipped {starts.size}"
      continue
    let item := (starts.toList.filter (· ≤ offset)).length - 1
    let first := stepOfItem.getD item 0
    let state := saved.getD first (start between preamble)
    match replayBytes ch (steps.drop first) item state (changed.drop (starts.getD item 0)) with
    | .refused items => handle.putStrLn s!"{mutant} refuses {items}"
    | .work items => handle.putStrLn s!"{mutant} work {items}"
    | .passes =>
      if (AkitaTerminalCheck.payload (changed.drop payloadStart)).isSome then
        handle.putStrLn s!"{mutant} passes {starts.size}"
      else handle.putStrLn s!"{mutant} payload {starts.size}"
  return 0
