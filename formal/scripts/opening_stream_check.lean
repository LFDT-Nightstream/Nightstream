import ProtogaLattice.Proofs.Compression.Opening.Pinned.Rows

/-!
# Lean's opening-stream decoder on a file of bytes and on its mutants

The Lean side of the differential test of DR-053, section 11.

    lake env lean --run scripts/opening_stream_check.lean <map> <opening> <mutants> <out>

`<map>` is `one_block`, `two_tables` or `one_accumulator`. The script decodes `<opening>` with
`OpeningStream.stream` at the pinned row's items (`OneBlock.items` and its neighbours, which
`OpeningPinned.Checked.items` proves to be the items of the row's steps), requiring the end of
the string, and writes
`item <index> <start> <end>` for each item and `reencode same` when the value's encoding is
the file. For each line `<name> <offset> <removed> <hex of the inserted bytes, or ->` of
`<mutants>` it writes `<name> decodes -` or `<name> refuses <index>`, the index being that of
the first item that does not decode, or the number of items when bytes are left over.
-/

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.Lane.OpeningStream
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier ProtogaLattice.Exec.IVC.Lane.OpeningPinned
  ProtogaLattice.Exec.IVC.Lane.CompressedArgument

def itemEnds : (items : List Slot) → Values items → ℕ → List ℕ
  | [], _, _ => []
  | s :: rest, v, start =>
    let stop := start + (s.codec.encode v.1).length
    stop :: itemEnds rest v.2 stop

def firstRefused : List Slot → Bytes → ℕ → Option ℕ
  | [], bs, index => if bs.isEmpty then none else some index
  | s :: rest, bs, index =>
    match s.codec.read bs with
    | none => some index
    | some (_, tail) => firstRefused rest tail (index + 1)

def hexDigit (c : Char) : ℕ :=
  if c.isDigit then c.toNat - 48 else c.toNat - 87

def hexBytes (text : String) : Bytes :=
  let rec go : List Char → Bytes
    | hi :: lo :: rest => UInt8.ofNat (16 * hexDigit hi + hexDigit lo) :: go rest
    | _ => []
  if text == "-" then [] else go text.toList

def itemsOf : String → Option (List Slot)
  | "one_block" => some OneBlock.items
  | "two_tables" => some TwoTables.items
  | "one_accumulator" => some OneAccumulator.items
  | _ => none

def main (args : List String) : IO UInt32 := do
  let [name, opening, mutants, out] := args | throw (IO.userError "usage: <map> <opening> <mutants> <out>")
  let some items := itemsOf name | throw (IO.userError "no such map")
  let bytes := (← IO.FS.readBinFile opening).toList
  let handle ← IO.FS.Handle.mk out .write
  match (stream items).exact bytes with
  | none => handle.putStrLn "opening refused"
  | some value =>
    let mut start := 0
    let mut index := 0
    for stop in itemEnds items value 0 do
      handle.putStrLn s!"item {index} {start} {stop}"
      start := stop
      index := index + 1
    handle.putStrLn (if (stream items).encode value == bytes then "reencode same" else "reencode differs")
  for line in (← IO.FS.lines mutants) do
    let [mutant, offset, removed, inserted] := line.splitOn " " | throw (IO.userError s!"no mutant: {line}")
    let changed := bytes.take offset.toNat! ++ hexBytes inserted ++ bytes.drop (offset.toNat! + removed.toNat!)
    let decoded := ((stream items).exact changed).isSome
    let refused := firstRefused items changed 0
    if decoded != refused.isNone then throw (IO.userError s!"the decoder and its items disagree on {mutant}")
    handle.putStrLn (match refused with
      | none => s!"{mutant} decodes -"
      | some index => s!"{mutant} refuses {index}")
  return 0
