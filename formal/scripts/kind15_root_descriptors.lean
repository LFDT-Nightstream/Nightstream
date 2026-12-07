import ProtogaLattice.Implementation.Compression.Akita.Transcript.GrindingSchedule

/-!
# Emit the six Akita root descriptors in key30 schedule order

The Rust test `compare_kind15_root_descriptors` compares these bytes with the native encoder.
-/

open ProtogaLattice.Exec.IVC.Lane

open AkitaGrindingSchedule in
def checkPlan (row : Nat × Nat) : IO Unit := do
  let some runs := build row | throw <| IO.userError s!"missing grinding plan for {row}"
  let events := runs.flatMap Run.requests
  unless checkTrace row events do throw <| IO.userError s!"grinding plan differs from the descriptor for {row}"
  let beforeTerminal := events.takeWhile fun
    | .query level .. | .group level .. => level < 7
  let some arrival := beforeTerminal.foldlM Cursor.read ⟨runs,0⟩
    | throw <| IO.userError s!"invalid grinding prefix for {row}"
  unless arrival.offset == 0 && arrival.remaining.mapM Run.terminal == some (AkitaTerminalReplay.terminalPlan 16) do
    throw <| IO.userError s!"unexpected terminal boundary for {row}"
  unless events.getLast? == some (.group 7 0 6) do throw <| IO.userError s!"missing final group for {row}"
  if checkTrace row (events.dropLast ++ [Request.group 7 0 5]) || checkTrace row (events.drop 1) then
    throw <| IO.userError s!"accepted altered grinding trace for {row}"

def main : IO Unit := do
  let mut output := ByteArray.empty
  for row in CompressedSchedule.rows do
    checkPlan row
    let some bytes := AkitaRootDescriptor.descriptor row
      | throw <| IO.userError s!"missing descriptor for {row}"
    output := output ++ ⟨bytes.toArray⟩
  IO.FS.writeBinFile "../vectors/compressed/akita_root_descriptors.bin" output
