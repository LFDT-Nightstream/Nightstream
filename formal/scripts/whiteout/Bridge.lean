import tests.Whiteout.Gate

def main : IO Unit := do
  let stdin ← IO.getStdin
  let mut bytes := ByteArray.empty
  repeat
    let b ← stdin.read 16384
    if b.isEmpty then break
    bytes := bytes ++ b
    if bytes.size > 1 + 9771 + 241 * 16 + 256 * 1024 then throw (IO.userError "oversized public input")
  let some result := Whiteout.Completion.run bytes.toList
    | throw (IO.userError "invalid public inputs or exhausted transcript")
  (← IO.getStdout).write result
