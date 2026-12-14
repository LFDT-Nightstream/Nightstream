import W22AuthorizedRows

open ProtogaLattice.Akita.Automatic.Authorized

private def check (dir : System.FilePath) (name : String) (s : Shape) (appRows : Nat) :
    IO Unit := do
  let app ← IO.ofExcept <| decodeAppFor s (← IO.FS.readBinFile (dir / s!"{name}.app.bin"))
  let n := app.length
  unless n = appRows do throw <| IO.userError s!"unexpected application height {n}"
  IO.println s!"{name} application: {n} rows"
  let block ← IO.ofExcept <| decodeNative s (← IO.FS.readBinFile (dir / s!"{name}.native.bin"))
  let m := block.rows.length
  unless m = s.rows ∧ block.k = s.own do throw <| IO.userError "unexpected native shape"
  IO.println s!"{name} native: {m} rows, {block.width} columns"

def main (args : List String) : IO Unit := do
  let [dir] := args | throw <| IO.userError "expected capture directory"
  check dir "interleaving" interleaver 81824
  check dir "wasm" wasm 881344
