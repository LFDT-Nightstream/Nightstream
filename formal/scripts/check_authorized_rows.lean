import W22AuthorizedSetup

open ProtogaLattice.Akita.Automatic.Authorized

def check (dir : System.FilePath) (name : String) (c : Fin 3) : IO Unit := do
  let item ← IO.ofExcept <| readLocal (shape c)
    (← IO.FS.readBinFile (dir / s!"{name}.native.bin"))
    (← IO.FS.readBinFile (dir / s!"{name}.app.bin"))
  IO.eprintln s!"{name} has {item.application.length} application and {item.native.rows.length} native rows"
  unless approved c item do throw <| IO.userError s!"{name} failed its registration check"
  IO.eprintln s!"{name} passed"

def main (args : List String) : IO Unit := do
  match args with
  | [dir, "wasm"] => check dir "wasm" 0
  | [dir, "interleaving"] => check dir "interleaving" 2
  | [dir] =>
    check dir "wasm" 0
    check dir "interleaving" 2
  | _ => throw <| IO.userError "expected capture directory and optional wasm or interleaving"
