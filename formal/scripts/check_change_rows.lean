import K30ChangeNativeCertificate
import K30ChangeRegisterWire

/-! # Check the two static history programs against the native DR-039 matrices -/

open ProtogaLattice.Akita.K30.Change

def main (args : List String) : IO Unit := do
  let dir :: keys := args | throw (IO.userError "expected capture directory and optional key names")
  let capture : System.FilePath := dir
  let fixture : System.FilePath := "../vectors/starstream/change"
  let wires ← (List.range 4).mapM fun i => do
    return (← IO.FS.readBinFile (fixture / s!"tx{i}.bin")).data.toList
  let some (g, _) := Register.read (← IO.FS.readBinFile (fixture / "coin.wasm")) wires
    (← IO.FS.readBinFile (fixture / "layouts.cbor")) (← IO.FS.readBinFile (fixture / "openings.cbor"))
    | throw (IO.userError "invalid change registration")
  for key in (if keys.isEmpty then ["wasm", "interleaving"] else keys) do
    let i : Fin 4 ← match key with
      | "wasm" => pure 0
      | "interleaving" => pure 3
      | _ => throw (IO.userError "unknown key")
    let d ← IO.ofExcept (Native.readLocal i (← IO.FS.readBinFile (capture / s!"{key}.native.bin"))
      (← IO.FS.readBinFile (capture / s!"{key}.app.bin")))
    IO.eprintln s!"Checking {key} with {d.application.length} application and {d.native.rows.length} native rows"
    unless Native.accepts i (g i) d do throw (IO.userError s!"{key} failed column correspondence")
    IO.eprintln s!"{key} passed"
