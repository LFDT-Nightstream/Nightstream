import W22AuthorizedParams

open ProtogaLattice ProtogaLattice.Akita.Automatic.Authorized

private def fixture (path : System.FilePath) : IO Lean.Json := do
  IO.ofExcept <| Lean.Json.parse (← IO.FS.readFile path)

private def check (dir : System.FilePath) (out : Option System.FilePath) (name : String)
    (c : Fin 3) (expected : List Nat) : IO Unit := do
  let block ← IO.ofExcept <| decodeNative (shape c) (← IO.FS.readBinFile (dir / s!"{name}.native.bin"))
  let seed := fun j : Fin 32 => j.val.toUInt8
  if let some path := out then
    let bytes := parameterBytes c block seed
    IO.FS.writeBinFile (path / s!"{name}.ccs") bytes.1
    IO.FS.writeBinFile (path / s!"{name}.layout") bytes.2
    IO.println s!"{name} {bytes.1.size / 8} CCS words, {bytes.2.size / 8} layout words"
  else
    let digest := parameterDigest c block seed
    let actual := (Exec.Duplex.elemsOfBytes (q := Params.v1Modulus) digest).map Fin.val
    unless actual = expected do throw <| IO.userError s!"{name} digest mismatch: {actual}"
    IO.println s!"{name} {actual}"

def main (args : List String) : IO Unit := do
  let dir :: rest := args | throw <| IO.userError "expected capture directory"
  let out ← match rest with
    | [] => pure none
    | ["--export", path] => pure (some (System.FilePath.mk path))
    | _ => throw <| IO.userError "expected [--export directory]"
  let capture ← fixture (System.FilePath.mk dir / "start.json")
  let pins ← fixture "../vectors/starstream/registration.json"
  let seed ← IO.ofExcept (capture.getObjValAs? (List Nat) "seed")
  unless seed = List.range 32 do throw <| IO.userError "unexpected capture seed"
  let runs ← IO.ofExcept (capture.getObjValAs? (List Lean.Json) "runs")
  let pp ← IO.ofExcept (runs.mapM fun r => r.getObjValAs? (List Nat) "pp")
  let trusted ← IO.ofExcept (pins.getObjValAs? (List (List Nat)) "pp")
  unless pp = trusted do throw <| IO.userError "capture differs from registration"
  let [a,b,i] := pp | throw <| IO.userError "expected three runs"
  unless a = b do throw <| IO.userError "WASM registrations differ"
  check dir out "interleaving" 2 i
  check dir out "wasm" 0 a
