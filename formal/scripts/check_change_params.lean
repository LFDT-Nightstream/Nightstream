import K30ChangeNativeParams

/-! # Compare the Lean CCS and layout encodings with the native pp_digest inputs -/

open ProtogaLattice.Akita.K30.Change
open ProtogaLattice.Akita.Automatic.Authorized (decodeNative)

private def words (path : System.FilePath) : IO (List Nat) := do
  IO.ofExcept (Lean.fromJson? (← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))))

def main (args : List String) : IO Unit := do
  let dir :: keys := args | throw (IO.userError "expected capture directory and optional key names")
  let capture : System.FilePath := dir
  let fixture ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile "../vectors/starstream/change/pp.json"))
  let pp ← IO.ofExcept (Lean.fromJson? (α := List (List Nat)) fixture)
  let [a,b,c,d] := pp | throw (IO.userError "expected four lanes")
  unless a = b ∧ b = c do throw (IO.userError "expected a shared WASM program")
  for key in (if keys.isEmpty then ["wasm", "interleaving"] else keys) do
    let (i, expected) : Fin 4 × List Nat ← match key with
      | "wasm" => pure (0, a)
      | "interleaving" => pure (3, d)
      | _ => throw (IO.userError "unknown key")
    let stem := toString (expected.headD 0)
    unless (← words (capture / s!"{stem}.pp")) = expected do
      throw (IO.userError s!"{key} digest does not match pp.json")
    let seed := fun i : Fin 32 => i.val.toUInt8
    let setup := (List.range 8).map fun j => (List.range 4).foldr (fun k acc => 4*j+k+256*acc) 0
    unless (← words (capture / s!"{stem}.setup")) = setup ++ [17, 2^19] do
      throw (IO.userError s!"{key} unexpected setup words")
    let block ← IO.ofExcept (decodeNative (Native.shape i) (← IO.FS.readBinFile (capture / s!"{key}.native.bin")))
    let (ccs, layout) := Native.parameterBytes i block seed
    unless ccs == (← IO.FS.readBinFile (capture / s!"{stem}.ccs")) do
      throw (IO.userError s!"{key} CCS bytes differ")
    unless layout == (← IO.FS.readBinFile (capture / s!"{stem}.layout")) do
      throw (IO.userError s!"{key} layout bytes differ")
    IO.eprintln s!"{key} matched {ccs.size} CCS bytes, {layout.size} layout bytes and the pinned parameter digest"
