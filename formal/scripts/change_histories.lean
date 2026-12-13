import tests.Exec.ExecChange
import Lean.Data.Json

/-! # Recompute the DR-039 public lane histories from Starstream transaction digests and roots. -/

open ProtogaLattice ProtogaLattice.Tests.ExecChange

def words (n : ℕ) (xs : Array ℕ) : IO (Fin n → Exec.Memory.F) := do
  unless xs.size == n && xs.all (· < Params.v1Modulus) do
    throw (IO.userError "wrong field width or noncanonical word")
  return fun i => Fin.ofNat Params.v1Modulus xs[i.val]!

def main (args : List String) : IO Unit := do
  let [input, output] := args | throw (IO.userError "expected captures.json histories.json")
  let data ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile input))
  let ids ← IO.ofExcept (data.getObjValAs? (Array (Array ℕ)) "digests")
  let lanes ← IO.ofExcept (data.getObjValAs? (Array (Array (Array (Array ℕ)))) "lanes")
  unless ids.size == 3 && lanes.size == 4 do throw (IO.userError "expected three spends in four lanes")
  let mut result := #[]
  for entries in lanes do
    unless entries.size == 3 do throw (IO.userError "wrong lane length")
    let mut history : Root := 0
    let mut states := #[]
    for id in ids, entry in entries do
      unless id.all (· < 2^32) && entry.size == 3 do throw (IO.userError "wrong frame")
      history := advance history ⟨← words 8 id, ← words 4 entry[0]!, ← words 4 entry[1]!⟩
      unless history == (← words 4 entry[2]!) do throw (IO.userError "Rust history mismatch")
      states := states.push ((List.ofFn history).map Fin.val)
    result := result.push states
  IO.FS.writeFile output ((Lean.toJson result).compress ++ "\n")
