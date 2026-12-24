import ProtogaLattice.Proofs.Compression.Verifier.LookupTable

/-!
# Lookup codes, batched table inverses and pole refusals

Each case runs `LookupTable.lookupCode`, `LookupTable.tableInverses`, `LookupTable.inverseAt` or
`LookupTable.combineInverses`, the functions of the listed theorems.
-/

open Lean ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane.CompressedArgument
  ProtogaLattice.Compression.Verifier.LookupTable

attribute [local instance] Circuit.fact_nonSquare_v1

namespace LogUpLookupVectors

def modulus : ℕ := Params.v1Modulus

/-- Rust `lookup::OUTSIDE`, `u16::MAX`. -/
def outside : ℕ := 65535

def pair (x : E) : List ℕ := [x.re.val, x.im.val]

def words (taus : Fin 4 → Base) : Json := toJson (List.ofFn fun k => (taus k).val)

def weight (bound : ℕ) (k : Fin 4) : E :=
  ⟨Fin.ofNat _ (0x9e3779b97f4a7c15 * (bound + k.val + 1)),
    Fin.ofNat _ (0xbf58476d1ce4e5b9 * (bound + 3 * k.val + 2))⟩

/-- Challenges next to each end of the table, at the middle of the field and at a large word. -/
def clearTaus (bound : ℕ) : Fin 4 → Base :=
  ![((bound + 1 : ℕ) : Base), ((modulus - bound - 1 : ℕ) : Base), ((modulus / 2 : ℕ) : Base),
    ((0x9e3779b97f4a7c15 : ℕ) : Base)]

def codeCase (bound value : ℕ) : Json :=
  .mkObj [("bound", toJson bound), ("value", toJson value),
    ("code", toJson (lookupCode bound (value : Base)))]

def codeCases : List Json :=
  ([3, 128, 384, 24576] : List ℕ).flatMap fun bound =>
    [0, 1, bound - 1, bound, bound + 1, modulus - bound - 1, modulus - bound, modulus - bound + 1,
      modulus - 1, modulus / 2].map (codeCase bound)

def acceptCase (bound : ℕ) : IO Json := do
  let taus := clearTaus bound
  let weights := weight bound
  let some inv := tableInverses bound taus
    | throw <| IO.userError s!"a clear challenge is a pole at bound {bound}"
  return .mkObj [("bound", toJson bound), ("taus", words taus),
    ("weights", toJson (List.ofFn fun k => pair (weights k))),
    ("inverses", toJson (List.ofFn fun k => (inv k).map ZMod.val)),
    ("outside", toJson (List.ofFn fun k => (inverseAt inv k outside).val)),
    ("combined", toJson ((List.range (2 * bound + 1)).map fun v =>
      pair (combineInverses inv weights v)))]

def rejectCase (bound : ℕ) (k : Fin 4) (pole : Base) : IO Json := do
  let taus := Function.update (clearTaus bound) k pole
  let accepted := (tableInverses bound taus).isSome
  if accepted then
    throw <| IO.userError s!"pole {pole.val} accepted in slot {k.val} at bound {bound}"
  return .mkObj [("bound", toJson bound), ("slot", toJson k.val), ("pole", toJson pole.val),
    ("taus", words taus), ("accepted", toJson accepted)]

def rejectCases : IO (Array Json) := do
  let mut cases := #[]
  for bound in ([3, 256, 24576] : List ℕ) do
    for k in List.finRange 4 do
      for pole in [-(bound : Base), 0, (bound : Base)] do
        cases := cases.push (← rejectCase bound k pole)
  return cases

def theorems : List Name :=
  [``lookupCode_eq_some_iff, ``batchInverse_eq, ``tableInverses_isSome_iff,
   ``inverseAt_eq_fromCode, ``combineInverses_eq]

end LogUpLookupVectors

open LogUpLookupVectors

def main : IO Unit := do
  let accept ← ([3, 16, 128] : List ℕ).mapM acceptCase
  let data := Json.mkObj [
    ("schema", "pgl-vectors/logup_lookup/v1"),
    ("theorems", toJson (theorems.map toString)),
    ("code_cases", .arr codeCases.toArray),
    ("accept_cases", .arr accept.toArray),
    ("reject_cases", .arr (← rejectCases))]
  let dir : System.FilePath := "../vectors/logup_lookup"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "lookup.json") (data.compress ++ "\n")
