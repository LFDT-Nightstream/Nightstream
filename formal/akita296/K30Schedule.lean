import W24Schedules
import tests.Meta.AxiomAudit

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.K30Schedule
open AkitaSchedules

abbrev Numbers := List (List ℕ) × List ℕ

def batch {n : ℕ} (B : Batch (Fin n)) (family : ℕ → ℕ × ℕ)
    (digits vars width : ℕ) : Numbers :=
  ((List.finRange n).map fun (g : Fin n) => AkitaSchedules.entry (family g) (B.shape g) (B.opening g) (B.fold g) none,
    [((List.finRange n).map fun g => columns (B.shape g) (B.opening g)).sum,
      aligned (B.quotientRoom digits) (groupsAlign B), vars, B.rowCount, width])

def packing (L : Key20.Level) (family : ℕ × ℕ) (digits : ℕ) : Numbers :=
  ([AkitaSchedules.entry family L.shape L.opening L.fold none],
    [columns L.shape L.opening, aligned (L.opening.quotientRoom L.fold digits)
      (block L.opening), L.vars, L.opening.rowCount, L.batch])

def traceLevel (L : Key20.Level) (family : ℕ × ℕ) (norm : Option Key20.Squared) : Numbers :=
  ([AkitaSchedules.entry family L.shape L.opening L.fold norm], [columns L.shape L.opening,
    L.opening.cells L.fold, L.vars, L.opening.traceRowCount, L.batch])

def check (file : String) (index count setupVars : ℕ) (expected : Row)
    (tower : List Numbers) (term : List ℕ) (natural : ℕ := 2 ^ setupVars) : IO Unit := do
  unless Nat.clog 2 natural == setupVars do throw <| IO.userError "KEY30 setup extent changed"
  let catalog ← IO.ofExcept (Lean.Json.parse file)
  let rows ← IO.ofExcept <| (catalog.getObjVal? "rows") >>= Lean.Json.getArr?
  unless rows.size == count do throw <| IO.userError "KEY30 row count changed"
  let some item := rows[index]? | throw <| IO.userError "missing KEY30 row"
  let actual ← IO.ofExcept (row item)
  unless actual == expected do throw <| IO.userError s!"KEY30 row differs {repr actual}"
  let s ← IO.ofExcept (item.getObjVal? "schedule")
  let numbers ← IO.ofExcept (fileTower s)
  unless numbers == tower do
    throw <| IO.userError s!"KEY30 fold parameters differ, file {numbers}, model {tower}"
  let last ← IO.ofExcept (s.getObjVal? "terminal" >>= fileTerminal)
  unless last == term do throw <| IO.userError s!"KEY30 terminal differs {last}"
  let folds ← IO.ofExcept ((s.getObjVal? "recursive_folds") >>= Lean.Json.getArr?)
  let root ← IO.ofExcept (s.getObjVal? "root")
  for (level, model) in (root :: folds.toList).zip expected.levels do
    let params ← IO.ofExcept (level.getObjVal? "params")
    let encoding ← IO.ofExcept (params.getObjVal? "source_encoding")
    let expectedEncoding := if model.ringCheck == .quotientLift then
        Lean.Json.str "CanonicalCoefficientTable"
      else Lean.Json.mkObj [("TensorSubfieldProjection", Lean.Json.mkObj [("extension_degree", 2)])]
    unless encoding == expectedEncoding do throw <| IO.userError "KEY30 source encoding changed"
    let groups ← IO.ofExcept <| field params ["groups", "entries"] >>= Lean.Json.getArr?
    for (g, desc) in groups.toList.zip model.groups do
      let setup ← IO.ofExcept <| g.getObjVal? "setup_natural_len"
      let length := if desc.setup then Lean.toJson natural else Lean.Json.null
      unless setup == length do throw <| IO.userError "KEY30 setup prefix changed"
      let polys ← IO.ofExcept <| nat g ["profile", "group", "num_polynomials"]
      unless polys == 1 do throw <| IO.userError "KEY30 group multiplicity changed"
      let digits ← IO.ofExcept <| nat g ["opening", "num_digits_open"]
      let outer ← IO.ofExcept <| nat g ["profile", "outer", "digits", "num_digits"]
      unless digits == outer do throw <| IO.userError "KEY30 opening width changed"

end NightstreamFPrime.Spec.Compression.Akita.K30Schedule
