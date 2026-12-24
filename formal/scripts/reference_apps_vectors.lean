import Lean.Data.Json
import ProtogaLattice.Proofs.Circuits.Assembly.ReferenceApps
import ProtogaLattice.Implementation.Export.Vectors.Fill
import ProtogaLattice.Foundations.Ring.Rq.Setup

/-! # The built-in applications' CCSs, steps and rejected assignments -/

open Lean ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.Circuit

namespace ReferenceAppsVectors

local notation "Q" => Params.v1Modulus

def felts (xs : List (Fin Q)) : Json :=
  Json.arr (xs.map fun x => Json.str (toString x.val)).toArray

/-- `StepBuilder`'s `padded` (`crates/protogalattice/src/circuit/ccs/builder.rs`): `n` rounded up
to a power of two, at least 2. -/
def padded (n : ℕ) : ℕ :=
  max 2 n.nextPowerOfTwo

@[noinline] def table {M : ℕ} (f : Fin M → Fin Q) : Array (Fin Q) :=
  Array.ofFn f

@[noinline] def reading (cells : Array (Fin Q)) (M : ℕ) : Fin M → Fin Q :=
  fun c => cells.getD c.val 0

def fixed (z : Fin 4 → Fin Q) : Fin 4 → Fin Q :=
  reading (table z) 4

/-- One step of the block `B`: the state, the private inputs, the witness and the next state that
the step's function gives. -/
structure AppStep (B : Block Q 4) where
  z : Fin 4 → Fin Q
  secret : List (Fin Q)
  ω : Fin (4 + B.k) → Fin Q
  next : Fin 4 → Fin Q

def counterSteps (z : Fin 4 → Fin Q) : ℕ → List (AppStep counterBlock)
  | 0 => []
  | n + 1 =>
    let next := fixed (counterF z)
    ⟨z, [], counterApp.witness z, next⟩ :: counterSteps next n

def inverseSteps (z : Fin 4 → Fin Q) : List (Fin Q × Fin Q) → List (AppStep inverseBlock)
  | [] => []
  | (a, b) :: rest =>
    let next := fixed (inverseF a z)
    ⟨z, [a, b], inverseWitness a b z, next⟩ :: inverseSteps next rest

@[noinline] def chainOps : List (Op Q) :=
  chainApp.ops

@[noinline] def chainWitnessArr (z next : Fin 4 → Fin Q) : Array (Fin Q) :=
  let init : Array (Fin Q) := #[1, z 0, z 1, z 2, z 3, next 0, next 1, next 2, next 3]
  let filled := ProtogaLattice.Export.Circuit.fillArr chainOps init
  Array.ofFn fun j : Fin (4 + chainApp.block.k) => filled.getD (5 + j.val) 0

def chainSteps (z : Fin 4 → Fin Q) : ℕ → List (AppStep chainApp.block)
  | 0 => []
  | n + 1 =>
    let next := fixed (chainF z)
    ⟨z, [], reading (chainWitnessArr z next) (4 + chainApp.block.k), next⟩ :: chainSteps next n

def counterStart : Fin 4 → Fin Q :=
  ![0, 1, -1, 9223372036854775808]

def inverseStart : Fin 4 → Fin Q :=
  ![3, 5, 7, 11]

def chainStart : Fin 4 → Fin Q :=
  ![1, 2, 3, 4]

def reject {size : ℕ} (name label : String) (cs : FqCCS Q size size 4)
    (fields : List (String × Json)) (a : Fin size → Fin Q) : IO Json := do
  let accepted := cs.satC a
  if accepted then throw <| IO.userError s!"{name}: {label} accepted"
  return .mkObj (fields ++ [("assignment", felts (List.ofFn a)), ("sat", toJson accepted),
    ("rows", felts (List.ofFn (cs.rowValC a)))])

def app {B : Block Q 4} (name : String) (steps refused : List (AppStep B)) (cols : List ℕ) :
    IO Json := do
  let rowsList := B.rows
  let size := padded (max rowsList.length B.width)
  let cs0 : FqCCS Q size size 4 := compileCells size size 4 rowsList
  let m0 := cs0.mats 0
  let m1 := cs0.mats 1
  let m2 := cs0.mats 2
  let m3 := cs0.mats 3
  let cs : FqCCS Q size size 4 :=
    { mats := fun l => match l.val with | 0 => m0 | 1 => m1 | 2 => m2 | _ => m3,
      terms := cs0.terms, w := cs0.w }
  let assign (s : AppStep B) : Fin size → Fin Q :=
    reading (table (B.assignment size s.z s.ω)) size
  let mut valid : Array Json := #[]
  for s in steps do
    let a := assign s
    unless cs.satC a do throw <| IO.userError s!"{name}: a step's rows do not hold"
    unless List.ofFn (B.step s.z s.ω) == List.ofFn s.next do
      throw <| IO.userError s!"{name}: a step's next state is not its function's"
    valid := valid.push <| Json.mkObj [("inputs", felts (List.ofFn s.z)),
      ("private_inputs", felts s.secret), ("outputs", felts (List.ofFn s.next)),
      ("assignment", felts (List.ofFn a))]
  let some start := steps.head? | throw <| IO.userError s!"{name}: no step"
  let a := assign start
  let mut rejects : Array Json := #[]
  for col in cols do
    if h : col < size then
      let c : Fin size := ⟨col, h⟩
      let changed := reading (table (Function.update a c (a c + 1))) size
      rejects := rejects.push
        (← reject name s!"column {col}" cs [("column", toJson col)] changed)
    else throw <| IO.userError s!"{name}: no column {col}"
  for s in refused do
    rejects := rejects.push (← reject name "private inputs" cs
      [("inputs", felts (List.ofFn s.z)), ("private_inputs", felts s.secret)] (assign s))
  return .mkObj [("name", toJson name), ("size", toJson size), ("rows", toJson rowsList.length),
    ("columns", toJson B.width), ("own_columns", toJson B.k),
    ("ccs_words", toJson ((ccsWords cs).map toString)), ("steps", .arr valid),
    ("rejects", .arr rejects)]

def file : IO Json := do
  let apps ← [app "counter" (counterSteps counterStart 3) [] (List.range counterBlock.width),
    app "inverse"
      (inverseSteps inverseStart [(2, 9223372036854775779), (-1, -1),
        (9223372036854775808, 10942983772539564483)])
      (inverseSteps inverseStart [(0, 0)] ++ inverseSteps inverseStart [(0, 1)] ++
        inverseSteps inverseStart [(2, 3)])
      (List.range inverseBlock.width),
    app "chain" (chainSteps chainStart 3) [] [0, 1, 4, 5, 6, 7, 8, 9, 158]].mapM id
  return .mkObj [("schema", "pgl-vectors/reference_apps/v1"), ("q", toJson (toString Q)),
    ("state_width", 4), ("apps", toJson apps),
    ("theorems", toJson ["ProtogaLattice.Tests.ExecReferenceApps.blockCCS",
      "ProtogaLattice.Tests.ExecReferenceApps.referenceAppsTransition"])]

end ReferenceAppsVectors

def main : IO Unit := do
  let dir : System.FilePath := "../vectors/reference_apps"
  let data ← ReferenceAppsVectors.file
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "apps.json") (data.compress ++ "\n")
