import scripts.Create.Joint

open ProtogaLattice.Exec Circuit Memory
open CreateHistory JointCircuit

namespace Counter

private def counter (l : Layout) : Fragment :=
  let one : Linear := .ofConst 1
  let start (i : ℕ) := 9 + 32 * l.ram + i * l.slotWidth
  let flag (i k : ℕ) : Linear := .var (start i + k)
  let active (i : ℕ) := flag i 0
  let store (i : ℕ) := flag i 1
  let ram (i : ℕ) := flag i 2
  let bits (col width : ℕ) : Linear :=
    ⟨0, (List.range width).map fun k => (col + k, natWord (2^k))⟩
  let addr (i : ℕ) := bits (start i + 3) l.addressWidth
  let read (i : ℕ) := bits (start i + 3 + l.addressWidth) 32
  let write (i : ℕ) := bits (start i + 3 + l.addressWidth + 32) 32
  let state (i : ℕ) : Linear := .var (l.stateCol + i)
  ⟨#[.output (active 0) one, .output (active 1) one, .output (active 3) one,
     .output (active 4) one, .output (active 2) 0, .output (ram 0) 0,
     .output (addr 0) (state 0), .output (store 1) one, .output (addr 1) (read 0),
     .output (write 1) (read 1 + one), .output (ram 3) one, .output (store 3) 0,
     .output (ram 4) one, .output (store 4) 0, .output (addr 3) (read 0),
     .output (addr 4 + read 0) one],
   #[one - state 0, state 1 + read 3 + read 4]⟩

private def compare (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom) : IO Registration := do
  let a ← IO.ofExcept (register l app rom)
  let b ← IO.ofExcept (registerTemplate l app rom)
  let cells (r : Registration) := r.cells.map fun m => m.map fun c => (c.row, c.col, c.value)
  unless cells a == cells b && a.spans == b.spans && a.defines == b.defines &&
      a.inputs == b.inputs do throw (IO.userError "specialized registration differs from reference")
  return a

def checkImage (mode : Transition) (rows cols cells extra : ℕ) : IO Unit := do
  let l : Layout := ⟨mode, 2, 1, 1, 0, 0, 0⟩
  let build (x y : ℕ) := compare l ⟨#[], #[]⟩ ⟨#[x,y], rfl⟩
  let zero ← build 0 0
  let one ← build 1 0
  let maxWord ← build (2^32-1) (2^32-1)
  let count (r : Registration) := r.cells.foldl (fun n m => n + m.size) 0
  unless zero.defines.size == rows && zero.spans.size + 9 == cols && count zero == cells &&
      one.defines == zero.defines && one.spans == zero.spans && count one == cells + 1 &&
      maxWord.defines == zero.defines && maxWord.spans == zero.spans do
    throw (IO.userError "ROM specialization changed the wrong dimensions")
  for a in zero.cells, b in one.cells, j in [:4] do
    let positions (m : Array Cell) := m.map fun c => (c.row, c.col)
    let added (c : Cell) := j == 0 && c.row == extra && c.col == 0
    unless positions a == positions (b.filter fun c => !added c) &&
        (j != 0 || b.any (fun c => added c && c.value == 1)) do
      throw (IO.userError "incorrect sparse cell after changing a zero ROM word")
  if let .ok _ := register l ⟨#[], #[]⟩ ⟨#[2^32, 0], rfl⟩ then
    throw (IO.userError "accepted oversized ROM word")

def registration (mode : Transition) (size : ℕ) : IO Registration := do
  let l : Layout := ⟨mode, size, 2, 5, 2, 0, 0⟩
  let rom := Vector.ofFn fun i : Fin l.rom => if i.val == 0 then 1 else 0
  compare l (counter l) rom

def roots (name : String) : IO (Array (Array ℕ)) := do
  let raw ← IO.FS.readFile s!"../vectors/{name}.json"
  let xs : Array (Array ℕ) ← IO.ofExcept (Lean.Json.parse raw >>= Lean.fromJson?)
  unless xs.size == 65 do throw (IO.userError s!"expected 65 {name} boundaries")
  return xs

end Counter
