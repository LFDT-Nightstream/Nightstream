import scripts.Create.JointOrdered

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

def checkImage : IO Unit := do
  let l : Layout := ⟨.committedBoundary, 2, 1, 1, 0, 0, 0⟩
  let build (x y : ℕ) := registerOrdered l ⟨#[], #[]⟩ ⟨#[x,y], rfl⟩
  let zero ← IO.ofExcept (build 0 0)
  let one ← IO.ofExcept (build 1 0)
  let maxWord ← IO.ofExcept (build (2^32-1) (2^32-1))
  let cells (r : Registration) := r.cells.foldl (fun n m => n + m.size) 0
  unless zero.defines.size == 1675 && zero.spans.size + 9 == 1672 && cells zero == 35833 &&
      one.defines == zero.defines && one.spans == zero.spans && cells one == cells zero + 1 &&
      maxWord.defines == zero.defines && maxWord.spans == zero.spans do
    throw (IO.userError "ROM specialization changed the wrong dimensions")
  for a in zero.cells, b in one.cells, j in [:4] do
    let positions (m : Array Cell) := m.map fun c => (c.row, c.col)
    let added (c : Cell) := j == 0 && c.row == 591 && c.col == 0
    unless positions a == positions (b.filter fun c => !added c) &&
        (j != 0 || b.any (fun c => added c && c.value == 1)) do
      throw (IO.userError "incorrect sparse cell after changing a zero ROM word")
  if let .ok _ := build (2^32) 0 then
    throw (IO.userError "accepted oversized ROM word")

def registration (size : ℕ) : IO Registration := do
  let l : Layout := ⟨.committedBoundary, size, 2, 5, 2, 0, 0⟩
  let rom := Vector.ofFn fun i : Fin l.rom => if i.val == 0 then 1 else 0
  IO.ofExcept (registerOrdered l (counter l) rom)

end Counter
