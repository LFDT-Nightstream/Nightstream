import W22AuthorizedHash

/-! # Native start and end digest allocations for the registered create -/

namespace ProtogaLattice.Tests.AuthorizedHash

open Akita.Automatic.Authorized Exec.Memory.Joint

def aligned (p : NativeRows.HashPlan) (row column boxes : ℕ) : Bool :=
  p.scratch.size == boxes && p.rows.size == boxes + 4 &&
  (Array.range boxes).all (fun i => decide (p.scratch[i]? = some (.var (column + i)))) &&
  (Array.range (boxes + 4)).all fun i => decide (p.rows[i]? = some [(row + i, 1)])

def boundaries (s : Shape) (startRow startCol endRow endCol boxes : ℕ) : Bool :=
  match hashes s with
  | #[first, last] => aligned first startRow startCol boxes && aligned last endRow endCol boxes
  | _ => false

#guard boundaries wasm 4096 897345 1129854 912410 2400
#guard boundaries interleaver 131072 468733 554994 533162 51750

end ProtogaLattice.Tests.AuthorizedHash
