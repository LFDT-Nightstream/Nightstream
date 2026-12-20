import W22AuthorizedLayout
import W22NativeRows

set_option autoImplicit false

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Exec.Memory.Joint

/-- Initial and final boundary checks in `Layout.bundle` order. Both use the compact
columns of the enclosing plan. Each permutation allocates one native column per S-box. -/
def hashes (s : Shape) : Array NativeRows.HashPlan :=
  let g := s.geometry
  let words := 5 + 4 + g.ramSize + s.width
  let params := Poseidon2.v1
  let rate := Memory.Poseidon2.rate
  let chunks := (words + rate - 1) / rate
  let boxes := chunks * (params.fullRounds * params.width + params.partialRounds)
  let switches := prunedCount g.bOps g.romSize (g.cells + g.bOps)
  let first := 9 + s.bits + s.width + s.inputs + switches
  let plan := fun (row column : ℕ) => NativeRows.HashPlan.mk
    ((Array.range boxes).map fun i => .var (column + i))
    ((Array.range (boxes + 4)).map fun i => [(row + i, 1)])
  #[plan (32 * g.ramSize) first, plan (s.rows - (boxes + 4)) (9 + s.own - boxes)]

end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.hashes
