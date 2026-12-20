import W22AuthorizedLayout
import W22NativeRows

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec.Memory Exec.Memory.Joint Exec.Memory.Joint.NativeRows

namespace Routing

private structure Wire where
  terms : ℕ := 1
  aliases : List ℕ := []
  deriving Inhabited

private structure Cursor where
  row : ℕ
  equations : Array Combination := #[]
  gates : Array (Option Factors) := #[]

private def Wire.factor (w : Wire) : Combination :=
  w.aliases.map fun i => (i, -1)

private def routeTermCap := 9

private def switch (a b : Wire) (rightLive : Bool) : StateM Cursor Wire := do
  let terms := a.terms + b.terms + 1
  let materialize := rightLive && terms > routeTermCap
  let row := (← get).row
  modify fun c => {
    row := row + if materialize then 2 else 1
    equations := c.equations.push [(row, 1)]
    gates := c.gates.push (some (a.factor, b.factor)) }
  let aliases := a.aliases ++ b.aliases
  if materialize then return { aliases := (row + 1) :: aliases }
  return ⟨terms, aliases⟩

private def network : ℕ → Array Wire → Array Bool → StateM Cursor (Array Wire)
  | 0, xs, _ => pure xs
  | fuel+1, xs, live => do
    let n := xs.size
    if n < 2 || !live.any id then return xs
    let mask := fun i => live[i]?.getD false
    let upper := (Array.range ((n+1)/2)).map (Waksman.child mask n 0)
    let lower := (Array.range (n/2)).map (Waksman.child mask n 1)
    let rightLive := lower.any id
    let mut top : Array Wire := Array.replicate (n/2) {}
    let mut bottom := #[]
    for j in [:n/2] do
      bottom := bottom.push (← switch xs[2*j]! xs[2*j+1]! rightLive)
    if n % 2 = 1 then top := top.push xs[n-1]!
    let a ← network fuel top upper
    let b ← network fuel bottom lower
    let mut out := #[]
    let pairs := (n-1)/2
    for j in [:pairs] do
      if mask (2*j) || mask (2*j+1) then
        let right ← switch a[j]! b[j]! (mask (2*j+1))
        out := (out.push {}).push right
      else
        out := (out.push a[j]!).push b[j]!
    out := out.push a[pairs]!
    if n % 2 = 0 then out := out.push b[pairs]!
    return out

private def build (n start count sourceRow : ℕ) : Array Combination × Array (Option Factors) := Id.run do
  let xs : Array Wire := (Array.range n).map fun i => { aliases := [sourceRow + i] }
  let live := (Array.range n).map (Waksman.outside start count)
  let (outputs, c) := (network n xs live).run { row := sourceRow + n }
  let mut equations := c.equations
  let mut row := c.row
  for w in keep start count outputs.toList do
    equations := equations.push ((row, -1) :: w.aliases.map fun i => (i, 1))
    row := row + 1
  return (equations, c.gates ++ Array.replicate (row - c.row) none)

end Routing

/-- The certificate for Joint.prunedRows starts at the first native source materialization.
The switch columns must follow the private application inputs in network order. -/
def routing (s : Shape) (sourceRow : ℕ) : Array Combination × Array (Option Factors) :=
  let g := s.geometry
  Routing.build (g.cells + g.bOps) g.bOps g.romSize sourceRow

end ProtogaLattice.Akita.Automatic.Authorized
