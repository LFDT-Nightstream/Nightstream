import tests.Whiteout.Gate

open Whiteout ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open Whiteout.Completion
open ProtogaLattice.Exec.Circuit
attribute [local instance] fact_nonSquare_v1

private def alter {n width : Nat} [NeZero n] [NeZero width]
    (x : Whiteout.Opening.Sumcheck n width) : Whiteout.Opening.Sumcheck n width :=
  {x with rounds := fun i j => if i = 0 ∧ j = 0 then x.rounds i j + 1 else x.rounds i j}

private def terminal {n width : Nat} (x : Whiteout.Opening.Sumcheck n width) :
    Whiteout.Opening.Sumcheck n width :=
  {x with terminal := fun i => if i = 0 then x.terminal i + 1 else x.terminal i}

private def controls (p : Whiteout.Opening.Payload) (c : Challenges) : IO Unit := do
  let q := p.completion
  for edited in [{q with product := alter q.product}, {q with fused := alter q.fused},
      {q with product := terminal q.product}, {q with fused := terminal q.fused}] do
    if check {p with completion := edited} c then throw <| IO.userError "accepted altered sumcheck"
  for edited in [{c with bEta := c.bEta + 1}, {c with linearAux := c.linearAux + 1},
      {c with projectionAt := c.projectionAt + 1}] do
    if check p edited then throw <| IO.userError "accepted altered weights"

def main (args : List String) : IO Unit := do
  let dir :: paths := args | throw <| IO.userError "missing records"
  if paths.isEmpty then throw <| IO.userError "missing samples"
  for path in paths do
    let raw ← IO.FS.readBinFile path
    let some f := Envelope.readOuter raw.toList | throw <| IO.userError "outer"
    let some (_, p) := Whiteout.Opening.parse f | throw <| IO.userError "opening"
    let some file := (System.FilePath.mk path).fileName | throw <| IO.userError "filename"
    let record ← IO.FS.readBinFile (System.FilePath.mk dir / file)
    let some x := (fixed (element.vector 241)).exact record.toList
      | throw <| IO.userError "challenge record"
    let c := capture x
    let checks := [(productClaim p c, x 5), (fusedInput p c, x 236), (zPad c, x 237),
      (auxPad c, x 238), (auxEq c, x 239), (fusedClaim p c, x 240)]
    for ((v, expected), i) in checks.zipIdx do
      unless v = expected do
        throw <| IO.userError s!"mismatch {i}: {v.re.val}/{v.im.val} vs {expected.re.val}/{expected.im.val}"
    unless check p c do throw <| IO.userError "terminal check"
    controls p c
    IO.println s!"{file} product and fused verified, seven controls rejected"
