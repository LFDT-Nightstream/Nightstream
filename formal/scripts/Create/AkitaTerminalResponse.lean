import scripts.Create.AkitaTerminalOpening
import scripts.Create.AkitaRange

namespace CreateHistory.Akita

open ProtogaLattice.Exec IVC.Lane AkitaRecursiveGroups Native Prover

structure Evaluation where
  opening : Opening
  e : Array UInt64
  positions : Table
  blocks : Table
  inner : Table

private def packRow (row : Table) : Array UInt64 :=
  let n := row.size / 2
  arrayOf (4*n) fun i =>
    let a := row[i%n]!
    let b := row[i%n+n]!
    match i/n with
    | 0 => a.re
    | 1 => addmod a.im b.im
    | 2 => b.re
    | _ => submod b.im a.im

private def innerWeights (xs : Table) : Table :=
  let n := xs.size / 2
  let half : E := ⟨0,9223372036854775779⟩
  arrayOf (4*n) fun i =>
    let a := xs[i%n]!
    let b := xs[i%n+n]!
    match i/n with
    | 0 => a
    | 1 => (a+b)*half
    | 2 => b
    | _ => (b-a)*half

private def blockEvaluation (s : Shape) (witness : ByteArray) (positions : Table)
    (block : Nat) : Array UInt64 := Id.run do
  let mut sums := Array.replicate (s.d/2) (0 : E)
  for j in [:s.cols] do
    let start := (block*s.cols+j)*s.d
    if start ≥ witness.size then break
    let factor := positions[j]!
    for k in [:s.d/2] do
      let x : E := ⟨decode witness[start+2*k]!, decode witness[start+2*k+1]!⟩
      sums := sums.modify k (· + x*factor)
  return packRow sums

-- AkitaTerminalCheck.prepare and traceEval split rho into inner, position and block bits.
def evaluation (s : Shape) (witness : ByteArray) (point : Table) (claim : E) : Write Evaluation := do
  let opening ← reduceOpening s.d witness point claim
  let rho := opening.rho
  let low := s.d.log2 - 1
  let high := low + s.cols.log2
  let inner := innerWeights (equality (rho.extract 0 low) (s.d/2))
  let positions := equality (rho.extract low high) s.cols
  let blocks := equality (rho.extract high rho.size) s.blocks
  let mut value := 0
  let mut e := #[]
  for i in [:s.blocks] do
    let row := blockEvaluation s witness positions i
    e := e ++ row
    for j in [:s.d] do value := value + blocks[i]! * inner[j]!.scale row[j]!
  unless value * opening.scale == opening.target do throw (IO.userError "Akita trace mismatch")
  return ⟨opening,e,positions,blocks,inner⟩

private def shiftedSum (s : Shape) (y : Array UInt64) (witness : ByteArray)
    (block shift : Nat) (coefficient : Int) : Array UInt64 := Id.run do
  let mut out := y
  let start := s.d*s.cols*block
  let limit := min (s.d*s.cols) (witness.size-start)
  let twice := coefficient.natAbs == 2
  for j in [:limit] do
    let c := witness[start+j]!
    if c == 0 then continue
    let x := decode c
    let value := if twice then addmod x x else x
    let wrap := j%s.d + shift ≥ s.d
    let k := if wrap then j + shift - s.d else j + shift
    if decide wrap == decide (coefficient < 0) then
      out := out.modify k (addmod · value)
    else out := out.modify k (submod · value)
  return out

private def foldedWords (s : Shape) (projected : ByteArray) (support : Array Support) :
    Array UInt64 := Id.run do
  let mut out := Array.replicate (s.d*s.cols) (0 : UInt64)
  for b in [:s.blocks] do
    for (j,c) in support[b]! do
      out := shiftedSum s out projected b j c
  return out

structure Folded where
  support : Array Support
  z : Array UInt64
  depth : Nat

private def within (s : Shape) (level depth : Nat) (cap : Option Nat) (z : Array UInt64) : Bool := Id.run do
  let radix := 2^s.width
  let sum := (radix^depth-1)/(radix-1)
  let lo := radix/2 * sum
  let hi := (radix/2-1) * sum
  let mut norm := 0
  for word in z do
    let x := word.toNat
    if level != 7 && x > hi && P - x > lo then return false
    norm := norm + (min x (P-x))^2
  return cap.all (norm ≤ ·)

private def foldProjectedFor (s : Shape) (groups : List Group) (level depth : Nat) (cap : Option Nat)
    (witness : ByteArray) : Write Folded := do
  let projected := project s.d witness
  let (draws,z) ← selectResponse groups fun groups => do
    let z := foldedWords s projected groups[0]!
    return if within s level depth cap z then some z else none
  return ⟨draws[0]!,z,depth⟩

def foldProjected (level : Nat) (witness : ByteArray) : Write Folded := do
  let s := witnessShape level
  let some levels := AkitaRecursiveFold.schedule (28,29) | throw (IO.userError "missing Akita groups")
  let some plan := levels[level-1]? | throw (IO.userError "invalid fold level")
  let cap := if level == 7 then AkitaTerminalCheck.normLimit else physicalCap level
  -- key30_v29.aks, row (28,29), num_digits_fold.
  let depth := if level == 4 then 3 else 2
  foldProjectedFor s plan.groups level depth cap witness

end CreateHistory.Akita
