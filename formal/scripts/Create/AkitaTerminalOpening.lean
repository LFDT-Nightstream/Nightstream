import scripts.Create.AkitaTranscript
import scripts.Create.AkitaMatrix

namespace CreateHistory.Akita

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane Native Prover

-- AkitaTerminalCheck.packPsi at degree two, extended to the 128-coefficient level.
def project (d : Nat) (witness : ByteArray) : ByteArray := Id.run do
  let n := d / 4
  let mut out := ByteArray.emptyWithCapacity witness.size
  for block in [:witness.size/d] do
    let j := block*d
    for i in [:n] do out := out.push witness[j+2*i]!
    for i in [:n] do out := out.push (witness[j+2*i+1]! + witness[j+2*n+2*i+1]!)
    for i in [:n] do out := out.push witness[j+2*n+2*i]!
    for i in [:n] do out := out.push (witness[j+2*n+2*i+1]! - witness[j+2*i+1]!)
  return out

def commitProjected (level : Nat) (witness : ByteArray) : IO Committed := do
  let d := (witnessShape level).d
  unless 3 ≤ level ∧ level ≤ 7 ∧ witness.size % d = 0 do
    throw (IO.userError "invalid Akita projected witness")
  commitWitness level (project d witness)

structure Opening where
  rho : Table
  scale : E
  target : E

private def columns (packed weights : Table) : E × E := Id.run do
  let mut a := 0
  let mut b := 0
  for i in [:packed.size] do
    a := a + weights[i]!.scale packed[i]!.re
    b := b + weights[i]!.scale packed[i]!.im
  return (a,b)

private def productRound (a b : Table) : E × E := Id.run do
  let mut c := (0 : E)
  let mut q := (0 : E)
  for j in [:a.size:2] do
    let x := a[j]!
    let y := b[j]!
    c := c + x*y
    q := q + (entry a (j+1)-x)*(b[j+1]!-y)
  return (c,q)

-- AkitaRecursiveExtension.readAt, including the inactive coordinate before the position bits.
def reduceOpening (d : Nat) (witness : ByteArray) (point : Table) (claim : E) : Write Opening := do
  unless d ≤ witness.size ∧ witness.size ≤ 2^point.size ∧ witness.size % d = 0 do
    throw (IO.userError "invalid Akita opening dimensions")
  let tail := point.extract 1 point.size
  let eqs := equality tail (2^tail.size)
  let mut packed : Table := arrayOf (witness.size/2) fun i =>
    ⟨decode witness[2*i]!,decode witness[2*i+1]!⟩
  let (a,b) := columns packed eqs
  unless a + point[0]!*(b-a) == claim do throw (IO.userError "Akita extension opening mismatch")
  absorbE claim
  emitE a
  emitE b
  let eta ← drawOne .extension
  let mut factors := eqs.map fun x => (1-eta).scale x.re + eta.scale x.im
  let mut target := (1-eta) * (⟨a.re,b.re⟩ : E) + eta * (⟨a.im,b.im⟩ : E)
  absorbE target
  let mut rho := #[]
  for i in [:tail.size] do
    let (c,q) := productRound packed factors
    emitE c
    emitE q
    let r ← drawOne (.sumcheck .extension 0 i)
    target := c + r*(target-c-c-q+r*q)
    packed := bind packed r
    factors := bind factors r
    rho := rho.push r
  unless packed[0]! * factors[0]! == target do throw (IO.userError "Akita extension reduction mismatch")
  emitE target
  let low := d.log2 - 1
  for i in [:rho.size] do
    if i == low then absorbE 0
    absorbE rho[i]!
  return ⟨rho, factors[0]!, target⟩

end CreateHistory.Akita
