import Batteries.Tactic.OpenPrivate
import scripts.Create.AkitaTerminal
import scripts.Create.AkitaCubic

namespace CreateHistory.Akita

open ProtogaLattice.Exec IVC.Lane Native Prover

private structure Payload where
  fields : Array UInt64
  first : Array UInt64
  sent : Array UInt64

private def commitmentPayload (input : Committed) : Payload :=
  let fields := input.outer.flatMap (·.image)
  if input.last.image.isEmpty then ⟨fields,#[],fields⟩
  else ⟨fields,input.first.image,input.last.image⟩

private def openingPayload (s : Shape) (e : ByteArray) : Payload :=
  let rank := min s.outerRank 2
  let fields := (matVec s.d (e.size/s.d) rank e).flatMap (·.image)
  if s.outerRank == 3 then ⟨fields,#[],fields⟩
  else
    let first := (compressionMap 64 fields).image
    ⟨fields,first,(compressionMap 32 first).image⟩

private structure Relation where
  s : Shape
  eval : Evaluation
  folded : Folded
  commitment : Payload
  opening : Payload
  witness : ByteArray

private def relation (level : Nat) (s : Shape) (fold : ByteArray → Write Folded)
    (witness : ByteArray) (input : Committed)
    (point : Table) (claim : E) : Write Relation := do
  let eval ← evaluation s witness point claim
  let commitment := commitmentPayload input
  let e := digitRows s.d s.width ((63+s.width)/s.width) eval.e
  let opening := openingPayload s e
  emitWords opening.sent
  let folded ← fold witness
  let z := digitRows s.d s.width folded.depth folded.z
  let t := outerDigits s input.inner
  let mut digits := z ++ e ++ t
  if level ≤ 4 then
    digits := digits ++ binaryRows commitment.fields ++ binaryRows opening.fields ++
      binaryRows commitment.first ++ binaryRows opening.first
  return ⟨s,eval,folded,commitment,opening,digits⟩

private def powers (x : E) (n : Nat) : Table := Id.run do
  let mut out := Array.emptyWithCapacity n
  let mut v : E := 1
  for _ in [:n] do
    out := out.push v
    v := v*x
  return out

-- AkitaRecursiveSecondCubic.Trace.residue applied to a coefficient column.
private def residue (alpha : E) (xs : Table) : Table := Id.run do
  let wrap := (powers alpha (xs.size+1)).back! + 1
  let mut v := xs.foldr (fun a acc => a+alpha*acc) 0
  let mut out := Array.emptyWithCapacity xs.size
  for i in [:xs.size] do
    out := out.push v
    v := alpha*v - wrap*xs[xs.size-1-i]!
  return out

private def setup (length : Nat) : Array UInt64 := Id.run do
  let mut matrix := Array.emptyWithCapacity length
  for page in [:(length+4095)/4096] do matrix := matrix ++ setupPage page
  return matrix

private def setupWeights (matrix : Array UInt64) (alpha : E) (rows : Table)
    (d cols start rank : Nat) : Table := Id.run do
  let mut out := Array.emptyWithCapacity (cols*d)
  for col in [:cols] do
    let coeff := arrayOf d fun j => Id.run do
      let mut sum := (0 : E)
      for r in [:rank] do sum := sum + rows[start+r]!.scale matrix[(r*cols+col)*d+j]!
      return sum
    out := out ++ residue alpha coeff
  return out

private def basisColumn (d : Nat) (weight : E) : Table :=
  arrayOf d fun i =>
    if i == 0 then base weight.re
    else if i == d/4 then base weight.im
    else if i == 3*d/4 then base (submod 0 weight.im)
    else 0

private def appendDigits (out row : Table) (depth width : Nat) : Table := Id.run do
  let mut result := out
  let mut factor : E := 1
  for _ in [:depth] do
    for x in row do result := result.push (factor*x)
    factor := factor.scale (1 <<< width.toUInt64)
  return result

private def supports (r : Relation) (alpha : E) : Array Table := r.folded.support.map fun xs => Id.run do
  let mut a := Array.replicate r.s.d (0 : E)
  for (j,c) in xs do
    let x := c.natAbs.toUInt64
    a := a.set! j (base (if c < 0 then submod 0 x else x))
  return residue alpha a

private def appendBinary (out : Table) (matrix : Array UInt64) (alpha : E) (rows : Table)
    (dest source d width count : Nat) : Table := Id.run do
  let size := width * count
  let maps := setupWeights matrix alpha rows d (64*size/d) dest 1
  let a := powers alpha width
  let mut result := out
  let mut factor := (1 : E)
  for bit in [:64] do
    for j in [:size] do
      let term := factor * rows[source+j/width]! * a[j%width]!
      result := result.push (maps[bit*size+j]! - term)
    factor := factor + factor
  return result

private def weightedFields (fields : Array UInt64) (alpha : E) (rows : Table) (start d : Nat) : E :=
  Id.run do
    let a := powers alpha d
    let mut sum := 0
    for i in [:fields.size] do
      sum := sum + rows[start+i/d]! * a[i%d]!.scale fields[i]!
    return sum

-- AkitaV29MiddleCubic.thirdOutput, fourthOutput and AkitaTerminalRawMatrix.Weights.
private def weights (r : Relation) (alpha : E) (tau point : Table) (eta : E) :
    Table × E × Nat := Id.run do
  let s := r.s
  let d := s.d
  let rows := equality tau (2^tau.size)
  let matrix := setup (d*s.cols*s.rank)
  let z := setupWeights matrix alpha rows d s.cols 1 s.rank
  let eqs := equality point (d*s.cols)
  let mut result := Array.emptyWithCapacity (2^point.size)
  for i in [:s.cols] do
    let pos := residue alpha (basisColumn d r.eval.positions[i]!)
    let column := arrayOf d fun k =>
      eta * eqs[i*d+k]! - z[i*d+k]! - rows[0]!*pos[k]!
    result := appendDigits result column r.folded.depth s.width
  let depth := (63+s.width)/s.width
  let eCols := s.blocks * depth
  let tRow := 1+s.rank
  let eRow := tRow+s.outerRank
  let next := eRow+min s.outerRank 2
  let compressed := !r.commitment.first.isEmpty
  let traceRow := if compressed then next+4 else next
  let trace := rows[traceRow]! * r.eval.opening.scale
  let shifts := supports r alpha
  let openWeights := setupWeights matrix alpha rows d eCols eRow (min s.outerRank 2)
  let tWeights := setupWeights matrix alpha rows d (s.rank*eCols) tRow s.outerRank
  for i in [:s.blocks] do
    let column := arrayOf d fun j => rows[0]! * (shifts[i]!)[j]! +
      trace * r.eval.blocks[i]! * r.eval.inner[j]!
    result := appendDigits result column depth s.width
  for i in [:s.blocks] do
    for j in [:s.rank] do
      result := appendDigits result ((shifts[i]!).map (rows[1+j]! * ·)) depth s.width
  let eStart := z.size*r.folded.depth
  for j in [:openWeights.size] do result := result.modify (eStart+j) (· + openWeights[j]!)
  for j in [:tWeights.size] do result := result.modify (eStart+openWeights.size+j) (· + tWeights[j]!)
  let binaryStart := result.size
  if compressed then
    result := appendBinary result matrix alpha rows next tRow 64 d s.outerRank
    result := appendBinary result matrix alpha rows (next+1) eRow 64 d (min s.outerRank 2)
    result := appendBinary result matrix alpha rows (next+2) next 32 64 1
    result := appendBinary result matrix alpha rows (next+3) (next+1) 32 64 1
  let ct := weightedFields r.commitment.sent alpha rows (if compressed then next+2 else tRow)
    (if compressed then 32 else d)
  let op := weightedFields r.opening.sent alpha rows (if compressed then next+3 else eRow)
    (if compressed then 32 else d)
  return (result,ct+op+rows[traceRow]!*r.eval.opening.target,binaryStart)

private def stageTwo (r : Relation) (alpha : E) (tau point : Table) (image virtual eta : E) :
    Write (Table × E) := do
  let binary ← if r.commitment.first.isEmpty then pure 0 else drawOne .compressionBinary
  let beta ← drawOne .stageTwoBatch
  let (linear,claim,start) := weights r alpha tau point eta
  unless linear.size == r.witness.size do throw (IO.userError "invalid Akita evaluation-trace layout")
  let n := 2^point.size
  let eqs := equality point n
  let quadratic := arrayOf n fun i =>
    if start ≤ i && i < linear.size then (beta+binary)*eqs[i]! else beta*eqs[i]!
  cubic r.witness (linear ++ Array.replicate (n-linear.size) 0) quadratic
    (claim + beta*image + eta*virtual)

open private physicalFor from scripts.Create.AkitaRange

open private productRange from scripts.Create.AkitaRange

private def reducedOpening (s : Shape) (fold : ByteArray → Write Folded)
    (w : ByteArray) (cm : Committed) (p : Table) (v : E) :
    Write (ByteArray × Committed × Table × E) := do
  let r ← relation 4 s fold w cm p v
  let current ← commitProjected 5 r.witness
  emitWords (commitmentPayload current).sent
  let alpha ← drawOne .alpha
  let tau0 ← draw .tau0 18
  let tau1 ← draw .tau1 4
  let (x,image) ← productRange s.d.log2 s.width r.witness tau0
  let (next,eval) ← stageTwo r alpha tau1 x image 0 0
  return (r.witness,current,next,eval)

private def tailFor (start : Nat) (shape : Nat → Shape) (cap : Nat → Nat)
    (fold : Nat → ByteArray → Write Folded)
    (witness : ByteArray) (input : Committed) (point : Table) (claim : E) : Write Unit := do
  let mut w := witness
  let mut current := input
  let mut p := point
  let mut value := claim
  let mut t := #[]
  for level in [start:7] do
    let r ← relation level (shape level) (fold level) w current p value
    w := r.witness
    if level == 6 then t ← commitTerminal w
    else
      current ← commitProjected (level+1) w
      emitWords (commitmentPayload current).sent
    let (alpha,tau0,tau1) ← switch level
    let (x,image,virtual,eta) ← physicalFor level (cap level) w tau0 r.folded.z
    let (next,eval) ← stageTwo r alpha tau1 x image virtual eta
    p := next
    value := eval
  terminal w t p value

def tail (witness : ByteArray) (input : Committed) (point : Table) (claim : E) : Write Unit :=
  tailFor 3 witnessShape physicalCap foldProjected witness input point claim

end CreateHistory.Akita
