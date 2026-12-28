import scripts.Create.AkitaWitness

namespace CreateHistory.Akita

open Prover
open ProtogaLattice.Exec Native IVC.Lane.AkitaRecursiveGroups

private def powers (x : E) (n : Nat) : Table := Id.run do
  let mut term := (1:E)
  let mut xs := Array.emptyWithCapacity n
  for _ in [:n] do
    xs := xs.push term
    term := term * x
  return xs

private def sparse (p : Table) (s : Support) (stride : Nat) : E := Id.run do
  let mut x := (0:E)
  for (i,c) in s do
    let w := p[i*stride]!
    let w := if c.natAbs == 2 then w+w else w
    x := if c < 0 then x-w else x+w
  return x

private def basis (i : Nat) : E := if i == 0 then 1 else ⟨0,1⟩

private def columns (p : Table) (d n : Nat) : Table := arrayOf n fun i => Id.run do
  let mut sum := (0:E)
  for j in [:d] do sum := sum + p[j]!.scale setupTable[d*i+j]!
  return sum

structure Linear where
  powers : Table
  digit : Table
  tau : Table
  dCols : Table
  first : Nat
  scalar : Nat
  target : E

def linear (r : Relation) (alpha : E) (tau1 : Table) : Linear := Id.run do
  let tau := equality tau1 (2^tau1.size)
  let p := powers alpha 2049
  let groups := r.groups.size
  let d := r.payload.ordinary.image.size
  let first := r.groups.foldl (fun i f =>
    i+1+f.input.layout.shape.rank+f.input.layout.shape.slices) 1
  let scalar := first + 2*(groups+1)
  let mut target := (0:E)
  for i in [:groups] do target := target + r.coefficients[i]! * r.groups[i]!.input.value
  target := target*tau[scalar]!
  for (xs,i) in r.images.zipIdx do
    let mut y := (0:E)
    for j in [:xs.size] do y := y + p[j]!.scale xs[j]!
    target := target + tau[first+groups+1+i]! * y
  let eSize := r.groups.foldl (fun n g => n+g.input.e.size) 0
  let g := r.groups[0]!.input.layout
  let radix := base (1 <<< g.shape.width.toUInt64)
  return ⟨p,powers radix g.digits,tau,columns p d (eSize/d),first,scalar,target⟩

/-- Each aligned 32-word slice evaluates a power sequence plus an optional packing
factor. The binary flag selects the two compression digit intervals. -/
structure Slice where
  power : E
  multiplier : E := 0
  factor : Table := #[]
  binary : Bool := false
  deriving Inhabited

abbrev Slices := Array Slice

private def place (xs : Slices) (p : Table) (n : Nat) (scale : E) (binary := false) : Slices := Id.run do
  let mut a := xs
  for i in [:n/32] do a := a.push {power := scale*p[32*i]!,binary}
  return a

private def zWeights (x : Linear) (f : PackedFold) (row : Nat) (xs : Slices) : Slices := Id.run do
  let g := f.input.layout
  let s := g.shape
  let cols := columns x.powers s.d (s.cols*s.rank)
  let eq := f.input.weights
  let low := arrayOf 32 fun k => eq.low[k%g.stride]! * x.powers[k/g.stride]!
  let radix := powers (base ((2^g.sourceBits : Nat).toUInt64)) g.depth
  let mut out := xs
  for i in [:s.cols] do
    let mut a := (0:E)
    for r in [:s.rank] do
      a := a - x.tau[row+1+r]! * cols[r*s.cols+i]!
    let b := 0 - x.tau[row]! * eq.pos[i/g.depth]! * radix[i%g.depth]!
    for digit in [:g.foldDepth] do
      let q := x.digit[digit]!
      let av := a*q
      let bv := b*q
      for k in [:s.d/32] do
        out := out.push ⟨av*x.powers[32*k]!,bv*x.powers[32*k/g.stride]!,low,false⟩
  return out

private def eWeights (x : Linear) (f : PackedFold) (coefficient : E) (row offset : Nat)
    (xs : Slices) : Slices := Id.run do
  let g := f.input.layout
  let d := g.openingD
  let eq := f.input.weights
  let factor := arrayOf (g.subring/32) fun i => eq.tail.extract (32*i) (32*i+32)
  let mut out := xs
  for block in [:g.shape.blocks] do
    let consistency := x.tau[row]! * sparse x.powers f.supports[block]! 1
    let direct := x.tau[x.scalar]! * coefficient * eq.block[block]!
    for sub in [:2*g.subring/d] do
      for h in [:g.digits] do
        let i := offset + (block*(2*g.subring/d)+sub)*g.digits+h
        let ordinary := x.tau[x.first-1]! * x.dCols[i]!
        for k in [:d/32] do
          let j := d*sub+32*k
          let t := j%g.subring
          let q := basis (j/g.subring) * x.digit[h]!
          let a := ordinary*x.powers[32*k]! + consistency*q*x.powers[t]!
          out := out.push ⟨a,direct*q,factor[t/32]!,false⟩
  return out

private def tWeights (x : Linear) (f : PackedFold) (row : Nat) (xs : Slices) : Slices := Id.run do
  let g := f.input.layout
  let s := g.shape
  let blockWidth := s.rank*(s.d/s.outerD)*g.digits
  let cols := columns x.powers s.outerD (blockWidth*((s.blocks+s.slices-1)/s.slices))
  let mut out := xs
  for slice in [:s.slices] do
    let first := s.blocks*slice/s.slices
    let last := s.blocks*(slice+1)/s.slices
    let outer := x.tau[row+1+s.rank+slice]!
    let mut i := 0
    for b in [first:last] do
      let c := sparse x.powers f.supports[b]! g.stride
      for r in [:s.rank] do
        let inner := c*x.tau[row+1+r]!
        for j in [:s.d/s.outerD] do
          let scale := inner*x.powers[j*s.outerD]!
          for h in [:g.digits] do
            let v := outer * cols[i]! + scale * x.digit[h]!
            out := place out x.powers s.outerD v
            i := i+1
  return out

private def quotientWeights (x : Linear) (d row : Nat) (xs : Slices) (planes := 1) : Slices := Id.run do
  let mut out := xs
  let scale := (0 - x.tau[row]!) * (x.powers[d]! + 1)
  for h in x.digit do
    for j in [:planes] do out := place out x.powers d (scale*h*basis j)
  return out

private def compressionWeights (x : Linear) (r : Relation) (xs : Slices) : Slices := Id.run do
  let mut out := xs
  let rows := r.compression
  let bits := powers (base 2) 64
  for stage in [:2] do
    let d := if stage == 0 then 64 else 32
    let first := x.first+stage*rows.size
    let cols := columns x.powers d (65536/d)
    let mut parent := 0
    for i in [:rows.size] do
      let (width,count,previous) := Id.run do
        if stage == 1 then return (64,1,x.first+i)
        if i == r.groups.size then return (r.payload.ordinary.image.size,1,x.first-1)
        let s := r.groups[i]!.input.layout.shape
        return (s.outerD,s.slices,parent+1+s.rank)
      let mut column := 0
      for bit in bits do
        for j in [:count] do
          for k in [:width/d] do
            let value := x.tau[first+i]! * cols[column]! - x.tau[previous+j]! * bit * x.powers[k*d]!
            out := place out x.powers d value true
            column := column+1
      parent := previous+count
    for i in [:rows.size] do out := quotientWeights x d (first+i) out
  return out

def slices (x : Linear) (r : Relation) (size : Nat) : Slices := Id.run do
  let mut row := 0
  let mut offset := 0
  let mut out := Array.emptyWithCapacity (size/32)
  for (f,i) in r.groups.zipIdx do
    let g := f.input.layout
    out := zWeights x f row out
    out := eWeights x f r.coefficients[i]! row offset out
    out := tWeights x f row out
    offset := offset + f.input.e.size/g.openingD
    row := row + 1 + g.shape.rank + g.shape.slices
  row := 0
  for f in r.groups do
    let g := f.input.layout
    let s := g.shape
    out := quotientWeights x g.subring row out 2
    for j in [:s.rank] do out := quotientWeights x s.d (row+1+j) out
    for j in [:s.slices] do out := quotientWeights x s.outerD (row+1+s.rank+j) out
    row := row+1+s.rank+s.slices
  out := quotientWeights x r.payload.ordinary.image.size row out
  out := compressionWeights x r out
  while out.size < size/32 do out := out.push {power := 0}
  return out

end CreateHistory.Akita
