import scripts.Create.AkitaTranscript

namespace CreateHistory.Akita

open Prover ProtogaLattice.Exec.Native

private def rotated (tau : Table) (bits : Nat) : Table :=
  tau.extract (tau.size-bits) tau.size ++ tau.extract 0 (tau.size-bits)

private def evaluate (p : Table) (x : E) := p.foldr (fun c y => c + y*x) 0

-- AkitaFactored.advance recovers the omitted constant from the normalized claim.
private def factored (stage i : Nat) (claim tau : E) (message : Table) : Write (E × E) := do
  for c in message do emitE c
  let x ← drawOne (.sumcheck .stageOne stage i)
  let c := claim - tau * message.foldl (· + ·) 0
  return (x, c + x * evaluate message x)

private def digitImage (byte : UInt8) : UInt64 :=
  let k := (min byte (255-byte)).toUInt64
  k*(k+1)

private def images : Table := arrayOf 256 fun i => base (digitImage i.toUInt8)

private structure Message where
  c1 : E
  c2 : E
  c3 : E
  c4 : E

private def Message.zero : Message := ⟨0,0,0,0⟩

@[inline] private def Message.addScaled (sum p : Message) (w : E) : Message :=
  ⟨sum.c1+w*p.c1, sum.c2+w*p.c2, sum.c3+w*p.c3, sum.c4+w*p.c4⟩

-- AkitaDigitRange.leaf at a + dX, omitting the constant term.
@[inline] private def leafMessage (a d : E) : Message :=
  let d2 := d*d
  let c1 := ((a.scale 4 - base 60)*a + base 216)*a - base 144
  let c2 := (a.scale 6 - base 60)*a + base 108
  ⟨d*c1, d2*c2, d2*d*(a.scale 4 - base 20), d2*d2⟩

private def leafBlock (values low : Table) : Message := Id.run do
  let mut sum := Message.zero
  for i in [:values.size:2] do
    let a := values[i]!
    let b := entry values (i+1)
    if a != b then sum := sum.addScaled (leafMessage a (b-a)) low[i/2]!
  return sum

private def imageBlocks (witness : ByteArray) : Array Table :=
  let size := 2^22
  let jobs := arrayOf ((witness.size+size-1)/size) fun j => Task.spawn fun _ =>
    arrayOf (min size (witness.size - j*size)) fun i => images[witness[j*size+i]!.toNat]!
  jobs.map (·.get)

private def combineLeaves (count pairs : Nat) (tau : Table) (block : Nat → Table → Message) : Table := Id.run do
  let split := if count == 1 then tau.size else pairs.log2
  let low := equality (tau.extract 0 split) pairs
  let high := equality (tau.extract split tau.size) count
  let jobs := arrayOf count fun j => Task.spawn fun _ => block j low
  let mut sum := Message.zero
  for job in jobs, w in high do sum := sum.addScaled job.get w
  return #[sum.c1,sum.c2,sum.c3,sum.c4]

private def digitPairs (witness : ByteArray) (start size : Nat) : Option ByteArray := Id.run do
  let mut out := ByteArray.emptyWithCapacity (size/2)
  for i in [start:start+size:2] do
    let a := witness[i]!
    let b := witness[i+1]!
    let a := min a (255-a)
    let b := min b (255-b)
    if a >= 4 || b >= 4 then return none
    out := out.push (a+4*b)
  return some out

private def pairBytes (xs : ByteArray) : ByteArray := Id.run do
  let mut out := ByteArray.emptyWithCapacity (xs.size/2)
  for i in [:xs.size:2] do out := out.push (xs[i]! + 16*xs[i+1]!)
  return out

@[inline] private def bytePair (xs : ByteArray) (i : Nat) : Nat :=
  xs[2*i]!.toNat + 256*xs[2*i+1]!.toNat

private def leafPairs (values : Table) (xs : ByteArray) (low : Table) : Message := Id.run do
  let mut weights := Array.replicate (values.size^2) (0:E)
  let n := if values.size == 256 then xs.size/2 else xs.size
  for i in [:n] do
    let j := if values.size == 256 then bytePair xs i else xs[i]!.toNat
    weights := weights.modify j (· + low[i]!)
  let mut sum := Message.zero
  for j in [:weights.size] do
    let a := values[j%values.size]!
    let b := values[j/values.size]!
    if a != b then sum := sum.addScaled (leafMessage a (b-a)) weights[j]!
  return sum

private def pairValues (values : Table) (x : E) : Table :=
  arrayOf (values.size^2) fun i =>
    let a := values[i%values.size]!
    let b := values[i/values.size]!
    if a == b then a else a + x * (b-a)

private def indexedRounds (witness : ByteArray) (tau : Table) :
    Write (Array Table × Table × E) := do
  let size := 2^22
  let chunks := (witness.size+size-1)/size
  let jobs := arrayOf chunks fun j => Task.spawn fun _ =>
    digitPairs witness (j*size) (min size (witness.size-j*size))
  let some pairs := (jobs.map (·.get)).mapM id | return (imageBlocks witness, #[], 0)
  let mut point := #[]
  let mut claim := (0:E)
  let mut values := images.extract 0 4
  let mut indices := pairs
  for i in [:3] do
    let message := combineLeaves indices.size (min size witness.size / 2^(i+1)) (tau.extract (i+1) tau.size)
      fun j low => leafPairs values indices[j]! low
    let (x,next) ← factored 0 i claim tau[i]! message
    point := point.push x
    claim := next
    values := pairValues values x
    if i == 0 then indices := (indices.map fun a => Task.spawn fun _ => pairBytes a).map (·.get)
  let jobs := indices.map fun a => Task.spawn fun _ =>
    arrayOf (a.size/2) fun i => values[bytePair a i]!
  return (jobs.map (·.get), point, claim)

private def stageOneFor (tailBits : Nat) (witness : ByteArray) (tau0 : Table) : Write (Table × E) := do
  unless witness.size > 0 && witness.size ≤ 2^tau0.size do
    throw (IO.userError "bad base-eight range domain")
  let tau := rotated tau0 tailBits
  absorbE 0
  let (initial, prefixPoint, startClaim) ← if witness.size >= 2^20 && witness.size % 8 == 0 then
    indexedRounds witness tau
  else pure (imageBlocks witness, #[], 0)
  let mut blocks := initial
  let mut point := prefixPoint
  let mut claim := startClaim
  for i in [point.size:tau.size] do
    let message := combineLeaves blocks.size ((blocks[0]!.size+1)/2) (tau.extract (i+1) tau.size)
      fun j low => leafBlock blocks[j]! low
    let (x, next) ← factored 0 i claim tau[i]! message
    point := point.push x
    claim := next
    blocks := (blocks.map fun b => Task.spawn fun _ => Prover.bind b x).map (·.get)
    if blocks.size > 1 && blocks[0]!.size ≤ 2^14 then blocks := #[blocks.flatten]
  let image := (blocks[0]!)[0]!
  unless claim == image*(image-base 2)*(image-base 6)*(image-base 12) do
    throw (IO.userError "base-eight range claim mismatch")
  emitE image
  return (point, image)

/-- The base-eight stages consume signed digit bytes, with the ring coordinate varying first.
The input omits zero padding. The result is the opening point and the image at that point. -/
def stageOne (level : Nat) (witness : ByteArray) (tau0 : Table) : Write (Table × E) := do
  unless level < 3 do throw (IO.userError "bad base-eight range domain")
  stageOneFor #[7,8,6][level]! witness tau0

private def linearProduct (p : Table) (a d : E) : Table :=
  arrayOf (p.size+1) fun i => a * entry p i + (if i == 0 then 0 else d * p[i-1]!)

private def addPolynomial (p q : Table) (weight : E) : Table := Id.run do
  let mut out := p
  for x in q, i in [:q.size] do out := out.modify i (· + weight*x)
  return out

private def quartet (j : Nat) : Table := Id.run do
  let mut p : Table := #[1]
  for k in [4*j:4*j+4] do
    p := linearProduct p (0 - base (k*(k+1)).toUInt64) 1
  return p

private def productRound (children : Array Table) (arity : Nat) (gamma : E) (weights : Table) :
    Table := Id.run do
  let mut result := Array.replicate (arity+1) (0 : E)
  let mut power := (1 : E)
  for group in [:children.size/arity] do
    let start := group*arity
    for i in [:weights.size] do
      let mut p : Table := #[1]
      for k in [start:start+arity] do
        let col := children[k]!
        let a := col[2*i]!
        p := linearProduct p a (col[2*i+1]! - a)
      result := addPolynomial result p (power * weights[i]!)
    power := power * gamma
  return result.extract 1 result.size

private structure Layer where
  point : Table
  claim : E
  gamma : E

private def productLayer (stage arity : Nat) (layer : Layer) (children : Array Table) : Write Layer := do
  let mut cols := children
  let mut claim := layer.claim
  let mut point := #[]
  absorbE claim
  for i in [:layer.point.size] do
    let rest := layer.point.extract (i+1) layer.point.size
    let message := productRound cols arity layer.gamma (equality rest (2^rest.size))
    let (x, next) ← factored stage i claim layer.point[i]! message
    point := point.push x
    claim := next
    cols := cols.map (Prover.bind · x)
  let values := cols.map (·[0]!)
  let products := arrayOf (values.size/arity) fun i =>
    (values.extract (arity*i) (arity*(i+1))).foldl (· * ·) 1
  unless claim == evaluate products layer.gamma do throw (IO.userError "range product mismatch")
  for value in values do emitE value
  let gamma ← drawOne (.interstage stage)
  return ⟨point, evaluate values gamma, gamma⟩

private def quarticLayer (tau image : Table) (quartets : Array Table) : Write Layer := do
  let leaves := quartets.map fun p => image.map (evaluate p ·)
  let start : Layer := ⟨tau, 0, 0⟩
  if leaves.size == 4 then return ← productLayer 0 4 start leaves
  let halves := arrayOf 2 fun j => arrayOf image.size fun i =>
    (leaves[4*j]!)[i]! * (leaves[4*j+1]!)[i]! * (leaves[4*j+2]!)[i]! * (leaves[4*j+3]!)[i]!
  let upper ← productLayer 0 2 start halves
  productLayer 1 4 upper leaves

private def compose (p : Table) (a d : E) : Table :=
  p.foldr (fun c q => (linearProduct q a d).modify 0 (· + c)) #[]

private def productRange (tailBits width : Nat) (witness : ByteArray) (tau0 : Table) :
    Write (Table × E) := do
  unless (width == 4 || width == 5) && witness.size ≤ 2^tau0.size do
    throw (IO.userError "invalid packed range profile")
  let tau := rotated tau0 tailBits
  let mut image := arrayOf (2^tau.size) fun i =>
    if h : i < witness.size then images[witness[i].toNat]! else 0
  let quartets := arrayOf (2^(width-3)) quartet
  let leaves := quartets.map fun p => image.map (evaluate p ·)
  let layer ← productLayer 0 leaves.size ⟨tau,0,0⟩ leaves
  let poly := quartets.foldr (fun q acc => addPolynomial q acc layer.gamma) (Array.replicate 5 0)
  let mut point := #[]
  let mut claim := layer.claim
  absorbE claim
  for i in [:tau.size] do
    let rest := layer.point.extract (i+1) tau.size
    let weights := equality rest (2^rest.size)
    let mut coeffs := Array.replicate 5 (0 : E)
    for j in [:weights.size] do
      let a := image[2*j]!
      let b := image[2*j+1]!
      if a != b then coeffs := addPolynomial coeffs (compose poly a (b-a)) weights[j]!
    let (x,next) ← factored 1 i claim layer.point[i]! (coeffs.extract 1 5)
    point := point.push x
    claim := next
    image := Prover.bind image x
  unless claim == evaluate poly image[0]! do throw (IO.userError "packed range claim mismatch")
  emitE image[0]!
  return (point,image[0]!)

private def fusedRound (p image z weights : Table) (tau factor merge : E) : Table := Id.run do
  let mut range := Array.replicate 5 (0 : E)
  let mut norm := Array.replicate 3 (0 : E)
  for i in [:weights.size] do
    let a := image[2*i]!
    let d := image[2*i+1]! - a
    range := addPolynomial range (compose p a d) weights[i]!
    let u := z[2*i]!
    let v := z[2*i+1]! - u
    norm := addPolynomial norm #[u*u, (u+u)*v, v*v] 1
  let product := linearProduct range (factor * (1-tau)) (factor * (tau+tau-1))
  return addPolynomial product norm merge

-- AkitaV29MiddleCubic.thirdCap and fourth, AkitaFifthCubic.normCap,
-- AkitaTerminalPhysicalRange.normCap at (28,29).
def physicalCap (level : Nat) : Nat :=
  #[599063652,3010495410,1598144197,3050574770][level-3]!

private def physicalFor (level cap : Nat) (witness : ByteArray) (tau0 : Table) (z : Array UInt64) :
    Write (Table × E × E × E) := do
  let size := 2^tau0.size
  unless 3 ≤ level && level ≤ 6 && witness.size ≤ size && z.size ≤ size do
    throw (IO.userError "bad physical range domain")
  let mut norm := 0
  for value in z do
    let n := value.toNat
    unless n < P do throw (IO.userError "noncanonical physical response")
    norm := norm + (min n (P-n))^2
  unless norm ≤ cap do throw (IO.userError "physical response exceeds its squared norm bound")
  let tau := rotated tau0 (if level == 3 then 7 else 6)
  let mut image := arrayOf size fun i =>
    if h : i < witness.size then images[witness[i].toNat]! else 0
  let mut response := arrayOf size fun i => base (z[i]?.getD 0)
  let quartets := arrayOf (if level ≤ 4 then 4 else 8) quartet
  let leaf ← quarticLayer tau image quartets
  let p := quartets.foldr (fun q acc => addPolynomial q acc leaf.gamma) (Array.replicate 5 0)
  emitWords #[norm.toUInt64,0]
  let merge ← drawOne .norm
  let mut claim := leaf.claim + merge.scale norm.toUInt64
  let mut point := #[]
  let mut factor := (1 : E)
  absorbE claim
  for i in [:tau.size] do
    let rest := leaf.point.extract (i+1) tau.size
    let t := leaf.point[i]!
    let coeffs := fusedRound p image response (equality rest (2^rest.size)) t factor merge
    unless claim == coeffs[0]! + coeffs.foldl (· + ·) 0 do
      throw (IO.userError "fused range claim mismatch")
    for c in coeffs, j in [:6] do if j != 1 then emitE c
    let x ← drawOne (.sumcheck .physical 0 i)
    point := point.push x
    claim := evaluate coeffs x
    factor := factor * ((1-t)*(1-x) + t*x)
    image := Prover.bind image x
    response := Prover.bind response x
  let virtual := response[0]!
  unless claim == factor * evaluate p image[0]! + merge * virtual * virtual do
    throw (IO.userError "final physical range claim mismatch")
  emitE virtual
  emitE image[0]!
  return (point, image[0]!, virtual, ← drawOne .virtualBatch)

/-- Levels three through six combine the range check with the squared norm of z.
Both tables use the ring coordinate first. The last draw returned is the virtual batch weight. -/
def physical (level : Nat) (witness : ByteArray) (tau0 : Table) (z : Array UInt64) :
    Write (Table × E × E × E) := do
  unless 3 ≤ level && level ≤ 6 do throw (IO.userError "bad physical range domain")
  physicalFor level (physicalCap level) witness tau0 z

end CreateHistory.Akita
