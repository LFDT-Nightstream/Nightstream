import scripts.Create.AkitaCubic

namespace CreateHistory.Akita

open Prover
open ProtogaLattice.Exec Native IVC.Lane.AkitaRecursiveGroups

structure Layout where
  shape : Shape
  subring : Nat
  sourceBits : Nat
  depth : Nat
  foldDepth : Nat
  deriving Inhabited

def Layout.stride (g : Layout) := g.shape.d/g.subring
def Layout.positions (g : Layout) := g.shape.cols/g.depth
-- W22.Level.matrixWeight uses a 128-coefficient opening at the 256-coefficient layer.
def Layout.openingD (g : Layout) :=
  if g.shape.d == 256 then 128 else min 256 (2*g.subring)
def Layout.shell (g : Layout) : Shell :=
  if g.subring == 128 then .plain128 else if g.subring == 256 then .plain256 else .packing64

def setupLayout : Layout := ⟨⟨1024,768,1,64,256,1,1,3⟩,256,11,6,6⟩

def layouts : Nat → Array Layout
  | 0 => #[⟨⟨2048,4096,1,512,256,1,4,3⟩,128,16,4,9⟩,
           ⟨⟨2048,1024,1,512,128,1,8,3⟩,128,16,4,9⟩,
           ⟨⟨2048,4096,1,256,256,1,2,3⟩,128,16,4,9⟩]
  | 1 => #[setupLayout,⟨witnessShape 1,256,3,1,4⟩]
  | _ => #[⟨witnessShape 2,64,3,1,4⟩]

def setupTable : Array UInt64 :=
  (arrayOf 2048 fun i => Task.spawn fun _ => setupPage i).foldl (fun xs t => xs ++ t.get)
    (Array.emptyWithCapacity (2^23))

def setupSource : Source := fun i => setupTable.extract (64*i) (64*i+64)

def setupDigits (x : UInt64) : Nat :=
  x.toNat + 1024*((2^66-1)/2047) - if x.toNat > P/2 then P else 0

private def setupInner (matrix : Array Nat) (i : Nat) : Product := Id.run do
  let mut pos := 0
  let mut negative := 0
  for j in [:128] do
    let digits := arrayOf 1024 fun k => setupDigits setupTable[(128*i+j)*1024+k]!
    for plane in [:6] do
      let a := matrix[6*j+plane]!
      pos := pos + a * pack (fun t => (digits[t]! >>> (11*plane)) % 2048) 10 0
      negative := negative + a
  return reduce 1024 pos (negative * packedOnes 1024 * 1024)

def commitSetup : Committed :=
  let matrix := packedMatrix 1024 768
  let jobs := arrayOf 64 fun i => Task.spawn fun _ => setupInner matrix i
  makeCommitted 1 setupSource setupLayout.shape (jobs.map (·.get))

structure Weights where
  low : Table
  tail : Table
  pos : Table
  block : Table
  deriving Inhabited

private def weights (g : Layout) (point : Table) : Weights :=
  let a := g.stride.log2
  let b := g.shape.d.log2
  let c := b+g.positions.log2
  let axes := point ++ Array.replicate (c+(g.shape.blocks-1).log2+1-point.size) 0
  ⟨equality (axes.extract 0 a) g.stride,equality (axes.extract a b) g.subring,
    equality (axes.extract b c) g.positions,equality (axes.extract c axes.size) g.shape.blocks⟩

private def packBlock (g : Layout) (s : Source) (fused : Table) (block : Nat) : Table := Id.run do
  let mut out := Array.replicate g.subring (0:E)
  for j in [:g.positions] do
    for t in [:g.shape.d/64] do
      let chunk := s ((block*g.positions+j)*(g.shape.d/64)+t)
      for i in [:64/g.stride] do
        let k := (64/g.stride)*t+i
        let mut v := out[k]!
        for z in [:g.stride] do
          let x := chunk[i*g.stride+z]!
          if x != 0 then v := v + fused[j*g.stride+z]!.scale x
        out := out.set! k v
  return out

structure Packed where
  layout : Layout
  cm : Committed
  weights : Weights
  words : Array UInt64
  e : ByteArray
  t : ByteArray
  value : E
  deriving Inhabited

def preparePacked (g : Layout) (cm : Committed) (point : Table) (claim : E) : IO Packed := do
  let eq := weights g point
  let fused := eq.pos.flatMap fun x => eq.low.map (x*·)
  let blocks := arrayOf g.shape.blocks fun i => Task.spawn fun _ => packBlock g cm.source fused i
  let mut sum := (0:E)
  let mut words := Array.emptyWithCapacity (g.shape.blocks*2*g.subring)
  for b in [:blocks.size] do
    let v := blocks[b]!.get
    let mut x := (0:E)
    for k in [:v.size] do x := x + v[k]! * eq.tail[k]!
    sum := sum + eq.block[b]! * x
    words := words ++ v.map (·.re) ++ v.map (·.im)
  unless claim == sum do throw <| IO.userError "Akita packed opening evaluation mismatch"
  let e := digitRows g.openingD 3 22 words
  let t := outerDigits g.shape cm.inner
  return ⟨g,cm,eq,words,e,t,sum⟩

def lastGroupFirst {α : Type} (xs : Array α) : Array α := xs.extract (xs.size-1) xs.size ++ xs.extract 0 (xs.size-1)

structure Payload where
  ordinary : Product
  first : Product
  last : Product

def openingPayload (groups : Array Packed) : Payload :=
  let digits := (lastGroupFirst groups).foldl (fun xs g => xs ++ g.e) ByteArray.empty
  let d := groups[0]!.layout.openingD
  let y := (matVec d (digits.size/d) 1 digits)[0]!
  let h := compressionMap 64 y.image
  ⟨y,h,compressionMap 32 h.image⟩

end CreateHistory.Akita
