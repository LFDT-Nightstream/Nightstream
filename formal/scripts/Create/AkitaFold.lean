import Batteries.Tactic.OpenPrivate
import scripts.Create.AkitaPacking

namespace CreateHistory.Akita

open Prover
open ProtogaLattice.Exec Native IVC.Lane.AkitaRecursiveGroups
open private biasedWord packFastAt onesAt packedPages from scripts.Create.AkitaCommit

example : 512 * 31 * 2^15 < (2^31 : Nat) := by decide

private def narrowOnes (d : Nat) : Nat := (2^(32*d)-1)/(2^32-1)

@[inline] private def threeBitPair (x : Array UInt64) (bias : UInt64) (i : Nat) : UInt64 :=
  addmod x[i]! bias ||| (addmod x[i+1]! bias <<< 3)

@[inline] private def threeBitFour (x : Array UInt64) (bias : UInt64) (i : Nat) : UInt64 :=
  threeBitPair x bias i ||| (threeBitPair x bias (i+2) <<< 6)

private def narrow (x : Array UInt64) (bias : UInt64) (n : Nat) : Nat :=
  if n ≥ 3 && x.all (fun w => addmod w bias < 8) then
    let spread := onesAt (32-3) 8
    let mask := narrowOnes 8 * 7
    packFastAt 256 (fun i =>
      let v := threeBitFour x bias (8*i) ||| (threeBitFour x bias (8*i+4) <<< 12)
      (v.toNat * spread) &&& mask) (n-3) 0
  else packFastAt 32 (fun i => (addmod x[i]! bias).toNat) n 0

private def expand (n : Nat) : Nat → Array UInt64 → Array UInt64 :=
  match n with
  | 0 => fun v a => a.push (submod v.toUInt64 0x80000000)
  | k+1 => fun v a =>
    let shift := 32*2^k
    expand k (v >>> shift) (expand k (v &&& ((1 <<< shift)-1)) a)

private def residue (d : Nat) (sum : Int) : Array UInt64 :=
  let p := (sum + Int.ofNat (narrowOnes (2*d) <<< 31)).toNat
  let reduced := (p &&& (2^(32*d)-1)) + (narrowOnes d <<< 31) - (p >>> (32*d))
  expand d.log2 reduced (Array.emptyWithCapacity d)

private def packLowHalves (lo hi : UInt64) : Nat :=
  (lo.toUInt32.toUInt64 ||| (hi <<< 32)).toNat

@[inline] private def pairedWords (x : Array UInt64) (i : Nat) : Nat × Nat :=
  let a := biasedWord x[i]!
  let b := biasedWord x[i+1]!
  ⟨packLowHalves a b, packLowHalves (a >>> 32) (b >>> 32)⟩

@[inline] private def joinPlanes (a b : Nat × Nat) (bits : Nat) : Nat × Nat :=
  ⟨(b.1 <<< bits) ||| a.1, (b.2 <<< bits) ||| a.2⟩

@[inline] private def pairedFour (x : Array UInt64) (i : Nat) : Nat × Nat :=
  joinPlanes (pairedWords x i) (pairedWords x (i+2)) 64

private def pairedPlanes (x : Array UInt64) : Nat → Nat → Nat × Nat
  | 0, i => joinPlanes (pairedFour x i) (pairedFour x (i+4)) 128
  | n+1, i =>
    let half := 8 <<< n
    joinPlanes (pairedPlanes x n i) (pairedPlanes x n (i+half)) (32*half)

private def planes (g : Layout) (x : Array UInt64) : Array Nat :=
  if g.depth == 4 then
    let (lo,hi) := pairedPlanes x 8 0
    let mask := narrowOnes 2048 * 0xffff
    #[lo &&& mask, (lo >>> 16) &&& mask, hi &&& mask, (hi >>> 16) &&& mask]
  else if g.depth == 6 then
    let groups := arrayOf 4 fun i => packFastAt 128 (fun k => setupDigits x[4*k+i]!) 8 0
    let mask := onesAt 128 256 * 2047
    arrayOf 6 fun plane =>
      let stripe := fun i => (groups[i]! >>> (11*plane)) &&& mask
      stripe 0 ||| (stripe 1 <<< 32) ||| (stripe 2 <<< 64) ||| (stripe 3 <<< 96)
  else if g.depth == 8 then
    let digits := digitRows g.shape.d g.sourceBits g.depth x
    arrayOf g.depth fun i =>
      packFastAt 32 (fun k => (digits[i*g.shape.d+k]! + 128).toNat) g.shape.d.log2 0
  else #[narrow x (1 <<< (g.sourceBits-1).toUInt64) g.shape.d.log2]

private def lowPlane (x : Array UInt64) : Nat :=
  let low := fun i => (biasedWord x[i]!).toUInt16.toUInt64
  let pair := fun i => low i ||| (low (i+1024) <<< 16)
  let words := packFastAt 64 (fun i => packLowHalves (pair (2*i)) (pair (2*i+1))) 9 0
  let mask := narrowOnes 1024 * 0xffff
  (words &&& mask) ||| (((words >>> 16) &&& mask) <<< (32*1024))

private def windowSize := 8

private def addPlane (g : Layout) (windows : Nat) (challenge : Int) (support : Support)
    (plane digits : Nat) (bins : Array Int) : Array Int := Id.run do
  if windows == 1 then return bins.modify plane (· + challenge*Int.ofNat digits)
  let shifted := arrayOf windowSize fun offset => Int.ofNat (digits <<< (32*g.stride*offset))
  let mut out := bins
  for (k,s) in support do
    let i := plane*windows + k/windowSize
    let v := shifted[k%windowSize]!
    out := if s < 0 then out.modify i (· - v) else out.modify i (· + v)
  return out

private def foldPosition (g : Layout) (p : Source) (challenges : Array Int)
    (supports : Array Support) (windows : Nat)
    (j : Nat) : Array (Array UInt64) := Id.run do
  let d := g.shape.d
  let mut bins := Array.replicate (windows*g.depth) (0:Int)
  let mut lowSum := (0:Int)
  let mut repeated := Array.replicate g.depth (0:Int)
  let bias := Int.ofNat (narrowOnes d <<< (g.sourceBits-1))
  let mut sum := (0:Int)
  for block in [:g.shape.blocks] do
    let mut x := Array.emptyWithCapacity d
    for i in [:d/64] do x := x ++ p ((block*g.positions+j)*(d/64)+i)
    if x.any (· != 0) then
      let c := challenges[block]!
      if g.depth == 4 && x.size == 2048 && x.all (· == x[0]!) then
        let digits := digitBlock 32 x 0 0
        let z := #[digits.a, digits.b, digits.c, digits.d]
        for plane in [:4] do
          repeated := repeated.modify plane (· + c*Int.ofNat z[plane]!)
        sum := sum+c
      else if g.depth == 4 && g.sourceBits == 16 && d == 2048 && x.size == 2048 &&
          x.all (fun w => biasedWord w >>> 16 == 0x800080008000) then
        bins := addPlane g windows c supports[block]! 0 (lowPlane x) bins
        lowSum := lowSum+c
      else
        let z := planes g x
        for plane in [:g.depth] do
          bins := addPlane g windows c supports[block]! plane z[plane]! bins
        sum := sum+c
  let mut values := if windows == 1 then bins else arrayOf g.depth fun plane => Id.run do
    let mut value := (0:Int)
    for k in [:windows] do
      value := value + (bins[plane*windows+k]! <<< (32*g.stride*k*windowSize))
    return value
  values := values.modify 0 (· - lowSum*bias)
  let correction := sum * bias
  let ones := Int.ofNat (narrowOnes 2048)
  return values.zipWith (fun x r => residue d (x+r*ones-correction)) repeated

private def folded (g : Layout) (p : Source) (supports : Array Support) : Option (Array (Array UInt64)) := do
  let encoded := supports.map fun s =>
    s.foldl (fun acc v => acc + v.2 * Int.ofNat (2^(32*g.stride*v.1))) (0:Int)
  let windows := if g.depth == 4 && g.subring == 128 &&
      supports.all (·.all fun (k,s) => k < g.subring && s.natAbs == 1) then g.subring/windowSize else 1
  let jobs := arrayOf g.positions fun j => Task.spawn fun _ => foldPosition g p encoded supports windows j
  let z := jobs.flatMap (·.get)
  let radix := 2^g.shape.width
  let limit := radix^g.foldDepth
  let bias := (radix/2*(limit-1)/(radix-1)).toUInt64
  guard (z.all fun xs => xs.all fun w => addmod w bias < limit.toUInt64)
  return z

private def shiftHigh (d stride : Nat) (supports : Array Support) (rows : Nat → Array UInt64) :
    Array UInt64 := Id.run do
  let mut out := Array.replicate d (0:UInt64)
  for block in [:supports.size] do
    let x := rows block
    for (pos,coeff) in supports[block]! do
      let step := stride*pos
      for k in [:step] do
        let y := x[d-step+k]!
        let y := if coeff.natAbs == 2 then addmod y y else y
        let v := if coeff < 0 then submod out[k]! y else addmod out[k]! y
        out := out.set! k v
  return out

private def aQuotients (g : Layout) (z : Array (Array UInt64)) : Array (Array UInt64) :=
  let s := g.shape
  let per := IVC.Lane.AkitaSetupPage.pageSize / s.d
  let batch := max 1 (16*per)
  let chunks := (s.cols+batch-1)/batch
  let jobs := arrayOf (s.rank*chunks) fun i => Task.spawn fun _ => Id.run do
    let r := i/chunks
    let start := i%chunks*batch
    let stop := min s.cols (start+batch)
    let offset := r*s.cols
    let first := (offset+start)/per
    let last := (offset+stop+per-1)/per
    let matrix := packedPages pack s.d per first last
    let mut pos := 0
    let mut sum := 0
    for j in [start:stop] do
      let a := matrix[offset+j-first*per]!
      let input := pack (fun k => (addmod (z[j]!)[k]! 134217728).toNat) s.d.log2 0
      pos := pos + a*input
      sum := sum + a
    return (pos,sum)
  arrayOf s.rank fun r => Id.run do
    let mut pos := 0
    let mut sum := 0
    for j in [:chunks] do
      let (a,b) := jobs[r*chunks+j]!.get
      pos := pos + a
      sum := sum + b
    return (reduce s.d pos (sum * packedOnes s.d <<< 27)).quotient

structure PackedFold where
  input : Packed
  supports : Array Support
  z : ByteArray
  quotient : ByteArray
  deriving Inhabited

private def finishFold (p : Packed) (supports : Array Support) (z : Array (Array UInt64)) : PackedFold :=
  let g := p.layout
  let s := g.shape
  let high := arrayOf 2 fun plane =>
    shiftHigh g.subring 1 supports fun block =>
      let i := (2*block+plane)*g.subring
      p.words.extract i (i+g.subring)
  let consistency := (arrayOf g.digits fun digit =>
    high.foldl (fun out x =>
      let digits := digitRows g.subring s.width g.digits x
      out ++ digits.extract (digit*g.subring) ((digit+1)*g.subring)) ByteArray.empty).foldl (· ++ ·) ByteArray.empty
  let a := aQuotients g z
  let inner := arrayOf s.rank fun r =>
    let w := shiftHigh s.d g.stride supports fun block => p.cm.inner[block*s.rank+r]!.image
    digitRows s.d s.width g.digits (arrayOf s.d fun k => submod w[k]! (a[r]!)[k]!)
  let outer := digitRows s.outerD s.width g.digits (p.cm.outer.flatMap (·.quotient))
  let digits := digitRows s.d s.width g.foldDepth (z.flatMap id)
  ⟨p,supports,digits,consistency ++ inner.foldl (· ++ ·) ByteArray.empty ++ outer⟩

def foldPacked (groups : Array Packed) : Write (Array PackedFold) := do
  let shape := groups.toList.map fun p =>
    let g := p.layout
    (⟨g.shell,g.shape.blocks,g.shape.d⟩ : Group)
  let (supports,values) ← selectResponse shape fun draws => do
    let mut rows := #[]
    for i in [:groups.size] do
      let p := groups[i]!
      let some values := folded p.layout p.cm.source draws[i]! | return none
      rows := rows.push values
    return some rows
  return arrayOf groups.size fun i => finishFold groups[i]! supports[i]! values[i]!

end CreateHistory.Akita
