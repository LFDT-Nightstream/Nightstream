import Batteries.Tactic.OpenPrivate
import scripts.Create.AkitaCommit
import scripts.Create.ProveWord

namespace CreateHistory.Akita

open ProtogaLattice.Exec.Native Prover

@[inline] def decode (x : UInt8) : UInt64 :=
  if x < 128 then x.toUInt64 else submod x.toUInt64 256

def byteSource (x : ByteArray) : Source := fun block =>
  arrayOf 64 fun i =>
    let j := 64 * block + i
    if h : j < x.size then decode x[j] else 0

def digitRows (d width depth : Nat) (x : Array UInt64) : ByteArray := Id.run do
  let radix := 2^width
  let factor := (radix^depth - 1)/(radix-1)
  let bias := (radix/2)*factor
  let threshold := if width*depth == 64 then min (P/2) ((radix/2-1)*factor) else P/2
  let half := (radix/2).toUInt8
  let mut out := ByteArray.emptyWithCapacity (depth*x.size)
  for block in [:x.size/d] do
    let offset := block*d
    let biased := arrayOf d fun i =>
      let v := x[offset+i]!.toNat
      if v ≤ threshold then v+bias else v+bias-P
    for k in [:depth] do
      for v in biased do out := out.push (((v >>> (k*width)) % radix).toUInt8 - half)
  return out

def binaryRows (x : Array UInt64) : ByteArray := Id.run do
  let mut out := ByteArray.emptyWithCapacity (64*x.size)
  for k in [:64] do
    for v in x do out := out.push (0 - ((submod 0 v >>> k.toUInt64) &&& 1).toUInt8)
  return out

open private width packFastAt packedMatrixWith onesAt reduceAt from scripts.Create.AkitaCommit

@[inline] private def biasedPair (x : ByteArray) (i : Nat) : UInt64 :=
  (x[i]! + 128).toUInt64 ||| ((x[i+1]! + 128).toUInt64 <<< 8)

@[inline] private def biasedFour (x : ByteArray) (i : Nat) : UInt64 :=
  biasedPair x i ||| (biasedPair x (i+2) <<< 16)

private def packSignedAt (bits spread mask : Nat) (x : ByteArray) : Nat → Nat → Nat
  | 3, i =>
    let word := biasedFour x i ||| (biasedFour x (i+4) <<< 32)
    (word.toNat * spread) &&& mask
  | n+4, i =>
    let half := 2^(n+3)
    (packSignedAt bits spread mask x (n+3) (i+half) <<< (bits * half)) +
      packSignedAt bits spread mask x (n+3) i
  | n, i => packFastAt bits (fun k => (x[k]! + 128).toNat) n i

private def signedPacking (bits : Nat) :=
  (onesAt (bits-8) 8, onesAt bits 8 * 255)

private def packSigned :=
  let (spread, mask) := signedPacking width
  packSignedAt width spread mask

def matrixRow (d cols : Nat) (matrix : Array Nat) (x : ByteArray)
    (offset length r : Nat) : Product := Id.run do
  let mut total := 0
  let mut sum := 0
  for j in [:length/d] do
    let a := matrix[r*cols+j]!
    total := total + a * packSigned x d.log2 (offset+d*j)
    sum := sum + a
  return reduce d total (sum * packedOnes d * 128)

/-- Multiply the rank-by-cols setup prefix by the signed-byte columns of x. Missing
whole rings at the end are zero. Each row retains its unreduced high coefficients. -/
def matVec (d cols rank : Nat) (x : ByteArray) : Array Product :=
  let matrix := packedMatrix d (cols*rank)
  arrayOf rank fun r => matrixRow d cols matrix x 0 x.size r

structure Shape where
  d : Nat
  cols : Nat
  rank : Nat
  blocks : Nat
  outerD : Nat
  outerRank : Nat
  slices : Nat
  width : Nat
  deriving Inhabited

-- key30_v29.aks, row (28,29), recursive_folds and terminal.
def witnessShape (level : Nat) : Shape :=
  match level with
  | 1 => ⟨1024,2048,1,113,256,1,2,3⟩
  | 2 => ⟨128,2048,6,74,128,1,1,3⟩
  | 3 => ⟨128,1024,4,20,128,1,1,5⟩
  | 4 => ⟨64,512,8,14,64,2,1,5⟩
  | 5 => ⟨64,512,8,7,64,3,1,6⟩
  | 6 => ⟨64,256,8,7,64,3,1,6⟩
  | _ => ⟨64,256,8,5,0,0,0,6⟩

def outerDigits (s : Shape) (inner : Array Product) : ByteArray :=
  digitRows s.outerD s.width ((63+s.width)/s.width) (inner.flatMap (·.image))

def makeCommitted (level : Nat) (source : Source) (s : Shape) (inner : Array Product) : Committed :=
  let empty : Product := ⟨#[],#[]⟩
  let outer := Id.run do
    if level == 7 then return #[]
    let digits := outerDigits s inner
    let block := digits.size / s.blocks
    let cols := (s.blocks+s.slices-1)/s.slices * block/s.outerD
    let matrix := packedMatrix s.outerD (cols*s.outerRank)
    return arrayOf (s.slices*s.outerRank) fun i =>
      let slice := i/s.outerRank
      let start := s.blocks*slice/s.slices
      let stop := s.blocks*(slice+1)/s.slices
      matrixRow s.outerD cols matrix digits (block*start) (block*(stop-start)) (i%s.outerRank)
  let first := if level < 5 then compressionMap 64 (outer.flatMap (·.image)) else empty
  let last := if level < 5 then compressionMap 32 first.image else empty
  ⟨[],source,inner,outer,first,last⟩

private def signedBits := 96
private def signedShift := 29
private def maxSignedBytes := 2^21

example : 64 ≤ signedBits - 8 ∧ 64 ≤ width - 8 ∧
    maxSignedBytes * (2^64 - 1) * 128 ≤ P <<< signedShift ∧
    maxSignedBytes * (2^64 - 1) * 255 + (P <<< signedShift) < 2^signedBits := by decide

private def signedRows (s : Shape) (block : Nat → ByteArray × Nat) : Array Product :=
  let size := s.d*s.cols
  let (bits, shift) :=
    if size ≤ maxSignedBytes && s.d == 2^s.d.log2 then (signedBits, signedShift) else (width, 53)
  let matrix := packedMatrixWith (packFastAt bits) s.d (s.cols*s.rank)
  let bias := onesAt bits s.d * 128
  let (spread, mask) := signedPacking bits
  let depth := s.d.log2
  let jobs := arrayOf s.blocks fun b => Task.spawn fun _ => Id.run do
    let (x, offset) := block b
    let mut totals := Array.replicate s.rank 0
    let mut sums := Array.replicate s.rank 0
    for j in [:min size (x.size-offset)/s.d] do
      let digits := packSignedAt bits spread mask x depth (offset+s.d*j)
      for r in [:s.rank] do
        let a := matrix[r*s.cols+j]!
        totals := totals.modify r (· + a * digits)
        sums := sums.modify r (· + a)
    return arrayOf s.rank fun r => reduceAt bits shift s.d totals[r]! (sums[r]! * bias)
  jobs.flatMap (·.get)

private def commitWitnessFor (s : Shape) (level : Nat) (witness : ByteArray) : IO Committed := do
  let size := s.d*s.cols
  unless 1 ≤ level ∧ level ≤ 7 ∧ (witness.size+size-1)/size == s.blocks ∧ witness.size%s.d == 0 do
    throw <| IO.userError s!"wrong Akita level {level} witness length {witness.size}"
  let inner := signedRows s fun b => (witness, b*size)
  return makeCommitted level (byteSource witness) s inner

def commitWitness (level : Nat) (witness : ByteArray) : IO Committed :=
  commitWitnessFor (witnessShape level) level witness

end CreateHistory.Akita
