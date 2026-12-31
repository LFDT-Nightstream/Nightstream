import scripts.Create.KeyCommit
import ProtogaLattice.Implementation.Compression.Akita.Setup.Page
import ProtogaLattice.Spec.Compression.Profile

namespace CreateHistory.Akita

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open VCVio.Algorithms.Keccak (State)
open CompressedProfile (Profile)

/-- Block i holds coefficients 64i through 64i+63 in evaluation-table order.
Every word must be canonical. The source supplies zeros for padding. -/
abbrev Source := Nat → Array UInt64

private def keyRows := (Array.range 17).map keyRowSeed

def keySource : Source := fun j =>
  if j < 17 * 2^19 then keyColumn (keyRows.getD (j / 2^19) (State.ofArray #[])) (j % 2^19) else Array.replicate 64 0

def setupPage (page : Nat) : Array UInt64 := Id.run do
  let bytes := AkitaSetupPage.input AkitaSetupPage.fixedSeed page.toUInt64
  let pad := Keccak.shake256Rate - bytes.length % Keccak.shake256Rate
  let data := ((bytes ++ [0x1f] ++ List.replicate (pad-1) 0).toArray).modify (bytes.length+pad-1) (· ||| 0x80)
  let mut st := State.ofArray #[]
  for i in [:data.size/136] do
    let mut lanes := st.toArray
    for j in [:17] do
      lanes := lanes.modify j (· ^^^ Keccak.loadLane data (136*i+8*j))
    st := (State.ofArray lanes).keccakF
  let mut output := Array.emptyWithCapacity AkitaSetupPage.pageSize
  for _ in [:AkitaSetupPage.pageSize] do
    let lanes := st.toArray
    for i in [:17] do
      let x := lanes[i]!
      if x < Native.P.toUInt64 then
        output := output.push x
        if output.size == AkitaSetupPage.pageSize then return output
    st := st.keccakF
  return #[]

private def width := 120

example : 2^23 * (2^64 - 1) * (2^28 - 1) + (Native.P <<< 53) < 2^width := by decide

def pack (x : Nat → Nat) : Nat → Nat → Nat
  | 0, i => x i
  | n+1, i => pack x n i + (pack x n (i + 2^n) <<< (width * 2^n))

@[inline] private def packPair (join : Nat → Nat → Nat) (bits : Nat) (x : Nat → Nat) (i : Nat) : Nat :=
  join (x (i+1) <<< bits) (x i)

@[inline] private def packFour (join : Nat → Nat → Nat) (bits : Nat) (x : Nat → Nat) (i : Nat) : Nat :=
  join (packPair join bits x (i+2) <<< (bits * 2)) (packPair join bits x i)

@[specialize] private def packFastWith (join : Nat → Nat → Nat) (bits : Nat) (x : Nat → Nat) : Nat → Nat → Nat
  | 0, i => x i
  | 1, i => packPair join bits x i
  | 2, i => packFour join bits x i
  | 3, i => join (packFour join bits x (i+4) <<< (bits * 4)) (packFour join bits x i)
  | n+4, i =>
    let half := 2^(n+3)
    join (packFastWith join bits x (n+3) (i+half) <<< (bits * half)) (packFastWith join bits x (n+3) i)

@[inline] private def packFastAt := packFastWith Nat.add

@[inline] private def packFast := packFastAt width

@[csimp] private theorem pack_eq : @pack = @packFast := by
  funext x n i
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [pack, ih, ih, Nat.add_comm]
    match n with
    | 0 | 1 | 2 | _+3 => rfl

@[specialize] private def packedPages (packWords : (Nat → Nat) → Nat → Nat → Nat)
    (d per start stop : Nat) : Array Nat := Id.run do
  let mut cols := Array.emptyWithCapacity ((stop-start)*per)
  for page in [start:stop] do
    let a := setupPage page
    for j in [:per] do
      cols := cols.push (packWords (fun t => a[t]!.toNat) d.log2 (j*d))
  return cols

@[inline] private def packedMatrixWith (packWords : (Nat → Nat) → Nat → Nat → Nat) (d n : Nat) : Array Nat :=
  let per := AkitaSetupPage.pageSize / d
  let pages := (n+per-1)/per
  let batch := 8
  if pages ≤ batch then packedPages packWords d per 0 pages else
    let jobs := (Array.range ((pages+batch-1)/batch)).map fun i => Task.spawn fun _ =>
      packedPages packWords d per (i*batch) (min pages ((i+1)*batch))
    jobs.flatMap (·.get)

def packedMatrix (d n : Nat) : Array Nat := packedMatrixWith pack d n

private def onesAt (bits d : Nat) : Nat := ((1 <<< (bits*d)) - 1) / ((1 <<< bits) - 1)

def packedOnes (d : Nat) : Nat := onesAt width d

private def unpack (bits words : Nat) (n : Nat) (acc : Array UInt64) : Array UInt64 :=
  match n with
  | 0 => acc.push ((words % Native.P).toUInt64)
  | n+1 =>
    let offset := bits * 2^n
    unpack bits (words >>> offset) n (unpack bits (words &&& ((1 <<< offset)-1)) n acc)

structure Product where
  image : Array UInt64
  quotient : Array UInt64
  deriving Inhabited

private def reduceAt (bits shift d pos neg : Nat) : Product :=
  let offset := onesAt bits (d+d) * (Native.P <<< shift)
  let full := unpack bits (offset + pos - neg) (d.log2 + 1) (Array.emptyWithCapacity (d+d))
  ⟨(Array.range d).map (fun i => Native.submod full[i]! full[i+d]!), full.extract d (d+d)⟩

def reduce (d pos neg : Nat) : Product := reduceAt width 53 d pos neg

structure Digits where
  a : Nat
  b : Nat
  c : Nat
  d : Nat

private def biasedWord (w : UInt64) : UInt64 :=
  w + 0x8000800080008000 + if w > 0x7fff7fff7fff7fff then 59 else 0

private def digitPlane (w : UInt64) : Digits :=
  let v := biasedWord w
  ⟨v.toUInt16.toNat, (v >>> 16).toUInt16.toNat, (v >>> 32).toUInt16.toNat, (v >>> 48).toNat⟩

def digitBlock (bits : Nat) (x : Array UInt64) : Nat → Nat → Digits
  | 0, i => digitPlane x[i]!
  | n+1, i =>
    let a := digitBlock bits x n i
    let b := digitBlock bits x n (i + 2^n)
    let offset := bits * 2^n
    ⟨a.a + (b.a <<< offset), a.b + (b.b <<< offset), a.c + (b.c <<< offset), a.d + (b.d <<< offset)⟩

private def lowDigits (bits : Nat) (x : Array UInt64) : Nat :=
  let low := fun i => (biasedWord x[i]!).toUInt16.toUInt64
  let words := packFastAt bits (fun i =>
    (low i ||| (low (i+512) <<< 16) ||| (low (i+1024) <<< 32) ||| (low (i+1536) <<< 48)).toNat) 9 0
  let mask := onesAt bits 512 * 0xffff
  let quarter := fun k => ((words >>> (16*k)) &&& mask) <<< (bits * 512 * k)
  quarter 0 + quarter 1 + quarter 2 + quarter 3

private def innerDigits (bits mask : Nat) (x : Array UInt64) : Digits :=
  let word := fun i => (biasedWord x[i]!).toNat
  let words := if bits < 64 then packFastAt bits word 11 0 else packFastWith Nat.lor bits word 11 0
  ⟨words &&& mask, (words >>> 16) &&& mask, (words >>> 32) &&& mask, (words >>> 48) &&& mask⟩

private def innerWidth := 93
private def innerShift := 28

example : 4 * 2048 * (2^64 - 1) * 65535 < 2^innerWidth ∧
    4096 * (2^64 - 1) * 32768 ≤ Native.P <<< innerShift ∧
    4096 * (2^64 - 1) * 65535 + (Native.P <<< innerShift) < 2^innerWidth ∧
    2048 * 2^innerWidth + 1024 * 2^innerWidth < 2^(2*innerWidth) := by decide

example (base low high ones : Nat) :
    (low + high * base) * ((1 + base) * ones) =
      (low + high * (base * base)) * ones + base * ((low + high) * ones) := by ring

private def reduceLanes (mask even odd correction : Nat) : Product := Id.run do
  let stride := 2 * innerWidth
  let ones := onesAt stride 1024
  let low := correction &&& mask
  let high := (correction >>> innerWidth) &&& mask
  let evens := unpack stride (even + (low + (high <<< stride)) * ones) 11 (Array.emptyWithCapacity 2048)
  let odds := unpack stride (odd + (low + high) * ones) 11 (Array.emptyWithCapacity 2048)
  let mut image := Array.emptyWithCapacity 2048
  let mut quotient := Array.emptyWithCapacity 2048
  for i in [:1024] do
    image := (image.push (Native.submod evens[i]! evens[i+1024]!)).push (Native.submod odds[i]! odds[i+1024]!)
    quotient := (quotient.push evens[i+1024]!).push odds[i+1024]!
  return ⟨image,quotient⟩

private structure BlockTimes where
  start : Nat
  stop : Nat
  read : Nat
  pack : Nat
  mul : Nat
  add : Nat
  reduce : Nat
  dense : Nat
  low : Nat
  repeated : Nat

@[specialize] private def innerBlockAt {m : Type → Type} [Monad m] (now : m Nat) (bits shift : Nat) (p : Source) (matrix : Array Nat) (block : Nat) : m (Product × BlockTimes) := do
  let start ← now
  let mut read := 0
  let mut pack := 0
  let mut mul := 0
  let mut add := 0
  let mut dense := 0
  let mut low := 0
  let mut repeats := 0
  let positions := matrix.size/4
  let ones := onesAt bits 2048
  let digitMask := ones * 0xffff
  let split := bits == innerWidth
  let mask := if split then onesAt (2*innerWidth) 2048 * ((1 <<< innerWidth) - 1) else 0
  let mut odd := 0
  let mut repeated := 0
  let mut pos := 0
  let mut sum := 0
  for j in [:positions] do
    let before ← now
    let mut x := Array.emptyWithCapacity 2048
    for k in [:32] do
      x := x ++ p (32 * (block*positions + j) + k)
    let nonzero := x.any (· != 0)
    let ready ← now
    read := read + (ready - before)
    if nonzero then
      let a := matrix[4*j]!
      sum := sum + a
      let uniform := x.size == 2048 && x.all (· == x[0]!)
      let mut term := 0
      if !uniform && x.all (fun w => biasedWord w >>> 16 == 0x800080008000) then
        let digits := lowDigits bits x
        let built ← now
        pack := pack + (built - ready)
        term := a * digits
        let doneAt ← now
        mul := mul + (doneAt - built)
        low := low + 1
      else
        let digits := if uniform then digitPlane x[0]! else innerDigits bits digitMask x
        let built ← now
        pack := pack + (built - ready)
        let b := matrix[4*j+1]!
        let c := matrix[4*j+2]!
        let d := matrix[4*j+3]!
        term := a*digits.a + b*digits.b + c*digits.c + d*digits.d
        sum := sum + b + c + d
        let doneAt ← now
        mul := mul + (doneAt - built)
        if uniform then repeats := repeats + 1 else dense := dense + 1
      let assembled ← now
      if uniform then
        repeated := repeated + term
      else if split then
        pos := pos + (term &&& mask)
        odd := odd + ((term >>> bits) &&& mask)
      else
        pos := pos + term
      let next ← now
      add := add + (next - assembled)
  let tailStart ← now
  let product := if split then
      reduceLanes mask pos odd (ones * (Native.P <<< shift) + repeated - sum * 32768)
    else reduceAt bits shift 2048 (pos + repeated * ones) (sum * (ones * 32768))
  let stop ← now
  return (product, ⟨start, stop, read, pack, mul, add, stop - tailStart, dense, low, repeats⟩)

private def innerBlock (p : Source) (matrix : Array Nat) (block : Nat) : Product :=
  (Id.run (innerBlockAt (m := Id) (pure 0) width 53 p matrix block)).1

private def biasedDigit (x : UInt64) (k : Nat) : Nat :=
  let value := x.toNat
  let bias := (4 * (2^66 - 1)) / 7
  let centered := value + bias - if value > Native.P/2 then Native.P else 0
  (centered >>> (3*k)) % 8

private def outerBlock (d : Nat) (matrix : Array Nat) (blocks : Array Product) (i : Nat) : Product := Id.run do
  let sub := 2048/d
  let per := matrix.size / (22 * sub)
  let mut pos := 0
  let mut sum := 0
  for k in [:per] do
    let x := blocks[i * per + k]!.image
    if x.any (· != 0) then
      for j in [:sub] do
        for plane in [:22] do
          let digits := pack (fun t => biasedDigit x[t]! plane) d.log2 (d*j)
          let a := matrix[22 * (k * sub+j) + plane]!
          pos := pos + a * digits
          sum := sum + a
  return reduce d pos (sum * packedOnes d * 4)

def compressionMap (d : Nat) (x : Array UInt64) : Product := Id.run do
  let matrix := packedMatrix d (64*x.size/d)
  let mut magnitude := 0
  for b in [:64] do
    for j in [:x.size/d] do
      let digit := fun t => ((Native.submod 0 x[t]! >>> b.toUInt64) &&& 1).toNat
      magnitude := magnitude + matrix[b * (x.size/d) + j]! * pack digit d.log2 (j*d)
  return reduce d 0 magnitude

structure Committed where
  bytes : List UInt8
  source : Source
  inner : Array Product
  outer : Array Product
  first : Product
  last : Product
  deriving Inhabited

def row := (28,29)

example : (CompressedProfile.catalog.lookup row).any (fun (w, v) =>
    [CompressedProfile.key30,w,v].all fun p =>
      p.inner.dimension == 2048 && p.inner.width % 4 == 0 && p.inner.width ≤ 4096) = true := by decide

def commit (group : Fin 3) (p : Source) : IO Committed := do
  let some (witness, inverse) := CompressedProfile.catalog.lookup row
    | throw (IO.userError "missing Akita root profile")
  let profile : Profile := (![CompressedProfile.key30, witness, inverse] : Fin 3 → Profile) group
  let matrixStart ← IO.monoNanosNow
  let a := packedMatrixWith (packFastAt innerWidth) profile.inner.dimension profile.inner.width
  let batchStart ← IO.monoNanosNow
  let jobs ← (Array.range profile.geometry.blocks).mapM fun i =>
    BaseIO.asTask (innerBlockAt IO.monoNanosNow innerWidth innerShift p a i)
  let measured ← jobs.mapM fun job => do pure (← IO.wait job)
  let inner := measured.map (·.1)
  let batchStop ← IO.monoNanosNow
  if (← IO.getEnv "PGL_PROFILE_INNER") == some "1" then
    IO.eprintln s!"BATCH {group.val} {matrixStart} {batchStart} {batchStop} {profile.geometry.blocks} {a.size / 4}"
    for (_,t) in measured do
      IO.eprintln s!"BLOCK {group.val} {t.start} {t.stop} {t.read} {t.pack} {t.mul} {t.add} {t.reduce} {t.dense} {t.low} {t.repeated}"
  let b := packedMatrix profile.outer.dimension profile.outer.width
  let tasks := (Array.range profile.geometry.slices).map fun i =>
    Task.spawn fun _ => outerBlock profile.outer.dimension b inner i
  let outer := tasks.map (·.get)
  let first := compressionMap 64 (outer.flatMap (·.image))
  let last := compressionMap 32 first.image
  let bytes := CompressedProfile.encode profile fun i => Fin.ofNat Params.v1Modulus last.image[i.val]!.toNat
  return ⟨bytes,p,inner,outer,first,last⟩

end CreateHistory.Akita
