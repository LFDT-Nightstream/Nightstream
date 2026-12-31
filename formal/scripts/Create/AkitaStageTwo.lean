import scripts.Create.AkitaLinear

namespace CreateHistory.Akita

open Prover

private def window := 2048

private structure Projection where
  witness : ByteArray
  weights : Slices
  powers : Table
  low : Table
  high : Table
  beta : E
  binary : E
  radix : Nat

open private foldCoefficients from scripts.Create.AkitaCubic

private def signedSum (witness : ByteArray) (signed : Table) (half : UInt8) (radix offset i : Nat)
    (re im : UInt64) : Nat → E
  | 0 => ⟨re,im⟩
  | n+1 =>
    let v := (⟨re,im⟩ : E) + signed[radix*i+(witness[offset+i]!+half).toNat]!
    signedSum witness signed half radix offset (i+1) v.re v.im n

private def sameFactor (a b : Table) : Bool :=
  withPtrEq a b (fun _ => a == b) (by
    let : ReflBEq E := ⟨by intro x; change (x.re == x.re && x.im == x.im) = true; simp⟩
    intro h
    simp [h])

@[macro_inline] private def Projection.foldRows {α : Type} (p : Projection) (point : Table) (start : Nat)
    (init : Nat → α) (step : α → Nat → (Nat → E) → (Nat → E) → (Nat → E) → α) : α := Id.run do
  let bound := 2^point.size
  let count := 32/bound
  let pos := start*window
  let len := min window (p.high.size-pos)
  let foldLow := fun xs => point.foldl Prover.bind xs
  let powers := foldLow p.powers
  let low := foldLow p.low
  let coeffs := equality point bound
  let half := (p.radix/2).toUInt8
  let signed := coeffs.flatMap fun c => arrayOf p.radix fun j => c.scale (decode (j.toUInt8-half))
  let mut acc := init (len*count)
  let mut factors : Array (Table × Table) := Array.replicate 4 (#[], #[])
  for j in [pos:pos+len] do
    let line := p.weights.getD j {power := 0}
    let mut more := line.factor
    unless point.isEmpty || line.factor.isEmpty do
      let slot := j % factors.size
      let (factor, folded) := factors[slot]!
      if sameFactor line.factor factor then more := folded
      else
        more := foldLow line.factor
        factors := factors.set! slot (line.factor, more)
    let batch := (if line.binary then p.beta+p.binary else p.beta)*p.high[j]!
    let linear := fun k =>
      let l := line.power * powers[k]!
      if more.isEmpty then l else l + line.multiplier * more[k]!
    let witness := fun k => Id.run do
      let offset := 32*j+k*bound
      if offset ≥ p.witness.size then return (0:E)
      let v := signed[(p.witness[offset]!+half).toNat]!
      if bound == 1 then return v
      return signedSum p.witness signed half p.radix offset 1 v.re v.im (bound-1)
    acc := step acc count witness linear (fun k => batch*low[k]!)
  return acc

private def Projection.block (p : Projection) (point : Table) (start : Nat) : CubicBlock :=
  p.foldRows point start (fun n =>
    ⟨Array.emptyWithCapacity n, Array.emptyWithCapacity n, Array.emptyWithCapacity n⟩)
    fun b count w l q => Id.run do
      let mut out := b
      for k in [:count] do
        out := ⟨out.w.push (w k), out.linear.push (l k), out.quadratic.push (q k)⟩
      return out

private def Projection.coefficients (p : Projection) (point : Table) (start : Nat) : Coefficients :=
  if start*window*32 ≥ p.witness.size then ⟨0,0,0⟩
  else p.foldRows point start (fun _ => ⟨0,0,0⟩) foldCoefficients

/-- Stage 2 for the three quotient-lift levels. -/
def stageTwo (r : Relation) (w : ByteArray) (alpha : E) (tau1 point : Table) (image : E) :
    Write (Table × E) := do
  let binary ← drawOne .compressionBinary
  let beta ← drawOne .stageTwoBatch
  let x := linear r alpha tau1
  let weights := slices x r w.size
  unless weights.size * 32 == w.size do throw <| IO.userError "Akita coefficient layout mismatch"
  let low := equality (point.extract 0 5) 32
  let high := equality (point.extract 5 point.size) (2^(point.size-5))
  let p : Projection := ⟨w,weights,x.powers.extract 0 32,low,high,beta,binary,2^r.groups[0]!.input.layout.shape.width⟩
  let chunks := high.size/window
  let mut target := x.target + beta*image
  let mut prev := #[]
  let rounds := if r.level == 0 then 4 else 0
  if rounds > 0 then absorbE target
  for i in [:rounds] do
    let jobs := arrayOf chunks fun j => Task.spawn fun _ => p.coefficients prev j
    let (v,next) ← cubicRound i target jobs
    target := next
    prev := prev.push v
  let jobs := arrayOf chunks fun j => Task.spawn fun _ => p.block prev j
  cubicBlocks point.size (jobs.map (·.get)) target prev

end CreateHistory.Akita
