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

private def Projection.block (p : Projection) (point : Table) (start : Nat) : CubicBlock := Id.run do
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
  let mut w := Array.emptyWithCapacity (len*count)
  let mut ls := Array.emptyWithCapacity (len*count)
  let mut qs := Array.emptyWithCapacity (len*count)
  let mut factors : Array (Table × Table) := Array.replicate 4 (#[], #[])
  for j in [pos:pos+len] do
    let line := p.weights.getD j {power := 0}
    let mut more := line.factor
    unless point.isEmpty || line.factor.isEmpty do
      let slot := j % factors.size
      let (factor, folded) := factors[slot]!
      if line.factor == factor then more := folded
      else
        more := foldLow line.factor
        factors := factors.set! slot (line.factor, more)
    let batch := (if line.binary then p.beta+p.binary else p.beta)*p.high[j]!
    for k in [:count] do
      let l := line.power * powers[k]!
      ls := ls.push (if more.isEmpty then l else l + line.multiplier * more[k]!)
      qs := qs.push (batch*low[k]!)
      let mut v := (0:E)
      let offset := 32*j+k*bound
      if offset < p.witness.size then
        v := signed[(p.witness[offset]!+half).toNat]!
        for i in [1:bound] do v := v + signed[p.radix*i+(p.witness[offset+i]!+half).toNat]!
      w := w.push v
  return ⟨w,ls,qs⟩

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
    let jobs := arrayOf chunks fun j => Task.spawn fun _ => (p.block prev j).coefficients
    let (v,next) ← cubicRound i target jobs
    target := next
    prev := prev.push v
  let jobs := arrayOf chunks fun j => Task.spawn fun _ => p.block prev j
  cubicBlocks point.size (jobs.map (·.get)) target prev

end CreateHistory.Akita
