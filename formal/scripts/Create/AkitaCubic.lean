import scripts.Create.AkitaTranscript
import scripts.Create.AkitaMatrix

namespace CreateHistory.Akita

open Prover

def switch (level : Nat) : Write (E × Table × Table) := do
  let sizes := #[(28,5),(25,4),(22,4),(19,4),(18,5),(17,4),(17,4)]
  let (a,b) := sizes[level]!
  return (← drawOne .alpha, ← draw .tau0 a, ← draw .tau1 b)

structure CubicBlock where
  w : Table
  linear : Table
  quadratic : Table
  deriving Inhabited

structure Coefficients where
  constant : E
  quadratic : E
  cubic : E

def Coefficients.add (a b : Coefficients) : Coefficients :=
  ⟨a.constant+b.constant,a.quadratic+b.quadratic,a.cubic+b.cubic⟩

-- AkitaStageTwoRelation.output and AkitaStageTwoRounds.coefficients.
@[macro_inline] private def foldCoefficients (initial : Coefficients) (count : Nat)
    (witness linear quadratic : Nat → E) : Coefficients := Id.run do
  let mut c0 := initial.constant
  let mut c2 := initial.quadratic
  let mut c3 := initial.cubic
  for i in [:count:2] do
    let w := witness i
    let dw := witness (i+1) - w
    let l := linear i
    let dl := linear (i+1) - l
    let q := quadratic i
    let dq := quadratic (i+1) - q
    if w != 0 then c0 := c0 + w * (l + (w+1)*q)
    if dw != 0 then
      let cross := dw*dq
      c2 := c2 + dw*(dl+dw*q) + (1+w+w)*cross
      c3 := c3 + dw*cross
  return ⟨c0,c2,c3⟩

def CubicBlock.coefficients (b : CubicBlock) : Coefficients :=
  foldCoefficients ⟨0,0,0⟩ b.w.size (b.w[·]!) (b.linear[·]!) (b.quadratic[·]!)

private def CubicBlock.bindAt (b : CubicBlock) (x : E) : CubicBlock :=
  ⟨bind b.w x, bind b.linear x, bind b.quadratic x⟩

def cubicRound (i : Nat) (target : E) (jobs : Array (Task Coefficients)) : Write (E × E) := do
  let c := jobs.foldl (fun acc t => acc.add t.get) (⟨0,0,0⟩ : Coefficients)
  emitE c.constant
  emitE c.quadratic
  emitE c.cubic
  let x ← drawOne (.sumcheck .stageTwo 0 i)
  let c1 := target - c.constant - c.constant - c.quadratic - c.cubic
  return (x,c.constant + x*(c1+x*(c.quadratic+x*c.cubic)))

def cubicBlocks (rounds : Nat) (blocks : Array CubicBlock) (claim : E) (initial : Table := #[]) :
    Write (Table × E) := do
  if initial.isEmpty then absorbE claim
  let mut target := claim
  let mut point := initial
  let mut current := blocks
  for i in [initial.size:rounds] do
    if current[0]!.w.size == 1 then
      current := #[⟨current.map (·.w[0]!), current.map (·.linear[0]!), current.map (·.quadratic[0]!)⟩]
    let jobs := current.map fun b => Task.spawn fun _ => b.coefficients
    let (x,next) ← cubicRound i target jobs
    target := next
    point := point.push x
    current := (current.map fun b => Task.spawn fun _ => b.bindAt x).map (·.get)
  let final := current[0]!
  let w := final.w[0]!
  unless target == w * (final.linear[0]! + (w+(1:E))*final.quadratic[0]!) do
    throw <| IO.userError "Akita stage 2 claim mismatch"
  emitE w
  return (point,w)

def cubic (witness : ByteArray) (linear quadratic : Table) (claim : E) : Write (Table × E) := do
  let w := arrayOf linear.size fun i => if h : i < witness.size then base (decode witness[i]) else 0
  cubicBlocks linear.size.log2 #[⟨w,linear,quadratic⟩] claim

end CreateHistory.Akita
