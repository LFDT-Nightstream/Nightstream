import ProtogaLattice.Proofs.FPrime.V1
import ProtogaLattice.Implementation.Export.Vectors.LaneFsVectors
import scripts.Create.ProveColumns

namespace CreateHistory

open ProtogaLattice ProtogaLattice.Exec Circuit
attribute [local instance] Circuit.fact_nonSquare_v1

namespace Prover

abbrev Q := Params.v1Modulus
abbrev Ext := Fq2 Q 2
abbrev Statement := LaneStatement Q 2 64 17 6 19 4 3 1 4

def toWord (v : Ext) : E := ⟨v.re.val.toUInt64, v.im.val.toUInt64⟩

def ofWord (v : E) : Ext := ⟨Fin.ofNat Q v.re.toNat, Fin.ofNat Q v.im.toNat⟩

def ring (claims : Array Table) (i : Fin 10) : RqC Q 64 :=
  RqC.ofFn fun t =>
    let a := (claims[i.val / 2]!)[t.val]!
    Fin.ofNat Q (if i.val % 2 = 0 then a.re else a.im).toNat

private def freshBase (x : UInt64) : E :=
  if x == 0 then 0
  else if x == 1 then 1
  else if x == (Native.P - 1).toUInt64 then base (Native.P - 1).toUInt64
  else base x

def rounds (st : Statement) (cells : Matrices) (old : Option Witness) (fresh : Witness) :
    Array (UPoly Ext) × Table := Id.run do
  let shape := v1LaneBase (ℓz := 17) (by decide) [] ⟨0, []⟩ []
  let xof := shape.xof.toFS
  let initial := (laneStatementAbsorbs shape.xof.digest st).foldl
    (fun acc op => xof.sAbsorb acc op.1 op.2) xof.start
  let (ab, s₁) := xof.sSqueeze initial "sum/alpha" kindE 25 400
  let (bb, s₂) := xof.sSqueeze s₁ "sum/beta" kindE 6 96
  let (gb, s₃) := xof.sSqueeze s₂ "sum/gamma" kindE 1 16
  let alpha := (Array.ofFn (sampleEs Q 2 25 ab)).map toWord
  let beta := withTab (sampleEs Q 2 6 bb) id
  let gamma := toWord (sampleE Q 2 gb)
  let state := (Array.ofFn st.state).map (·.val.toUInt64)
  let carried := match old with
    | none => #[]
    | some w =>
      let lin := laneToLinC shape.idx shape.bits st.acc
      let k := Array.ofFn fun i : Fin 10 =>
        (Array.ofFn (kCoeffLC shape.idx (lin.ω i) beta)).map toWord
      w.carried cells ((Array.ofFn st.acc.r).map toWord) k
  let mut tables : Tables := ⟨fresh.digits.map freshBase, fresh.matrixRows cells state, carried⟩
  let mut transcript := s₃
  let mut scale : E := 1
  let mut polys := #[]
  let mut point := #[]
  for i in [:25] do
    let coeffs := tables.round (alpha.extract i alpha.size) scale gamma
    let p : UPoly Ext := ⟨coeffs.toList.map ofWord⟩
    let msg := encodeRound (compress 8 p)
    let (rb, tr) := xof.sSqueeze (xof.sAbsorb transcript "sum/round" msg) "sum/r" kindE 1 16
    let r := toWord (sampleE Q 2 rb)
    scale := scale * (((1 : E) - alpha[i]!) * ((1 : E) - r) + alpha[i]! * r)
    tables := tables.advance r
    transcript := tr
    polys := polys.push p
    point := point.push r
  return (polys, point)

private def byteDigits : Words :=
  arrayOf 256 fun b => if b == 255 then (Native.P - 1).toUInt64 else b.toUInt64

private def freshDigits (digits : ByteArray) (count : Nat) : Words :=
  arrayOf count fun i => byteDigits[digits[i]!.toNat]!

private def digitOffset : UInt64 := 512

private def smallWords : Words :=
  arrayOf (2 * digitOffset.toNat) fun i => i.toUInt64 - digitOffset

private def runningDigits (running : Array Nat) (count : Nat) : Words := Id.run do
  let mut digits := Array.emptyWithCapacity count
  for i in [:count] do
    let x := running[i]!.toUInt64
    let j := x + digitOffset
    if j < smallWords.size.toUInt64 then digits := digits.push smallWords[j.toNat]!
    else digits := digits.push x
  return digits

end Prover

open Prover

def prove (statement : Statement) (cells : Matrices) (spans : Array Nat)
    (running : Array Nat) (fresh : ByteArray) : IO (List UInt8) := do
  let n := ((spans.foldl (· + ·) 0 + 63) / 64) * 64
  unless cells.size == 4 && n ≤ 2^25 && n ≤ fresh.size &&
      (if statement.index == 0 then running.isEmpty else n ≤ running.size) do
    throw (IO.userError "wrong lane dimensions")
  let one := (Array.replicate 64 (0 : UInt64)).set! 0 1
  let fr : Witness := ⟨freshDigits fresh n, one, spans⟩
  let ac : Option Witness := if running.isEmpty then none else
    some ⟨runningDigits running n,
      (Array.ofFn statement.acc.u.coeff).map (·.val.toUInt64), spans⟩
  let (polys, point) := rounds statement cells ac fr
  let ys := fr.claims cells point
  let xs := ac.map fun w => w.claims cells point
  let prover : StackClaimsProverC Q 2 64 6 25 3 10 1 :=
    { sc := fun _ _ _ => ⟨#[], fun i _ => polys[i.val]?.getD 0⟩
      fresh := fun _ _ _ _ => ring ys
      acc := fun _ _ _ _ i => (xs.map fun row => ring row i).getD 0
      F := fun _ _ _ _ => 0 }
  let shape := v1LaneBase (ℓz := 17) (by decide) [] ⟨0, []⟩ []
  return laneFsProve shape.xof shape.b shape.dk.cs.degree shape.idx shape.bits statement prover

end CreateHistory
