import scripts.Create.AkitaPacking
import ProtogaLattice.Implementation.Compression.Akita.Setup.QueryPlan
import ProtogaLattice.Spec.Compression.Akita.StageThree.Protocol

namespace CreateHistory.Akita

open ProtogaLattice ProtogaLattice.Exec IVC.Lane AkitaSetupQuery Prover

private def residue (x : E) : CompressedArgument.E :=
  ⟨Fin.ofNat Params.v1Modulus x.re.toNat, Fin.ofNat Params.v1Modulus x.im.toNat⟩

private def word (x : CompressedArgument.E) : E := ⟨x.re.val.toUInt64, x.im.val.toUInt64⟩

private def powers (x : E) (n : Nat) : Table := Id.run do
  let mut power := (1 : E)
  let mut result := Array.emptyWithCapacity n
  for _ in [:n] do
    result := result.push power
    power := power * x
  return result

-- AkitaSetupQuery.Tensor.contract, leaving the setup address free.
private def accumulate (relation : Table) (i j : Nat) (weight : E) (out : Table) :
    List Axis → Table
  | [] => out.modify i (· + weight * relation[j]!)
  | axis :: axes => Id.run do
    let mut next := out
    for scalar in axis.scalars, k in [:axis.scalars.length] do
      next := accumulate relation (i + k*axis.leftStride) (j + k*axis.rightStride)
        (weight * word scalar) next axes
    return next

private def setupWeights (alpha : E) (tau1 point : Table) : IO Table := do
  let some (g, roles) := AkitaSetupQueryPlan.prepare row (tau1.map residue).toList
    | throw (IO.userError "invalid setup query plan")
  unless point.size == g.relationBits + g.relationAddressBits &&
      g.relationBits == g.setupBits && g.setupBits + g.setupIndexBits ≤ 23 do
    throw (IO.userError "wrong setup query geometry")
  let dimension := 2^g.setupBits
  let coefficients := powers alpha (dimension+1)
  let step := coefficients[dimension]!
  let relation := equality (point.extract g.setupBits point.size) (2^g.relationAddressBits)
  let mut blocks := Array.replicate (2^(23-g.setupBits)) (0 : E)
  for role in roles do
    let lanes := 2^role.laneBits
    let scale := powers step lanes
    let mut sums := Array.replicate (blocks.size / lanes) (0 : E)
    for t in role.project (residue step) do
      sums := accumulate relation t.leftOffset t.rightOffset (word t.scalar) sums t.axes
    for sum in sums, i in [:sums.size] do
      for s in scale, k in [:lanes] do
        blocks := blocks.modify (i*lanes+k) (· + s*sum)
  return arrayOf setupTable.size fun i => coefficients[i%dimension]! * blocks[i/dimension]!

private def setupRound (values weights : Table) : E × E := Id.run do
  let mut constant := (0 : E)
  let mut quadratic := (0 : E)
  for i in [:values.size:2] do
    let a := values[i]!
    let b := weights[i]!
    constant := constant + a*b
    quadratic := quadratic + (values[i+1]!-a)*(weights[i+1]!-b)
  return (constant, quadratic)

def stageThree (alpha : E) (tau1 point : Table) : Write (Table × E) := do
  let mut weights ← setupWeights alpha tau1 point
  let mut claim := (0 : E)
  for value in setupTable, weight in weights do claim := claim + weight.scale value
  let slot := AkitaStageThree.Slot.v29
  absorb ⟨(AkitaRootSponge.padded 240 slot.bytes).toArray⟩
  emitE claim
  absorbE claim
  let mut values := setupTable.map base
  let mut query := #[]
  for i in [:slot.rounds] do
    let (constant, quadratic) := setupRound values weights
    emitE constant
    emitE quadratic
    let x ← drawOne (.sumcheck .stageThree 0 i)
    let linear := claim - constant - constant - quadratic
    claim := constant + x * (linear + x*quadratic)
    query := query.push x
    values := Prover.bind values x
    weights := Prover.bind weights x
  unless claim == values[0]! * weights[0]! do throw (IO.userError "invalid setup query claim")
  emitE values[0]!
  return (query, values[0]!)

end CreateHistory.Akita
