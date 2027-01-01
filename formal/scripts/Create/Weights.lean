import scripts.Create.FPrime
import scripts.Create.KeyCommit
import scripts.Create.ProveWord

namespace CreateHistory.Compress

open CreateHistory.Prover ProtogaLattice.Exec.Native

structure Claim where
  point : Table
  assembly : Assembly

structure Challenges where
  taus : Array UInt64
  omega : E
  delta : E
  mu : E
  psi : Table
  xi : Table
  lambda : Table
  beta : Table

structure PreparedKey where
  folded : Table
  rowPoint : Table
  scale : E

private def powersOf (x : E) (n : Nat) : Table := Id.run do
  let mut powers := Array.emptyWithCapacity n
  let mut power := (1 : E)
  for _ in [:n] do
    powers := powers.push power
    power := power * x
  return powers

private def inverse (x : E) : IO E := do
  let sq := mulmod x.im x.im
  let mut baseNorm := submod (mulmod x.re x.re) (addmod sq sq)
  if baseNorm == 0 then throw (IO.userError "zero compression denominator")
  let mut normInv := (1 : UInt64)
  for i in [:64] do
    if (P - 2).testBit i then normInv := mulmod normInv baseNorm
    baseNorm := mulmod baseNorm baseNorm
  return ⟨mulmod x.re normInv, submod 0 (mulmod x.im normInv)⟩

private def rowCoordinates (omega : E) : IO (Table × E) := do
  let mut power := omega
  let mut scale := (1 : E)
  let mut point := #[]
  for _ in [:5] do
    let factor := 1 + power
    point := point.push (power * (← inverse factor))
    scale := scale * factor
    power := power * power
  return (point, scale)

private abbrev PushOctet (α : Type) := Array α → E → E → E → E → E → E → E → E → Array α

@[specialize] private def foldedKey {α : Type} (capacity : Nat)
    (push : PushOctet α) (powers : Table) : Array α :=
  let seeds := arrayOf 17 keyRowSeed
  let jobs := arrayOf 32 fun shard => Task.spawn fun _ => Id.run do
    let mut result := Array.emptyWithCapacity (capacity / 32)
    for j in [shard * 2^14 : (shard + 1) * 2^14] do
      let mut block := Array.replicate 64 (0 : E)
      for seed in seeds, weight in powers do
        for value in keyColumn seed j, i in [:64] do
          block := block.modify i (· + weight.scale value)
      for i in [:64:8] do
        result := push result block[i]! block[i+1]! block[i+2]! block[i+3]!
          block[i+4]! block[i+5]! block[i+6]! block[i+7]!
    return result
  jobs.flatMap (·.get)

private def columnWeights (claim : Claim) (omega : Table) : Table := Id.run do
  let cells := claim.assembly.cells
  let rows := equality claim.point (endRow cells)
  let mut result := Array.replicate claim.assembly.spans.size (0 : E)
  for matrix in cells, i in [:4] do
    let power := omega[18 + i]!
    for cell in matrix do
      if cell.col > 8 then
        let term := (power * rows[cell.row]!).scale cell.value.toUInt64
        result := result.modify cell.col (· + term)
  return result

private def threes : Array UInt64 := Id.run do
  let mut result := #[]
  let mut x := (1 : UInt64)
  for _ in [:41] do
    result := result.push x
    x := addmod (addmod x x) x
  return result

private def wrapFactor (delta : E) : E := Id.run do
  let mut power := delta
  for _ in [:6] do power := power * power
  return 1 + power

private def negacyclicShiftEvaluations (delta wrap : E) (coefficients : Table) : Table := Id.run do
  let mut value := (0 : E)
  for i in [:64] do value := coefficients[63 - i]! + delta * value
  let mut lanes := Array.emptyWithCapacity 64
  for i in [:64] do
    lanes := lanes.push value
    value := delta * value - wrap * coefficients[63 - i]!
  return lanes

@[specialize] private def claimWeights {α : Type} (capacity : Nat) (push : PushOctet α)
    (extract : Array α → Nat → Nat → Table) (claim : Claim) (omega : Table)
    (folded : Array α) (mu delta : E) : Array α := Id.run do
  let wrap := wrapFactor delta
  let low := equality (claim.point.extract 0 6) 64
  let mut high := equality (claim.point.extract 6 25) (2^19)
  let eval := negacyclicShiftEvaluations delta wrap (arrayOf 64 fun i => if i == 0 then low[0]! else 0 - low[64-i]!)
  let mut columns := columnWeights claim omega
  let spans := claim.assembly.spans
  let mut weights := Array.emptyWithCapacity capacity
  let mut col := 1
  let mut digit := 0
  for j in [:2^19] do
    let mut coefficients := extract folded (64*j) (64*j+64)
    let first := col
    for lane in [:64] do
      if col == spans.size then break
      let term := columns[col]!.scale threes[digit]!
      if lane == 0 then
        coefficients := coefficients.modify 0 (· + term)
      else
        coefficients := coefficients.modify (64-lane) (· - term)
      digit := digit + 1
      if digit == spans[col]! then
        col := col + 1
        digit := 0
    for consumed in [first:col] do
      columns := columns.set! consumed 0
    let (factor, rest) := high.swapAt! j 0
    high := rest
    let evaluation := omega[17]! * factor
    let values := negacyclicShiftEvaluations delta wrap coefficients
    let weight := fun i => mu * (values[i]! + evaluation * eval[i]!)
    for i in [:64:8] do
      weights := push weights (weight i) (weight (i+1)) (weight (i+2)) (weight (i+3))
        (weight (i+4)) (weight (i+5)) (weight (i+6)) (weight (i+7))
  return weights

@[specialize] private def prepareWith {α : Type} (capacity : Nat) (push : PushOctet α)
    (extract : Array α → Nat → Nat → Table) (claims : Array Claim) (ch : Challenges) :
    IO (Array (Array α) × Array α × Table × E) := do
  unless claims.size == 6 && claims.all (fun claim => claim.point.size == 25 &&
      claim.assembly.cells.size == 4 && claim.assembly.spans[0]? == some 0) do
    throw (IO.userError "expected six v1 create claims")
  let (rowPoint, scale) ← rowCoordinates ch.omega
  let omega := powersOf ch.omega 22
  let folded := foldedKey capacity push omega
  let jobs := claims.zipWith (fun claim mu =>
    Task.spawn fun _ => claimWeights capacity push extract claim omega folded mu ch.delta) (powersOf ch.mu 6)
  return (jobs.map (·.get), folded, rowPoint, scale)

/-- The three running claims precede the three fresh claims. Each occupies one 25-variable cube.
The returned weights cover the commitment, witness evaluation and private matrix terms. -/
def prepare (claims : Array Claim) (ch : Challenges) : IO (Array Table × PreparedKey) := do
  let (weights, folded, rowPoint, scale) ← prepareWith (2^25) (fun xs a b c d e f g h =>
    (((((((xs.push a).push b).push c).push d).push e).push f).push g).push h)
    (fun xs start stop => xs.extract start stop) claims ch
  return (weights, ⟨folded, rowPoint, scale⟩)

structure KeyFactors where
  form : Table
  blocks : Table
  lanes : Table
  keyPart : E

private def dotProduct (a b : Table) : E := Id.run do
  let mut result := (0 : E)
  for x in a, y in b do result := result + x * y
  return result

def keyFactors (ch : Challenges) (rho folded : Table) : IO KeyFactors := do
  unless rho.size == 28 && folded.size == 2^25 do
    throw (IO.userError "invalid key cube")
  let form := negacyclicShiftEvaluations ch.delta (wrapFactor ch.delta) (equality (rho.extract 0 6) 64)
  let selectors := equality (rho.extract 25 28) 6
  let coefficient := dotProduct selectors (powersOf ch.mu 6)
  let blocks := (equality (rho.extract 6 25) (2^19)).map (· * coefficient)
  let mut lanes := Array.replicate 64 (0 : E)
  for block in blocks, j in [:blocks.size] do
    for i in [:64] do
      lanes := lanes.modify i (· + block * folded[64*j+i]!)
  return ⟨form, blocks, lanes, dotProduct form lanes⟩

structure KeyProof where
  rounds : Array Table
  point : Table
  value : E

private def productRound (a b : Table) : Table := Id.run do
  let mut c0 := (0 : E)
  let mut c1 := (0 : E)
  let mut c2 := (0 : E)
  for i in [:a.size:2] do
    let x := a[i]!
    let y := b[i]!
    let dx := a[i+1]! - x
    let dy := b[i+1]! - y
    c0 := c0 + x * y
    c1 := c1 + x * dy + dx * y
    c2 := c2 + dx * dy
  return #[c0, c1, c2]

def keyProduct {σ : Type} (draw : σ → Table → E × σ) (state : σ)
    (prepared : PreparedKey) (factors : KeyFactors) : IO (KeyProof × σ) := do
  let mut transcript := state
  let mut rounds := #[]
  let mut point := #[]
  let mut claim := factors.keyPart
  let mut values := factors.lanes
  let mut weights := factors.form
  for i in [:25] do
    if i == 6 then
      let eq := equality point 64
      let weight := dotProduct eq factors.form
      weights := factors.blocks.map (· * weight)
      values := arrayOf (2^19) fun j =>
        dotProduct eq (prepared.folded.extract (64*j) (64*j+64))
    let coeffs := productRound values weights
    unless coeffs[0]! + coeffs[0]! + coeffs[1]! + coeffs[2]! == claim do
      throw (IO.userError s!"invalid key sum-check round {i}")
    let (x, next) := draw transcript coeffs
    transcript := next
    rounds := rounds.push coeffs
    point := point.push x
    claim := coeffs[0]! + x * (coeffs[1]! + x * coeffs[2]!)
    values := Prover.bind values x
    weights := Prover.bind weights x
  unless claim == values[0]! * weights[0]! do throw (IO.userError "invalid final key product")
  let output := values[0]! * (← inverse prepared.scale)
  return (⟨rounds, point ++ prepared.rowPoint, output⟩, transcript)

end CreateHistory.Compress
