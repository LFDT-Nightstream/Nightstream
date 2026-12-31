import scripts.Create.ProveRounds

namespace CreateHistory.Prover

open ProtogaLattice.Exec.Native

abbrev Words := Array UInt64

private def triple (x : UInt64) := addmod (addmod x x) x

private def powers : Words := Id.run do
  let mut powers : Words := #[1]
  for _ in [:41] do powers := powers.push (triple powers.back!)
  return powers

structure Witness where
  digits : Words
  slack : Words
  spans : Array Nat

private def privateColumn (c : Nat) := c == 0 || c > 8

def Witness.matrixRows (w : Witness) (cells : Matrices) (state : Words) : Array Table := Id.run do
  let mut values : Words := #[1]
  let mut lane := 0
  for c in [1:w.spans.size] do
    let width := w.spans[c]!
    let mut v : UInt64 := 0
    for j in [:width] do
      v := addmod (triple v) w.digits[lane + width - j - 1]!
    values := values.push (if privateColumn c then v else state[c-1]!)
    lane := lane + width
  let n := endRow cells
  return cells.map fun matrix => Id.run do
    let mut rows := Array.replicate n (0 : E)
    for cell in matrix do
      let t := mulmod cell.value.toUInt64 values[cell.col]!
      rows := rows.modify cell.row fun e => base (addmod e.re t)
    return rows

@[inline] private def shifted (digits : Words) (start j : Nat) : UInt64 :=
  let x := digits[start + j % 64]!
  if j % 128 < 64 then x else submod 0 x

-- LaneLayoutC.colDigC sums the shifted ring over a consecutive piece of one column.
private def addPiece (out digits : Words) (lane width : Nat) (scale : UInt64) : Words := Id.run do
  let start := lane / 64 * 64
  let lo := lane % 64
  let mut out := out
  if width == 1 && scale == 1 then
    for j in [:64] do out := out.set! j (shifted digits start (lo+j))
    return out
  let mut v : UInt64 := 0
  for i in [:width] do
    v := addmod (triple v) digits[lane + width - i - 1]!
  v := submod 0 v
  let weight := powers[width]!
  for i in [:64] do
    let j := 63 - i
    let top := mulmod weight (shifted digits start (lo+j+width))
    v := submod (addmod (triple v) (shifted digits start (lo+j))) top
    if scale == 1 then out := out.set! j v
    else out := out.modify j (addmod · (mulmod scale v))
  return out

private def Witness.column (w : Witness) (c lane : Nat) : Words := Id.run do
  if c == 0 then return w.slack
  let width := w.spans[c]!
  let first := min (64 - lane % 64) width
  let col := addPiece (Array.replicate 64 0) w.digits lane first 1
  if first == width then return col
  return addPiece col w.digits (lane + first) (width - first) powers[first]!

private def weightColumns (cells : Matrices) (rows : Table) (columns : Nat) : Array Table :=
  let jobs := cells.map fun matrix => Task.spawn fun _ => Id.run do
    let mut weights := Array.replicate columns (0 : E)
    for cell in matrix do
      if privateColumn cell.col then
        let term := rows[cell.row]!.scale cell.value.toUInt64
        weights := weights.modify cell.col (· + term)
    return weights
  jobs.map (·.get)

private def accumulate (out : Table) (row : Words) (factor : E) : Table := Id.run do
  let mut sum := out
  for i in [:64] do
    let x := row[i]!
    if x != 0 then sum := sum.modify i (· + factor.scale x)
  return sum

private def Witness.witnessClaim (w : Witness) (point : Table) : Table := Id.run do
  let weights := equality (point.extract 6 point.size) (w.digits.size / 64)
  let mut sum := Array.replicate 64 (0 : E)
  for j in [:weights.size] do
    let weight := weights[j]!
    for t in [:64] do
      let x := w.digits[j * 64 + t]!
      if x != 0 then sum := sum.modify t (· + weight.scale x)
  return sum

private def Witness.claimBlock (w : Witness) (weights : Array Table) (start stop offset : Nat) :
    Array Table := Id.run do
  let mut out := Array.replicate 4 (Array.replicate 64 (0 : E))
  let mut lane := offset
  for c in [start:stop] do
    if privateColumn c then
      let col := w.column c lane
      for l in [:4] do
        let weight := (weights[l]!)[c]!
        if weight != 0 then out := out.modify l (accumulate · col weight)
    lane := lane + w.spans[c]!
  return out

-- ProtogaLattice.Exec.laneValC, with the matrix sum grouped by column (Claims.lean).
def Witness.claims (w : Witness) (cells : Matrices) (point : Table) : Array Table := Id.run do
  let witness := Task.spawn fun _ => w.witnessClaim point
  let weights := weightColumns cells (equality point (endRow cells)) w.spans.size
  let mut jobs := #[]
  let mut lane := 0
  for start in [:w.spans.size:4096] do
    let stop := min (start + 4096) w.spans.size
    jobs := jobs.push (Task.spawn fun _ => w.claimBlock weights start stop lane)
    for c in [start:stop] do lane := lane + w.spans[c]!
  let mut out := Array.replicate 4 (Array.replicate 64 (0 : E))
  for job in jobs do
    out := out.zipWith (fun a b => a.zipWith (· + ·) b) job.get
  return #[witness.get] ++ out

@[specialize] private def dotPair (a b : Table) (word : Nat → UInt64) (i : Nat)
    (ar ai br bi : UInt64) : E × E :=
  if h : i < 64 then
    let x := word i
    if x == 0 then dotPair a b word (i+1) ar ai br bi
    else
      let left := (⟨ar, ai⟩ : E) + a[i]!.scale x
      let right := (⟨br, bi⟩ : E) + b[i]!.scale x
      dotPair a b word (i+1) left.re left.im right.re right.im
  else (⟨ar, ai⟩, ⟨br, bi⟩)
termination_by 64 - i

private def Witness.readColumn (w : Witness) (a b : Table) (c lane : Nat) : E × E :=
  if c != 0 && w.spans[c]! == 1 then
    let start := lane / 64 * 64
    let lo := lane % 64
    dotPair a b (fun j => shifted w.digits start (lo+j)) 0 0 0 0 0
  else
    let col := w.column c lane
    dotPair a b (fun j => col[j]!) 0 0 0 0 0

private def Witness.readColumns (w : Witness) (used : Array Bool) (a b : Table)
    (start stop offset : Nat) : Array (E × E) := Id.run do
  let mut reads := Array.emptyWithCapacity (stop-start)
  let mut lane := offset
  for c in [start:stop] do
    if used[c]! && privateColumn c then
      reads := reads.push (w.readColumn a b c lane)
    else
      reads := reads.push (0, 0)
    lane := lane + w.spans[c]!
  return reads

private def Witness.rowReadings (w : Witness) (cells : Matrices) (k : Array Table) :
    Table × Table := Id.run do
  let mut left := Array.replicate (endRow cells) (0 : E)
  let mut right := Array.replicate (endRow cells) (0 : E)
  for m in [:4] do
    let a := k[2 + 2*m]!
    let b := k[3 + 2*m]!
    let mut used := Array.replicate w.spans.size false
    for cell in cells[m]! do used := used.set! cell.col true
    let mut jobs := #[]
    let mut lane := 0
    for start in [:w.spans.size:4096] do
      let stop := min (start + 4096) w.spans.size
      jobs := jobs.push (Task.spawn fun _ => w.readColumns used a b start stop lane)
      for c in [start:stop] do lane := lane + w.spans[c]!
    let reads := jobs.flatMap (·.get)
    for cell in cells[m]! do
      let (x, y) := reads[cell.col]!
      let v := cell.value.toUInt64
      left := left.modify cell.row (· + x.scale v)
      right := right.modify cell.row (· + y.scale v)
  return (left, right)

private def carriedOffset : UInt64 := 512

private def smallBases : Table :=
  arrayOf (2 * carriedOffset.toNat) fun i => base (i.toUInt64 - carriedOffset)

private def carriedBase (x : UInt64) : E :=
  let i := x + carriedOffset
  if i < smallBases.size.toUInt64 then smallBases[i.toNat]! else base x

def Witness.carried (w : Witness) (cells : Matrices) (point : Table) (k : Array Table) :
    Array Carried :=
  let (left, right) := w.rowReadings cells k
  #[⟨w.digits.map carriedBase, point.extract 6 point.size, k[0]!, k[1]!⟩,
    ⟨left, point, #[1], #[0]⟩,
    ⟨right, point, #[0], #[1]⟩]

end CreateHistory.Prover
