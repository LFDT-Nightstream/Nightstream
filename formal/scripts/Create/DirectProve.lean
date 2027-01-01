import Batteries.Tactic.OpenPrivate
import scripts.Create
import scripts.Create.DirectCheck
import scripts.Create.W23Prove

namespace CreateHistory.DirectProve

open ProtogaLattice ProtogaLattice.Exec IVC Lane CompressedPrefix CompressedTranscript
open Prover
open private RegisteredLane RegisteredLane.mk uncoveredLanes check verifyOpening
  from scripts.Create.DirectCheck
open private powerCoeffs from scripts.Create.ProveRounds
open private Compress.chunk Compress.rounds from scripts.Create
attribute [local instance] Circuit.fact_nonSquare_v1

structure LaneInput where
  assembly : Assembly
  pp : State
  terminal : State
  assignment : Array Nat

private structure Run where
  lane : LaneInput
  uncovered : Array Nat
  width : Nat
  input : State

private def Run.registered (run : Run) : RegisteredLane :=
  RegisteredLane.mk run.lane.pp ⟨1, 0, run.lane.terminal⟩ run.lane.assembly run.uncovered

private def prepare (lane : LaneInput) (n : Nat) : IO Run := do
  let a := lane.assembly
  let z := lane.assignment
  unless a.cells.size == 4 && a.spans.size == z.size && z[0]? == some 1 &&
      z.all (· < Q) && Nat.clog 2 (max z.size (endRow a.cells)) == n do
    throw (IO.userError "wrong direct lane shape or assignment")
  let input := withTab (LaneCost.UpdateInput.Fresh.hash lane.pp 0 0 0 laneInitAcc) id
  let output := LaneCost.UpdateInput.Fresh.hash lane.pp 1 0 lane.terminal laneInitAcc
  unless z.extract 1 9 == (Array.ofFn (Fin.append input output)).map Fin.val do
    throw (IO.userError "direct assignment disagrees with the public transition")
  let uncovered := uncoveredLanes a
  if uncovered.isEmpty then throw (IO.userError "expected uncovered direct columns")
  return ⟨lane, uncovered, ((z.size + 2^15 - 1) / 2^15) * 2^15, input⟩

private def packedWidth (runs : Array Run) : Nat :=
  runs.foldl (fun n run => n + run.width) 0

private def pack (runs : Array Run) : IO (Array UInt64) := do
  let size := packedWidth runs
  let vars := DirectFile.live.witnessVars
  unless Nat.clog 2 size == vars do throw (IO.userError "wrong direct witness size")
  let mut witness := Array.emptyWithCapacity (2^vars)
  for run in runs do
    let endPos := witness.size + run.width
    for x in run.lane.assignment, i in [:run.lane.assignment.size] do
      witness := witness.push (if i ≤ 8 || run.lane.assembly.spans[i]! == 0 then 0 else x.toUInt64)
    for _ in [witness.size:endPos] do witness := witness.push 0
  for _ in [witness.size:2^vars] do witness := witness.push 0
  return witness

private structure Fresh where
  x : Table
  mask : Table
  rows : Array Table

private def freshTables (run : Run) : Fresh := Id.run do
  let z := run.lane.assignment
  let length := run.uncovered.back! + 1
  let mut x := Array.replicate length (0 : E)
  let mut mask := Array.replicate length (0 : E)
  for i in run.uncovered do
    x := x.set! i (base z[i]!.toUInt64)
    mask := mask.set! i 1
  let cells := run.lane.assembly.cells
  let n := endRow cells
  let tables := cells.map fun matrix => Id.run do
    let mut rows := Array.replicate n (0 : E)
    for c in matrix do
      let value := z[c.col]!.toUInt64
      if value != 0 then
        let term := if c.value == 1 then value else Native.mulmod c.value.toUInt64 value
        rows := rows.modify c.row fun e => base (Native.addmod e.re term)
    return rows
  return ⟨x, mask, tables⟩

private def Fresh.advance (t : Fresh) (r : E) : Fresh :=
  ⟨Prover.bind t.x r, Prover.bind t.mask r, t.rows.map (Prover.bind · r)⟩

private def maskCoeffs (values mask eq : Table) : Table := Id.run do
  let mut c₀ : E := 0
  let mut c₁ : E := 0
  let mut c₂ : E := 0
  let mut c₃ : E := 0
  let mut c₄ : E := 0
  for i in [:values.size:2] do
    let x := values[i]!
    let y := entry values (i + 1)
    if x != 0 || y != 0 then
      let d := y - x
      let z := x * x
      let a := x * z - x
      let b := d * (z + z + z - 1)
      let c := d * d * (x + x + x)
      let e := d * d * d
      let u := eq[i/2]! * mask[i]!
      let v := eq[i/2]! * (entry mask (i + 1) - mask[i]!)
      c₀ := c₀ + u * a
      c₁ := c₁ + u * b + v * a
      c₂ := c₂ + u * c + v * b
      c₃ := c₃ + u * e + v * c
      c₄ := c₄ + v * e
  return #[c₀, c₁, c₂, c₃, c₄]

private def rowCoeffs (a b c eq : Table) : Table := Id.run do
  let mut left : E := 0
  let mut right : E := 0
  let mut quadratic : E := 0
  for i in [:a.size:2] do
    let x := a[i]!
    let y := b[i]!
    let x' := entry a (i + 1)
    let y' := entry b (i + 1)
    let l := x * y - c[i]!
    let h := x' * y' - entry c (i + 1)
    let w := eq[i/2]!
    if l != 0 then left := left + w * l
    if h != 0 then right := right + w * h
    if x != x' && y != y' then quadratic := quadratic + w * ((x' - x) * (y' - y))
  return #[left, right - left - quadratic, quadratic]

private def quotient (tables : Array Fresh) (tail : Table) (scale gamma beta : E) : Table := Id.run do
  let mut out := Array.replicate 8 (0 : E)
  let mut factor := scale
  let size := tables.foldl (fun n t => max n (max t.x.size t.rows[0]!.size)) 0
  let eq := equality tail ((size + 1) / 2)
  for t in tables do
    let nc := maskCoeffs t.x t.mask eq
    let ab := rowCoeffs t.rows[0]! t.rows[1]! t.rows[2]! eq
    let s := powerCoeffs t.rows[3]! eq
    for j in [:8] do
      let coeff := entry nc j + gamma * (entry ab j + s[j]!)
      out := out.modify j (· + factor * coeff)
    factor := factor * beta
  return out

private def named (run : Run) (t : Fresh) (rho : Table) : Table := Id.run do
  let cells := run.lane.assembly.cells
  let split := rho.size / 2
  let width := 1 <<< split
  let lo := equality (rho.extract 0 split) width
  let hi := equality (rho.extract split rho.size) ((endRow cells + width - 1) / width)
  let mut values := #[t.x[0]!]
  for matrix in cells, row in t.rows do
    let mut v := row[0]!
    for c in matrix do
      if c.col ≤ 8 then
        let term := Native.mulmod c.value.toUInt64 run.lane.assignment[c.col]!.toUInt64
        v := v - (lo[c.row % width]! * hi[c.row / width]!).scale term
    values := values.push v
  return values

private structure Batch where
  messages : Array Table
  claims : Array Table
  rho : Table
  sponge : DirectFile.Sponge

private def fresh (runs : Array Run) (n : Nat) (start : DirectFile.Sponge) : IO Batch := do
  let (words, t) := DirectFile.squeeze start (2*n)
  let some draws := extensionValues words | throw (IO.userError "invalid fresh challenges")
  let alpha := draws.toArray.map toWord
  let (gamma, u) := DirectFile.draw t
  let (beta, v) := DirectFile.draw u
  let mut s := v
  let mut tables := runs.map freshTables
  let mut value : Ext := 0
  let mut scale : E := 1
  let mut messages := #[]
  let mut rho := #[]
  for i in [:n] do
    let q := quotient tables (alpha.extract (i+1) n) scale (toWord gamma) (toWord beta)
    let tail := q.extract 1 8
    let a := alpha[i]!
    unless q[0]! + a * tail.foldl (· + ·) 0 == toWord value do
      throw (IO.userError s!"direct fresh sum mismatch at round {i}")
    let full := DirectFile.restore (Compress.chunk 7 tail) (ofWord a) value
    let some (challenge, y, next) := DirectFile.round s value full
      | throw (IO.userError "invalid fresh sum-check round")
    let r := toWord challenge
    scale := scale * (((1 : E) - a) * ((1 : E) - r) + a * r)
    tables := tables.map (·.advance r)
    messages := messages.push tail
    rho := rho.push r
    value := y
    s := next
  return ⟨messages, runs.zipWith (fun run table => named run table rho) tables, rho, s⟩

private def weights (runs : Array Run) (points : Array Table) (omega mu : E) : Table := Id.run do
  let mut out := Array.replicate (packedWidth runs) (0 : E)
  let mut offset := 0
  let mut factor : E := 1
  for run in runs, point in points do
    let a := run.lane.assembly
    let eq := equality point (max a.spans.size (endRow a.cells))
    for j in run.uncovered do
      out := out.set! (offset + j) (factor * eq[j]!)
    let mut power := factor
    for matrix in a.cells do
      power := power * omega
      let mut prior := eq.size
      let mut weight : E := 0
      for c in matrix do
        if c.col > 8 then
          if prior != c.row then
            prior := c.row
            weight := power * eq[c.row]!
          let j := offset + c.col
          if c.value == 1 then out := out.modify j (· + weight)
          else if c.value == Params.v1Modulus - 1 then out := out.modify j (· - weight)
          else out := out.modify j (· + weight.scale c.value.toUInt64)
    factor := factor * mu
    offset := offset + run.width
  return out

@[inline] private def mainCoeffs (b : Table) (get : Nat → E) : Table := Id.run do
  let mut left : E := 0
  let mut right : E := 0
  let mut quadratic : E := 0
  for i in [:b.size:2] do
    let x := get i
    let y := if i + 1 < b.size then get (i + 1) else 0
    if x != 0 || y != 0 then
      let u := b[i]!
      let v := entry b (i + 1)
      if x != 0 then left := left + x * u
      if y != 0 then right := right + y * v
      if x != y then quadratic := quadratic + (y - x) * (v - u)
  return #[left, right - left - quadratic, quadratic]

private def bindPacked (packed : Array UInt64) (width : Nat) (r : E) : Table :=
  arrayOf (width / 2) fun i =>
    let x := packed[2*i]!
    let y := packed[2*i+1]!
    if x == y then base x else base x + r.scale (Native.submod y x)

private structure Main where
  messages : Array Table
  point : Table
  value : E
  session : List UInt8

private def mainCheck (runs : Array Run) (points claims : Array Table) (packed : Array UInt64)
    (start : DirectFile.Sponge) : IO Main := do
  let values := claims.toList.map (fun row => row.toList.map ofWord)
  let absorbed := values.foldl (fun s vs => Circuit.absorbS s (vs.flatMap Circuit.eElems)) start
  let (omega, t) := DirectFile.draw absorbed
  let (mu, u) := DirectFile.draw t
  let mut value := DirectFile.evaluate (values.map (DirectFile.evaluate · omega)) mu
  let mut w : Table := #[]
  let mut g := weights runs points (toWord omega) (toWord mu)
  let mut messages := #[]
  let mut point := #[]
  let mut s := u
  for i in [:DirectFile.live.witnessVars] do
    let q := if i == 0 then mainCoeffs g (fun j => base packed[j]!) else mainCoeffs g (fun j => w[j]!)
    let some (challenge, y, next) := DirectFile.round s value (q.toList.map ofWord)
      | throw (IO.userError s!"direct main sum mismatch at round {i}")
    let r := toWord challenge
    messages := messages.push #[q[0]!, q[2]!]
    point := point.push r
    w := if i == 0 then bindPacked packed g.size r else Prover.bind w r
    g := Prover.bind g r
    value := y
    s := next
  unless w[0]! * g[0]! == toWord value do throw (IO.userError "invalid direct main terminal")
  let words := (DirectFile.squeeze (Circuit.absorbS s (Circuit.eElems (ofWord w[0]!))) 4).1
  let session := "ProtogaLattice/v1/compress/akita".toUTF8.data.toList ++
    words.flatMap (fun x => wordBytes 8 x.val)
  return ⟨messages, point, w[0]!, session⟩

def prove (lanes : Fin 3 → LaneInput) : IO ByteArray := do
  let some key := Key.read key30Bytes | throw (IO.userError "invalid direct key")
  let [n, m] := DirectFile.live.rounds | throw (IO.userError "expected two live batches")
  let a ← prepare (lanes 0) n
  let b ← prepare (lanes 1) n
  let c ← prepare (lanes 2) m
  let runs := #[a, b, c]
  let packed ← pack runs
  let (bytes, openW23) ← Akita.commitW23 packed
  let cm ← Compress.blobOf bytes
  unless cm.1.val == DirectFile.live.commitmentBytes do throw (IO.userError "wrong W23 commitment size")
  if valid : DirectFile.valid23 cm.2.val = true then
    let words := runs.toList.map fun run =>
      DirectFile.runWords run.lane.pp ⟨1, 0, run.lane.terminal⟩ run.input
    let start := DirectFile.start DirectFile.live key words bytes
    let wasm ← fresh #[a, b] n start
    let interleaving ← fresh #[c] m wasm.sponge
    let messages := wasm.messages ++ interleaving.messages
    let claims := wasm.claims ++ interleaving.claims
    let points := #[wasm.rho, wasm.rho, interleaving.rho]
    let result ← mainCheck runs points claims packed interleaving.sponge
    let opening ← openW23 result.session result.point result.value
    let file : DirectFile.File 3 DirectFile.live DirectFile.valid23 := {
      input := ![a.input, b.input, c.input]
      fresh := fun i => Compress.chunk 7 messages[i.val]!
      named := fun i => Compress.chunk 5 claims[i.val]!
      witnessCommitment := ⟨cm, valid⟩
      main := ← Compress.rounds 2 result.messages
      witnessValue := ofWord result.value
      opening := ← Compress.blobOf opening }
    let codec := DirectFile.codec 3 DirectFile.live DirectFile.valid23
    let proof := DirectFile.header ++ codec.encode file
    let registered := ![a.registered, b.registered, c.registered]
    let (submitted, replay) ← IO.ofExcept (check registered proof)
    unless replay.session == result.session && replay.rho == result.point.toList.map ofWord do
      throw (IO.userError "direct opening disagrees with transcript replay")
    unless verifyOpening replay.session submitted.witnessCommitment.val.2.val replay.rho
        submitted.witnessValue submitted.opening.2.val do
      throw (IO.userError "direct W23 opening rejected")
    return ⟨proof.toArray⟩
  throw (IO.userError "invalid W23 commitment")

end CreateHistory.DirectProve
