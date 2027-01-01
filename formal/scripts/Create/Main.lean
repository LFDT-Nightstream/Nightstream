import scripts.Create.Lookup

namespace CreateHistory.Compress

open Prover
open ProtogaLattice.Exec.Native

private def pairCount : Nat := entries * entries

private def packCodes (ws : Array Nat) : Array Nat :=
  let pair := fun i => code ws[i]! * entries + code ws[i+1]!
  arrayOf (ws.size/4) fun j => pair (4*j) * pairCount + pair (4*j+2)

@[inline] private def codeAt (quads : Array Nat) (i : Nat) : Nat :=
  let word := quads[i/4]!
  let pair := if i%4 < 2 then word / pairCount else word % pairCount
  if i%2 == 0 then pair / entries else pair % entries

private inductive Rows where
  | dense
  | running (ws : Array Nat)
  | codes (quads : Array Nat)
  | fresh (bs : ByteArray)
  | paired (indices : Array Nat)
  | packedRunning (quads : Array Nat)
  | packedFresh (indices : ByteArray)

private def Rows.size (rows : Rows) (xs : Table) : Nat :=
  match rows with
  | .dense => xs.size
  | .running ws => ws.size
  | .codes quads => 4 * quads.size
  | .fresh _ => laneSize
  | .paired indices => indices.size
  | .packedRunning quads => 2 * quads.size
  | .packedFresh indices => indices.size

@[inline] private def Rows.index (rows : Rows) (i : Nat) : Nat :=
  match rows with
  | .dense => i
  | .running ws => code ws[i]!
  | .codes quads => codeAt quads i
  | .fresh bs => min bs[i]!.toNat 2
  | .paired indices => indices[i]!
  | .packedRunning quads =>
    let packed := quads[i/2]!
    if i%2 == 0 then packed / pairCount else packed % pairCount
  | .packedFresh indices => indices[i]!.toNat

private def Rows.bindAt (rows : Rows) (xs : Table) (r : E) : Table :=
  let value := fun (a b : E) => if a == b then a else a + r * (b - a)
  match rows with
  | .dense => bind xs r
  | .paired indices =>
    if xs.isEmpty then #[] else
      arrayOf (indices.size/2) fun j => value xs[indices[2*j]!]! xs[indices[2*j+1]!]!
  | .packedRunning quads =>
    if xs.isEmpty then #[] else
      quads.map fun packed =>
        value xs[packed / pairCount]! xs[packed % pairCount]!
  | _ =>
    if xs.isEmpty then #[] else
      let pairs := xs.map fun a => xs.map (value a)
      let n := rows.size xs
      arrayOf ((n+1)/2) fun j =>
        let i := 2*j
        let left := rows.index i
        if i+1 < n then (pairs[left]!)[rows.index (i+1)]! else value xs[left]! 0

private structure WeightPair where
  leftRe : UInt64
  leftIm : UInt64
  rightRe : UInt64
  rightIm : UInt64

private instance : Inhabited WeightPair := ⟨⟨0,0,0,0⟩⟩

@[inline] private def WeightPair.unpack (p : WeightPair) : E × E :=
  (⟨p.leftRe, p.leftIm⟩, ⟨p.rightRe, p.rightIm⟩)

private structure WeightQuad where
  aRe : UInt64
  aIm : UInt64
  bRe : UInt64
  bIm : UInt64
  cRe : UInt64
  cIm : UInt64
  dRe : UInt64
  dIm : UInt64

private instance : Inhabited WeightQuad := ⟨⟨0,0,0,0,0,0,0,0⟩⟩

@[inline] private def WeightQuad.first (p : WeightQuad) : E × E :=
  (⟨p.aRe, p.aIm⟩, ⟨p.bRe, p.bIm⟩)

@[inline] private def WeightQuad.second (p : WeightQuad) : E × E :=
  (⟨p.cRe, p.cIm⟩, ⟨p.dRe, p.dIm⟩)

private structure WeightOctet where
  aRe : UInt64
  aIm : UInt64
  bRe : UInt64
  bIm : UInt64
  cRe : UInt64
  cIm : UInt64
  dRe : UInt64
  dIm : UInt64
  eRe : UInt64
  eIm : UInt64
  fRe : UInt64
  fIm : UInt64
  gRe : UInt64
  gIm : UInt64
  hRe : UInt64
  hIm : UInt64

private instance : Inhabited WeightOctet := ⟨⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩⟩

@[inline] private def WeightOctet.pair (p : WeightOctet) (i : Nat) : E × E :=
  match i with
  | 0 => (⟨p.aRe, p.aIm⟩, ⟨p.bRe, p.bIm⟩)
  | 1 => (⟨p.cRe, p.cIm⟩, ⟨p.dRe, p.dIm⟩)
  | 2 => (⟨p.eRe, p.eIm⟩, ⟨p.fRe, p.fIm⟩)
  | _ => (⟨p.gRe, p.gIm⟩, ⟨p.hRe, p.hIm⟩)

private inductive Weights where
  | dense (xs : Table)
  | pairs (xs : Array WeightPair)
  | quads (xs : Array WeightQuad)
  | octets (xs : Array WeightOctet)

private instance : Inhabited Weights := ⟨.dense #[]⟩

private def Weights.size : Weights → Nat
  | .dense xs => xs.size
  | .pairs xs => 2 * xs.size
  | .quads xs => 4 * xs.size
  | .octets xs => 8 * xs.size

@[inline] private def Weights.pair (weights : Weights) (i : Nat) : E × E :=
  match weights with
  | .dense xs => (entry xs i, entry xs (i+1))
  | .pairs xs => xs[i/2]!.unpack
  | .quads xs =>
    let p := xs[i/4]!
    if i % 4 == 0 then p.first else p.second
  | .octets xs => xs[i/8]!.pair (i / 2 % 4)

private def Weights.bindAt (weights : Weights) (r : E) : Weights :=
  let fold : E × E → E := fun (a,b) => if a == b then a else a + r * (b - a)
  match weights with
  | .dense xs => .dense (bind xs r)
  | .pairs xs => .dense (xs.map fun p => fold p.unpack)
  | .quads xs => .pairs (xs.map fun p =>
    let left := fold p.first
    let right := fold p.second
    ⟨left.re, left.im, right.re, right.im⟩)
  | .octets xs => .quads (xs.map fun p =>
    let a := fold (p.pair 0)
    let b := fold (p.pair 1)
    let c := fold (p.pair 2)
    let d := fold (p.pair 3)
    ⟨a.re, a.im, b.re, b.im, c.re, c.im, d.re, d.im⟩)

private structure Slice where
  witness : Table
  weights : Weights
  inverse : Table := #[]
  scaled : Table := #[]
  check : Table := #[]
  sum : Table := #[]
  rows : Rows := .dense
  deriving Inhabited

private def Rows.pairFresh (rows : Rows) (xs : Table) : Rows := Id.run do
  if xs.size * xs.size > 256 then return .dense
  let n := rows.size xs
  let mut indices := ByteArray.emptyWithCapacity (n/2)
  for j in [:n:2] do
    indices := indices.push (rows.index j * xs.size + rows.index (j+1)).toUInt8
  return .packedFresh indices

private def Slice.bindAt (s : Slice) (r : E) : Slice :=
  let weights := s.weights.bindAt r
  let rows := match s.rows with
    | .fresh _ | .packedFresh _ => s.rows.pairFresh s.witness
    | .codes quads => Rows.packedRunning quads
    | .running ws =>
      if ws.size == laneSize then
        Rows.paired (arrayOf (ws.size/2) fun j => code ws[2*j]! * entries + code ws[2*j+1]!)
      else Rows.dense
    | _ => Rows.dense
  let fold := fun (xs : Table) => match rows with
    | .paired _ | .packedRunning _ | .packedFresh _ =>
      xs.flatMap fun a => xs.map fun b => if a == b then a else a + r * (b - a)
    | _ => s.rows.bindAt xs r
  ⟨fold s.witness, weights, fold s.inverse, fold s.scaled,
    bind s.check r, bind s.sum r, rows⟩

private def Slice.coefficients (s : Slice) (eq blocks : Table) (xi lambda : E)
    (start : Nat := 0) (stop : Nat := laneSize) : Table := Id.run do
  let mut a : E := 0
  let mut b : E := 0
  let mut c : E := 0
  let mut d : E := 0
  let factors := if s.inverse.isEmpty then #[] else blocks.map (xi * ·)
  let size := s.rows.size s.witness
  for i in [start:min size stop:2] do
    let left := s.rows.index i
    let right := if i + 1 < size then s.rows.index (i + 1) else s.witness.size
    let w := s.witness[left]!
    let dw := entry s.witness right - w
    let (g, next) := s.weights.pair i
    let dg := next - g
    if s.inverse.isEmpty then
      a := a + w*g
      b := b + w*dg + dw*g
      c := c + dw*dg
    else
      let v := s.inverse[left]!
      let dv := entry s.inverse right - v
      let k := s.scaled[left]!
      let dk := entry s.scaled right - k
      let (check, dc) := if eq.isEmpty then
          (s.check[i]!, s.check[i+1]! - s.check[i]!)
        else
          let factor := factors[i / eq.size]!
          let j := i % eq.size
          let check := factor * eq[j]!
          (check, factor * eq[j+1]! - check)
      let m := if eq.isEmpty then s.sum[i]! else lambda
      let dm := if eq.isEmpty then s.sum[i+1]! - m else 0
      let h := k - w*v
      let dh := dk - w*dv - dw*v
      let q := dw*dv
      a := a + w*g + check*h + m*v
      b := b + w*dg + dw*g + check*dh + dc*h + m*dv + dm*v
      c := c + dw*dg + dc*dh - check*q + dm*dv
      d := d - dc*q
  return #[a,b,c,d]

private def mergeSlices (slices : Array Slice) (eq : E) (xi lambda : Table) : Slice :=
  let collect := fun (f : Slice → Table) => (slices.map fun s => entry (f s) 0).push 0
  let selectors := fun (v : Table) => arrayOf 8 fun i => if i < 3 then v[i]! else 0
  let weights := (slices.map fun s => (s.weights.pair 0).1).push 0
  ⟨collect Slice.witness, .dense weights, collect Slice.inverse, collect Slice.scaled,
    (selectors xi).map (· * eq), selectors lambda, .dense⟩

private def combine (inv : Inverses) (coeff : Table) : Table :=
  arrayOf entries fun i =>
    ((inv.map (·[i]!)).zipWith (fun v (x : E) => x.scale v) coeff).foldl (· + ·) 0

private structure MainInputs where
  running : Array Rows
  fresh : Array ByteArray
  counts : Array (Array Nat)
  evaluate : Inverses → Table → Table

private def mainSlices (w : MainInputs) (inv : Inverses) (weights : Array Weights)
    (taus : Array UInt64) (psi lambda : Table) : Array Slice := Id.run do
  let combined := combine inv psi
  let scaled := combine inv (psi.zipWith E.scale taus)
  let digits := arrayOf entries fun i => base (submod i.toUInt64 bound.toUInt64)
  let ternary := #[base 0, base 1, base (P.toUInt64 - 1)]
  let slices := weights.mapIdx fun i table =>
    if h : i < w.running.size then
      { witness := digits, weights := table, inverse := combined, scaled
        rows := w.running[i] : Slice }
    else
      { witness := ternary, weights := table, rows := .fresh w.fresh[i - w.running.size]! }
  let mut counts := #[]
  let mut g := #[]
  for hist in w.counts, k in [:3] do
    for j in [:countStride] do
      counts := counts.push (base (hist[j]?.getD 0).toUInt64)
      g := g.push (0 - lambda[k]! * entry combined j)
  return slices.push { witness := counts, weights := .dense g }

structure MainProof where
  rounds : Array Table
  point : Table
  value : E
  inverses : Table

private def proveWithWeights {σ : Type} (w : MainInputs) (inv : Inverses) (weights : Array Weights)
    (taus : Array UInt64) (psi xi lambda beta : Table) (draw : σ → Table → E × σ) (start : σ) :
    IO (MainProof × σ) := do
  unless weights.size == 6 && weights.all (·.size == laneSize) && beta.size == 27 do
    throw (IO.userError "wrong three-run weight dimensions")
  let mut slices := mainSlices w inv weights taus psi lambda
  let mut eq := equality (beta.extract 0 12) (2^12)
  let mut blocks := equality (beta.extract 12 25) (2^13)
  let mut rounds := #[]
  let mut rho := #[]
  let mut state := start
  for _ in [:25] do
    let jobs := (slices.mapIdx fun i s =>
      let size := s.rows.size s.witness
      let parts := if size ≥ 2^18 && size % 16 == 0 then
        if s.inverse.isEmpty then 2 else 8
        else 1
      let span := size / parts
      (Array.range parts).map fun j => Task.spawn fun _ =>
        s.coefficients eq blocks (entry xi i) (entry lambda i) (j*span) ((j+1)*span)).flatten
    let poly := jobs.foldl (fun p job => p.zipWith (· + ·) job.get) (Array.replicate 4 0)
    let (r, next) := draw state poly
    rounds := rounds.push poly
    rho := rho.push r
    state := next
    eq := bind eq r
    if eq.size == 1 && blocks.size > 1 then
      eq := blocks.map (eq[0]! * ·)
      blocks := #[1]
    let bound := slices.map fun s => Task.spawn fun _ => s.bindAt r
    slices := bound.map (·.get)
  let mut upper := mergeSlices slices eq[0]! xi lambda
  for _ in [:3] do
    let poly := upper.coefficients #[] #[] 0 0
    let (r, next) := draw state poly
    rounds := rounds.push poly
    rho := rho.push r
    state := next
    upper := upper.bindAt r
  return (⟨rounds, rho, upper.witness[0]!, w.evaluate inv rho⟩, state)

/-- The cubic polynomial in `CompressedArgument.Argument.mainFinal`. The low 25
coordinates fold inside each claim. The high three select the six claims and counts. -/
def proveMain {σ : Type} (w : Witnesses) (inv : Inverses) (weights : Array Table) (taus : Array UInt64)
    (psi xi lambda beta : Table) (draw : σ → Table → E × σ) (start : σ) :
    IO (MainProof × σ) :=
  let inputs := MainInputs.mk (w.running.map .running) w.fresh w.counts (inverseAt w)
  proveWithWeights inputs inv (weights.map .dense) taus psi xi lambda beta draw start

end CreateHistory.Compress
