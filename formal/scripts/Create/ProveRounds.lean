import scripts.Create.ProveWord

namespace CreateHistory.Prover

open ProtogaLattice.Exec.Native

private def normCoeffs (digits point : Table) : Table := Id.run do
  let pairs := (digits.size + 1) / 2
  let split := point.size / 2
  let width := 1 <<< split
  let lo := equality (point.extract 0 split) (min pairs width)
  let hi := equality (point.extract split point.size) ((pairs + width - 1) / width)
  let mut c₀ : E := 0
  let mut c₁ : E := 0
  let mut c₂ : E := 0
  let mut c₃ : E := 0
  for i in [:digits.size:2] do
    let x := digits[i]!
    let y := entry digits (i + 1)
    if x != 0 || y != 0 then
      let d := y - x
      let z := x * x
      let j := i / 2
      let w := lo[j % width]! * hi[j / width]!
      c₀ := c₀ + w * (x * z - x)
      if d != 0 then
        let u := w * d
        let v := u * d
        c₁ := c₁ + u * (z + z + z - 1)
        c₂ := c₂ + v * x
        c₃ := c₃ + v * d
  return #[c₀, c₁, c₂ + c₂ + c₂, c₃]

private def productCoeffs (a b : Table) (subtract weights : Table := #[]) : Table := Id.run do
  let mut c₀ : E := 0
  let mut c₁ : E := 0
  let mut c₂ : E := 0
  for i in [:a.size:2] do
    let x := a[i]!
    let y := b[i]!
    let dx := entry a (i + 1) - x
    let dy := entry b (i + 1) - y
    let u := entry subtract i
    let du := entry subtract (i + 1) - u
    let z := x * y - u
    let k := x * dy + y * dx - du
    let l := dx * dy
    if weights.isEmpty then
      c₀ := c₀ + z
      c₁ := c₁ + k
      c₂ := c₂ + l
    else
      let w := weights[i/2]!
      c₀ := c₀ + z * w
      c₁ := c₁ + k * w
      c₂ := c₂ + l * w
  return #[c₀,c₁,c₂]

private def powerCoeffs (s eq : Table) : Table := Id.run do
  let mut out := Array.replicate 8 (0 : E)
  for i in [:s.size:2] do
    let x := s[i]!
    let y := entry s (i + 1)
    if x != 0 || y != 0 then
      let d := y - x
      let x2 := x * x
      let x3 := x * x2
      let x4 := x2 * x2
      let d2 := d * d
      let d3 := d * d2
      let d4 := d2 * d2
      let u := x4 * eq[i/2]!
      let v := d4 * eq[i/2]!
      for a in #[u, v], j in [:2] do
        let k := j * 4
        out := out.modify k (· + a * x3)
        out := out.modify (k+1) (· + a * (x2 * d))
        out := out.modify (k+2) (· + a * (x * d2))
        out := out.modify (k+3) (· + a * d3)
  return out.zipWith E.scale #[1, 7, 21, 35, 35, 21, 7, 1]

-- laneVPoly uses the two base-field coordinates of the carried equality table.
-- Its two factors occupy disjoint coordinates until the six coefficient rounds finish.
structure Carried where
  values : Table
  point : Table
  left : Table
  right : Table

private def Carried.coeffs (p : Carried) : Table := Id.run do
  let n := p.left.size
  let count := (p.values.size + 1) / 2 * 2
  let hi := equality p.point ((count + n - 1) / n)
  let weight := fun (i : Nat) =>
    let e := entry hi (i / n)
    let j := i % n
    p.left[j]!.scale e.re + p.right[j]!.scale e.im
  let mut atZero : E := 0
  let mut atOne : E := 0
  let mut quadratic : E := 0
  for i in [:p.values.size:2] do
    let x := p.values[i]!
    let y := entry p.values (i + 1)
    if x != 0 || y != 0 then
      let a := weight i
      let b := weight (i + 1)
      atZero := atZero + x * a
      atOne := atOne + y * b
      quadratic := quadratic + (y - x) * (b - a)
  return #[atZero, atOne - atZero - quadratic, quadratic]

private def Carried.advance (p : Carried) (r : E) : Carried := Id.run do
  let values := bind p.values r
  if p.left.size > 1 then
    return { p with values, left := bind p.left r, right := bind p.right r }
  let x := p.point[0]!
  let a := (1 : E) - r + (r + r - 1).scale x.re
  let b := (r + r - 1).scale x.im
  let l := p.left[0]!
  let h := p.right[0]!
  return ⟨values, p.point.extract 1 p.point.size, #[l * a + h * b], #[h * a + l * (b + b)]⟩

structure Tables where
  digits : Table
  rows : Array Table
  carried : Array Carried

def Tables.advance (ts : Tables) (r : E) : Tables :=
  ⟨bind ts.digits r, ts.rows.map (bind · r), ts.carried.map (·.advance r)⟩

def Tables.round (ts : Tables) (alpha : Array E) (scale gamma : E) : Table := Id.run do
  let point := alpha.extract 1 alpha.size
  let digits := ts.digits
  let norm := Task.spawn fun _ => normCoeffs digits point
  let columns := ts.carried
  let carried := Task.spawn fun _ => columns.map Carried.coeffs
  let eq := equality point ((max ts.rows[0]!.size ts.rows[3]!.size + 1) / 2)
  let ab := productCoeffs ts.rows[0]! ts.rows[1]! ts.rows[2]! eq
  let s := powerCoeffs ts.rows[3]! eq
  let nc := norm.get
  let mut polys := Array.replicate 9 (0 : E)
  let l := scale * ((1 : E) - alpha[0]!)
  let h := scale * alpha[0]! - l
  for j in [:8] do
    let coeff := entry nc j + gamma * (entry ab j + s[j]!)
    polys := polys.modify j (· + l * coeff)
    polys := polys.modify (j+1) (· + h * coeff)
  for acc in carried.get do
    for j in [:3] do
      polys := polys.modify j (· + gamma * gamma * acc[j]!)
  return polys

end CreateHistory.Prover
