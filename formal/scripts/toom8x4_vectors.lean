import ProtogaLattice.Proofs.Ring.Rq.Toom8x4
import ProtogaLattice.Implementation.Export.Vectors.Vectors

/-!
# `pgl-toom8x4-vectors`

`lake exe pgl-toom8x4-vectors [DIR]` writes `toom8x4.json` into `DIR`, by default `../vectors/rq`,
which is the repository's `vectors/rq/` when run from `formal/`. `vectors/README.md` gives the
schema.

The preparation cases record all 210 words of one operand before multiplication.
Each dot-product case is a sum `∑_i a_i * b_i` in v1's ring with an order of accumulation of Rust's
`Toom8Products`. The recorded `dot` is `RqC`'s sum of products. The emitter checks each
`preparePieces` word against the independent field evaluation and accumulates the concrete words.
It checks the product order, the exact quotient and remainder by `2^128`, the canonical `foldWide`
residue, the paired lanes against `lazyAddPairContiguous` and the reconstructed dot product.
A failed check is an error and writes no file.

`basis` and `interpolate` are untrusted glue for `lagrangeInv` and `toom8x4Interp`, which are not
computable. The comparison with `dot` checks them on every case.
-/

namespace Toom8x4Vectors

open Lean ProtogaLattice ProtogaLattice.Params ProtogaLattice.Exec ProtogaLattice.Exec.Toom8x4
  ProtogaLattice.Export

abbrev F := ZMod v1Modulus

/-- An order of accumulation of the terms of a dot product in `Toom8Products`. -/
inductive Order
  /-- `add` on each term in turn. -/
  | flat
  /-- `add_contiguous` on each consecutive block of these sizes. -/
  | contiguous (blocks : List ℕ)
  /-- `add_pair_contiguous` on each consecutive block of these sizes, with `mask` as the second
  operand of the mask's sum. -/
  | pairContiguous (blocks : List ℕ) (mask : List R)
  /-- Each consecutive part of these sizes summed by `add` from `ZERO`, then `merge` of the parts
  in turn into `ZERO`. -/
  | merged (parts : List ℕ)

def Order.sizes : Order → Option (List ℕ)
  | .flat => none
  | .contiguous blocks | .pairContiguous blocks _ | .merged blocks => some blocks

def blocksOf {α : Type} : List ℕ → List α → List (List α)
  | [], _ => []
  | n :: ns, xs => xs.take n :: blocksOf ns (xs.drop n)

/-- The `LazySched` of one lane's products `xs` under the order. -/
def Order.sched (o : Order) (xs : List ℕ) : LazySched :=
  match o with
  | .flat => xs.foldl .add .zero
  | .contiguous blocks | .pairContiguous blocks _ => (blocksOf blocks xs).foldl .addContiguous .zero
  | .merged parts =>
    (blocksOf parts xs).foldl (fun acc part => .merge acc (part.foldl .add .zero)) .zero

/-- Concrete words in Rust's flat lane order, checked against the projective evaluations. -/
def pieces (x : R) : Except String (Array ℕ) :=
  let coefficients := zseq (x : RqC v1Modulus 64)
  (Array.range 210).mapM fun k => do
    let i := Fin.ofNat 15 (k % 105 / 7)
    let p := Fin.ofNat 7 (k % 7)
    let word := preparePieces x (if k < 105 then 0 else 1) i p
    let half := halveN 32 (if k < 105 then toZ crtR else -toZ crtR) coefficients
    let canonical := (toom8x4Eval toom8Pts toom4Pts half i p).val
    unless word < 2 ^ 64 && word % v1Modulus == canonical do
      throw s!"lane {k} prepared {word}, expected a u64 congruent to {canonical}"
    pure word

/-- The 210 `(lo, hi)` lanes of `∑_c key_c * words_c` under the order. -/
def lanes (o : Order) (key words : List (Array ℕ)) : Except String (Array (ℕ × ℕ)) :=
  (Array.range 210).mapM fun k => do
    let xs := List.zipWith (fun a b => a[k]! * b[k]!) key words
    let s := o.sched xs
    unless s.products == xs do
      throw s!"lane {k} does not consume its products in turn"
    unless s.run == (xs.sum % 2 ^ 128, xs.sum / 2 ^ 128) do
      throw s!"lane {k} is not the quotient and remainder of its exact sum"
    unless foldWide s.run.1 s.run.2 == xs.sum % v1Modulus do
      throw s!"lane {k} does not reduce to its canonical residue"
    pure s.run

/-- The 210 lane pairs of `add_pair_contiguous` on each block in turn. -/
def pairLanes (blocks : List ℕ) (key masked mask : List (Array ℕ)) : Array ((ℕ × ℕ) × (ℕ × ℕ)) :=
  (Array.range 210).map fun k =>
    let columns := (key.zip (masked.zip mask)).map fun (w, x, m) => (w[k]!, x[k]!, m[k]!)
    (blocksOf blocks columns).foldl (fun acc block => lazyAddPairContiguous acc.1 acc.2 block)
      ((0, 0), (0, 0))

/-- `poly * (b X − a)` on coefficients, lowest first. -/
def mulLinear (poly : List F) (pt : F × F) : List F :=
  List.zipWith (fun shifted kept => pt.2 * shifted - pt.1 * kept) (0 :: poly) (poly ++ [0])

/-- Column `i` of `lagrangeInv pts`: the coefficients of `∏_{j ≠ i} (b_j X − a_j)` over
`∏_{j ≠ i} (b_j u_i − a_j v_i)`. -/
def basis (pts : List (F × F)) (i : ℕ) : List F :=
  let others := pts.take i ++ pts.drop (i + 1)
  let pt := pts.getD i (0, 1)
  let denominator := (others.map fun o => o.2 * pt.1 - o.1 * pt.2).prod
  (others.foldl mulLinear [1]).map (· * denominator⁻¹)

/-- The 63 slots of `toom8x4Interp toom8Pts toom4Pts` on a half's grid. -/
def interpolate (grid : ℕ → ℕ → F) : Array F := Id.run do
  let inverse8 := (List.range 15).map (basis (List.ofFn toom8Pts))
  let inverse4 := (List.range 7).map (basis (List.ofFn toom4Pts))
  let mut poly : Array F := Array.replicate 63 0
  for t in List.range 7 do
    for j in List.range 15 do
      let mut coefficient : F := 0
      for i in List.range 15 do
        let mut block : F := 0
        for p in List.range 7 do
          block := block + (inverse4.getD p []).getD t 0 * grid i p
        coefficient := coefficient + (inverse8.getD i []).getD j 0 * block
      poly := poly.modify (4 * j + t) (· + coefficient)
  return poly

/-- The 64 coefficients that `Toom8Products::value` reads from the lanes. -/
def value (ls : Array (ℕ × ℕ)) : List ℕ :=
  let half (h : ℕ) : Array F := interpolate fun i p =>
    let lane := ls.getD (105 * h + 7 * i + p) (0, 0)
    ((foldWide lane.1 lane.2 : ℕ) : F)
  let (plus, minus) := (half 0, half 1)
  let u := foldBack 32 (toZ crtR) fun n => plus.getD n 0
  let v := foldBack 32 (-toZ crtR) fun n => minus.getD n 0
  (List.range 64).map fun k => (crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR) u v k).val

def dot (a b : List R) : R :=
  (List.zipWith (· * ·) a b).foldl (· + ·) 0

def words (x : R) : List ℕ :=
  List.ofFn fun i => (x.coeff i).val

structure Case where
  label : String
  a : List R
  b : List R
  order : Order
  /-- The largest count of wraps over the lanes, where the case pins it. -/
  wraps : Option ℕ := none

def Case.json (c : Case) : Except String Json := do
  let fail {α : Type} (reason : String) : Except String α := throw s!"{c.label}: {reason}"
  unless c.a.length == c.b.length do fail "a and b differ in length"
  if let some sizes := c.order.sizes then
    unless sizes.all (0 < ·) && sizes.sum == c.a.length do fail "the sizes do not cover the terms"
  let key ← (c.a.mapM pieces).mapError (s!"{c.label}: a " ++ ·)
  let rhs ← (c.b.mapM pieces).mapError (s!"{c.label}: b " ++ ·)
  let product := dot c.a c.b
  let ls ← (lanes c.order key rhs).mapError (s!"{c.label}: " ++ ·)
  if c.label == "two_term_minus_one_squared" then
    unless residueWord (9 * q) == q && (key ++ rhs).all (fun x => x[106]! == q) &&
        ls[106]! == (2 * q * q - 2 ^ 128, 1) do
      fail "lane 106 must accumulate two noncanonical q × q products with one carry"
  unless value ls == words product do fail "the lanes do not join to the dot product"
  if let some wraps := c.wraps then
    unless ls.foldl (fun m lane => max m lane.2) 0 == wraps do
      fail s!"the largest count of wraps is not {wraps}"
  let schedule ← match c.order with
    | .flat => pure [("kind", Json.str "flat")]
    | .contiguous blocks => pure [("kind", Json.str "contiguous"), ("blocks", toJson blocks)]
    | .merged parts => pure [("kind", Json.str "merged"), ("parts", toJson parts)]
    | .pairContiguous blocks mask => do
      unless mask.length == c.a.length do fail "a and mask differ in length"
      let maskPieces ← (mask.mapM pieces).mapError (s!"{c.label}: mask " ++ ·)
      let maskProduct := dot c.a mask
      let maskLanes ← (lanes c.order key maskPieces).mapError (s!"{c.label}: mask " ++ ·)
      unless value maskLanes == words maskProduct do fail "the mask's lanes do not join"
      unless pairLanes blocks key rhs maskPieces == ls.zip maskLanes do
        fail "the paired lanes differ from the grouped lanes"
      pure [("kind", Json.str "pair_contiguous"), ("blocks", toJson blocks), ("mask", elems mask),
        ("mask_dot", elem maskProduct)]
  pure (Json.mkObj [("label", Json.str c.label), ("a", elems c.a), ("b", elems c.b),
    ("dot", elem product), ("schedule", Json.mkObj schedule)])

/-- The theorems behind `toom8x4.json`. -/
def theorems : List String :=
  ["ProtogaLattice.Exec.RqC.zcoeff_mul",
    "ProtogaLattice.Exec.Toom8x4.LazySched.run_eq_divMod",
    "ProtogaLattice.Exec.Toom8x4.LazySched.run_eq_of_perm",
    "ProtogaLattice.Exec.Toom8x4.LazySched.u64Safe",
    "ProtogaLattice.Exec.Toom8x4.LazySched.capacity_v1",
    "ProtogaLattice.Exec.Toom8x4.lazyAddPairContiguous_eq",
    "ProtogaLattice.Exec.Toom8x4.preparePieces_lt",
    "ProtogaLattice.Exec.Toom8x4.preparePieces_cast",
    "ProtogaLattice.Exec.Toom8x4.preparePieces_halfAccum",
    "ProtogaLattice.Exec.Toom8x4.toom8x4_prepare_crt_dot_eq_sum_mul_sched"]

/-- Dot products of 1, 2, 3, 8 and 16 terms under each order. `−1` squared puts `q − 1` in both
words of every lane at points with second coordinate 1, so `n` such terms reach the largest count
of wraps, `n − 1`. -/
def cases : List Case := runGen 9 do
  let full := const (-1)
  let half := const ((q - 1) / 2)
  let fixedElements := fixed.map (·.2)
  let copies (n : ℕ) (x : R) := List.replicate n x
  pure [
    { label := "one_term_zero", a := [0], b := ← uniforms 1, order := .flat },
    { label := "one_term_one", a := [1], b := ← uniforms 1, order := .contiguous [1] },
    { label := "one_term_minus_one_squared", a := [-1], b := [-1], order := .flat, wraps := some 0 },
    { label := "one_term_all_q_minus_1", a := [full], b := [full], order := .merged [1] },
    { label := "one_term_all_half", a := [half], b := [half],
      order := .pairContiguous [1] (← uniforms 1) },
    { label := "one_term_uniform", a := ← uniforms 1, b := ← uniforms 1, order := .flat },
    { label := "two_term_minus_one_squared", a := copies 2 (-1), b := copies 2 (-1),
      order := .merged [1, 1], wraps := some 1 },
    { label := "two_term_all_q_minus_1", a := copies 2 full, b := copies 2 full,
      order := .contiguous [2] },
    { label := "two_term_uniform", a := ← uniforms 2, b := ← uniforms 2,
      order := .pairContiguous [1, 1] (← uniforms 2) },
    { label := "three_term_edges", a := [0, 1, full], b := (← uniforms 1) ++ [half, -1],
      order := .flat },
    { label := "three_term_minus_one_squared", a := copies 3 (-1), b := copies 3 (-1),
      order := .contiguous [1, 2], wraps := some 2 },
    { label := "three_term_uniform", a := ← uniforms 3, b := ← uniforms 3, order := .merged [2, 1] },
    { label := "eight_term_minus_one_squared", a := copies 8 (-1), b := copies 8 (-1),
      order := .flat, wraps := some 7 },
    { label := "eight_term_all_q_minus_1", a := copies 8 full, b := copies 8 full,
      order := .pairContiguous [3, 5] (copies 8 half) },
    { label := "eight_term_fixed", a := fixedElements.take 8, b := fixedElements.drop 5,
      order := .merged [2, 3, 3] },
    { label := "eight_term_uniform", a := ← uniforms 8, b := ← uniforms 8,
      order := .contiguous [4, 4] },
    { label := "sixteen_term_minus_one_squared", a := copies 16 (-1), b := copies 16 (-1),
      order := .merged [8, 8], wraps := some 15 },
    { label := "sixteen_term_all_q_minus_1", a := copies 16 full, b := copies 16 full,
      order := .contiguous [1, 7, 8] },
    { label := "sixteen_term_all_half", a := copies 16 half, b := copies 16 half, order := .flat },
    { label := "sixteen_term_uniform_flat", a := ← uniforms 16, b := ← uniforms 16, order := .flat },
    { label := "sixteen_term_uniform_pair", a := ← uniforms 16, b := ← uniforms 16,
      order := .pairContiguous [16] (← uniforms 16) },
    { label := "sixteen_term_uniform_merged", a := ← uniforms 16, b := ← uniforms 16,
      order := .merged [4, 4, 4, 4] }]

def prepareCases : Except String (List Json) := do
  let mixed := RqC.ofFn fun i =>
    let n : ℤ := if i.val % 3 = 0 then i.val + 1 else q / 2 - i.val
    ofInt (if i.val % 2 = 0 then n else -n)
  let inputs : List (String × R) :=
    [("zero", 0), ("unit", 1), ("all_q_minus_1", const (-1)), ("mixed", mixed)]
  inputs.mapM fun (label, x) => do
    let raw ← pieces x
    return Json.mkObj [("label", toJson label), ("operand", elem x),
      ("raw_words", toJson (raw.map toString))]

def file : Except String String := do
  let rendered ← cases.mapM Case.json
  let extra := [("prepare_cases", toJson (← prepareCases))]
  pure (render (header "toom8x4" theorems rendered.length extra) rendered)

end Toom8x4Vectors

def main (args : List String) : IO UInt32 := do
  let dir : System.FilePath ← match args with
    | [] => pure "../vectors/rq"
    | [d] => pure d
    | _ => do
      IO.eprintln "usage: pgl-toom8x4-vectors [DIR]"
      return 2
  match Toom8x4Vectors.file with
  | .error e =>
    IO.eprintln s!"pgl-toom8x4-vectors: {e}"
    return 1
  | .ok content =>
    IO.FS.createDirAll dir
    IO.FS.writeFile (dir / "toom8x4.json") content
    IO.println s!"wrote {dir / "toom8x4.json"}"
    return 0
