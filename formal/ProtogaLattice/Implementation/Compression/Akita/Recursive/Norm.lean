import ProtogaLattice.Proofs.Compression.Akita.Matrix.SparseGroup

/-!
# Fixed-point rejection in Akita's recursive sparse challenge pools

Akita d50f700, `akita-challenges/src/sampler/op_norm.rs::{build_tables,decide_frequency}`.
The D64 and D128 policies use the same 48-bit integer coordinates. Each frequency must
satisfy the native upper bound, including the table's computed rounding error.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveNorm

abbrev Interval := Int × Int

def ceilDiv (a b : Int) : Int := -((-a) / b)

def arctanInv (x : Nat) : Interval := Id.run do
  let mut s : Int := 0
  let mut terms : Int := 0
  for n in [:32] do
    let v : Int := ((2^61 : Nat) / ((2*n+1) * x^(2*n+1)) : Nat)
    if v = 0 then break
    s := if n % 2 = 0 then s+v else s-v
    terms := terms+1
  return (s-(terms+1),s+(terms+1))

def piBounds : Interval :=
  let a := arctanInv 5
  let b := arctanInv 239
  (16*a.1-4*b.2,16*a.2-4*b.1)

def product (a b : Interval) : Interval :=
  (a.1*b.1 / 2^61,ceilDiv (a.2*b.2) (2^61))

def taylor (x : Interval) (odd : Bool) : Interval := Id.run do
  let square := product x x
  let mut power := if odd then x else (2^61,2^61)
  let mut sum := power
  let mut factorial : Int := 1
  for i in [1:13] do
    let j : Int := 2*i + odd.toNat
    power := product power square
    factorial := factorial*(j-1)*j
    let lo := power.1 / factorial
    let hi := ceilDiv power.2 factorial
    sum := if i % 2 = 1 then (sum.1-hi,sum.2-lo) else (sum.1+lo,sum.2+hi)
  let j : Int := 25+odd.toNat
  let error := ceilDiv (product power square).2 (factorial*j*(j+1))
  return (sum.1-error,sum.2+error)

def roundEntry (a : Interval) (neg : Bool) : Int × Nat :=
  let (left,right) := if neg then (-a.2,-a.1) else a
  let lo := left / 2^13
  let hi := ceilDiv right (2^13)
  let entry := (lo+hi)/2
  (entry,(max (entry-lo) (hi-entry)).toNat)

structure Table where
  roots : Array (Int × Int)
  error : Nat

def table (d : Nat) : Table := Id.run do
  let octant := (List.range (d/4+1)).toArray.map fun (i : Nat) =>
    let x : Interval := (piBounds.1*i/d,ceilDiv (piBounds.2*i) d)
    (taylor x false,taylor x true)
  let mut roots := #[]
  let mut error := 0
  for i in [:2*d] do
    let lower := if i > d then 2*d-i else i
    let upper := if lower > d/2 then d-lower else lower
    let swap := upper > d/4
    let j := if swap then d/2-upper else upper
    let (c,s) := octant[j]!
    let re := roundEntry (if swap then s else c) (lower > d/2)
    let im := roundEntry (if swap then c else s) (i > d)
    roots := roots.push (re.1,im.1)
    error := max error (max re.2 im.2)
  return ⟨roots,error⟩

def accepts (t : Table) (threshold : Nat) (support : List (Nat × Int)) : Bool :=
  let r : Int := t.error * (support.map (fun e => e.2.natAbs)).sum
  (List.range (t.roots.size / 4)).all fun k =>
    let (re,im) := support.foldl (fun acc (j,c) =>
      let (x,y) := t.roots[((2*k+1)*j) % t.roots.size]!
      (acc.1+c*x,acc.2+c*y)) ((0,0) : Int × Int)
    decide (re^2+im^2+2*r*(re.natAbs+im.natAbs : Nat)+2*r^2 ≤ (threshold : Int)^2 * 2^96)

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveNorm
