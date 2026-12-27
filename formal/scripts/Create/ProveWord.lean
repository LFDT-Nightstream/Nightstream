import ProtogaLattice.Foundations.Ring.Rq.Native
import scripts.Create.Types

namespace CreateHistory.Prover

open ProtogaLattice.Exec.Native

structure E where
  re : UInt64
  im : UInt64
  deriving Inhabited, BEq

@[inline] def base (a : UInt64) : E := ⟨a, 0⟩

@[inline] def E.add (a b : E) : E := ⟨addmod a.re b.re, addmod a.im b.im⟩

@[inline] def E.sub (a b : E) : E := ⟨submod a.re b.re, submod a.im b.im⟩

@[inline] def E.mul (a b : E) : E :=
  let c := mulmod a.im b.im
  ⟨addmod (mulmod a.re b.re) (addmod c c), addmod (mulmod a.re b.im) (mulmod a.im b.re)⟩

@[inline] def E.scale (a : E) (b : UInt64) : E := ⟨mulmod a.re b, mulmod a.im b⟩

instance : Add E := ⟨E.add⟩
instance : Sub E := ⟨E.sub⟩
instance : Mul E := ⟨E.mul⟩
instance : Zero E := ⟨base 0⟩
instance : One E := ⟨base 1⟩

abbrev Table := Array E

def equality (point : Array E) (length : Nat) : Table := Id.run do
  let mut values : Table := #[1]
  for i in [:point.size] do
    let j := point.size - 1 - i
    let bound := (length + (1 <<< j) - 1) >>> j
    let mut next := Array.emptyWithCapacity bound
    for w in values do
      let right := w * point[j]!
      next := next.push (w - right)
      if next.size < bound then next := next.push right
    values := next
  return values

@[inline] def entry (xs : Table) (i : Nat) := xs[i]?.getD 0

def bind (xs : Table) (x : E) : Table := Id.run do
  let mut result := Array.emptyWithCapacity ((xs.size + 1) / 2)
  for i in [:xs.size:2] do
    let a := xs[i]!
    let b := entry xs (i + 1)
    result := result.push (if a == b then a else a + x * (b - a))
  return result

def endRow (cells : Matrices) : Nat :=
  cells.foldl (fun n mat => max n (mat.back?.map (·.row + 1) |>.getD 0)) 0

@[inline] def arrayOf {α : Type} (n : Nat) (f : Nat → α) : Array α := Id.run do
  let mut result := Array.emptyWithCapacity n
  for i in [:n] do result := result.push (f i)
  return result

end CreateHistory.Prover
