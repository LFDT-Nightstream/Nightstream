import W24ErrorRecurrence
import Mathlib.Tactic.Eval

namespace ProtogaLattice.Akita.Fresh24.Moments

open NightstreamFPrime.Spec.Compression.Akita.Replay.FoldGroup (binomial)

structure Profile where
  n : ℕ
  ones : ℕ
  twos : ℕ
  order : ℕ

def Profile.zeros (p : Profile) := p.n - (p.ones+p.twos)

def initial (z a b : ℕ) : ℤ :=
  (binomial (z+a+b) (a+b) * binomial (a+b) a * 2^(a+b) : ℕ)

def sumTo (f : ℕ → ℤ) : ℕ → ℤ
  | 0 => f 0
  | r+1 => sumTo f r + f (r+1)

abbrev Grid := Array (Array ℤ)

def cell (g : Grid) (i j : ℕ) : ℤ := (g[i]?.getD #[])[j]?.getD 0

def insertDigit (x y : Grid) (i j t : ℕ) : ℤ :=
  if t = 0 ∨ t % 2 ≠ 0 then 0 else 2 * cell x i j + 2 * 2^t * cell y i j

def contribution (x y : Grid) (k l d : ℕ) : ℤ :=
  sumTo (fun i => sumTo (fun j =>
    (binomial k i : ℤ) * binomial l j * insertDigit x y i j (k-i+(l-j)+d)) l) k

def powerSum (x y : Grid) (z a b : ℕ) : ℕ → ℤ
  | 0 => initial z a b
  | k+1 => contribution x y k (k+1) 1

def entry (p : Profile) (x y : Grid) (a b k l : ℕ) : ℤ :=
  (if k = l then (p.n : ℤ) * powerSum x y p.zeros a b k else 0) - contribution x y k l 0

def makeGrid (p : Profile) (x y : Grid) (a b r : ℕ) : Grid :=
  ((List.range (min p.order (2*r)+1)).map fun k =>
    ((List.range (min p.order (2*r-k)+1)).map fun l =>
      if (k+l)%2 = 0 then entry p x y a b k l else 0).toArray).toArray

abbrev Layer := Array Grid
abbrev Table := Array Layer

def child (layer : Layer) (v : ℕ) := layer[v]?.getD #[]

def makeLayer (p : Profile) (layer : Layer) (r : ℕ) : Layer :=
  ((List.range (min (p.order-r) p.twos+1)).map fun v =>
    makeGrid p (child layer v) (child layer (v+1))
      (p.ones-(p.order-r-v)) (p.twos-v) r).toArray

/-- Candidate entries for the recurrence in `omitSite_eq`. Row `r` covers total degree
up to `2*r`. Column `v` removes `v` twos and `order-r-v` ones. `Verified.tables` checks
every entry used by `result_eq` against the recurrence. -/
def generate (p : Profile) : Table :=
  (List.range (p.order+1)).foldl (fun (t : Table) r =>
    t.push (makeLayer p (t.back?.getD #[]) r)) #[]

def row (t : Table) (r : ℕ) := t[r]?.getD #[]

def previous (t : Table) (r : ℕ) := if r = 0 then #[] else row t (r-1)

def check (p : Profile) (t : Table) (r : ℕ) : Bool :=
  (List.range (min (p.order-r) p.twos+1)).all fun v =>
    (List.range (min p.order (2*r)+1)).all fun k =>
      (List.range (min p.order (2*r-k)+1)).all fun l =>
        (k+l)%2 != 0 ||
          cell (child (row t r) v) k l == entry p (child (previous t r) v)
            (if v = p.twos then #[] else child (previous t r) (v+1))
            (p.ones-(p.order-r-v)) (p.twos-v) k l

def p64 : Profile := ⟨64,31,11,13⟩
def p128 : Profile := ⟨128,31,0,7⟩

end ProtogaLattice.Akita.Fresh24.Moments
