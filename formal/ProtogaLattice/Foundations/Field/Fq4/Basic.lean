import ProtogaLattice.Foundations.Field.Fq2.Basic

/-!
# The executable field `F_{q^4} = F_{q^2}[v]/(v^2 − u)`

Roadmap of variant R, unit U2. The compiled accumulation verifier
(`Spec.Accumulation.Hash.Compiled`) draws its challenges from a field `K` of degree 4 over `F_q`.
`Fq4 q r` holds `a + b v`, with `v^2 = u` and `u^2 = r`, by its coordinates `a, b` in
`Fq2 q r` of `Foundations.Field.Fq2.Basic`. So `v^4 = r` and `Fq4 q r` is `F_q[v]/(v^4 − r)` on the
basis `1, u, v, u v`, that is `1, v^2, v, v^3`. Like `Foundations.Field.Fq2.Basic`, this module imports
nothing beyond Lean's core. `Foundations.Field.Fq4.Field` proves that for a prime `q`, a non-square
`r` modulo `q` and `u` not a square in `Fq2 q r`, these operations form a field.

* `Fq2.root` is `u`, and `Fq2.mulRoot` is `u · (a + b u) = r b + a u`.
* `(a + b v)(c + d v) = (a c + u b d) + (a d + b c) v`.
* `(a + b v)⁻¹ = (a − b v) · n⁻¹` with `n = a^2 − u b^2` in `Fq2 q r`, so `0⁻¹ = 0`.
* `coord` lists the coordinates over `F_q` in the order `1, u, v, u v`.
* `scale` and `scaleE` multiply by an element of `F_q` and of `Fq2 q r`.
-/

namespace ProtogaLattice.Exec

/-- An element `a + b v` of `F_{q^2}[v]/(v^2 − u)`, by its coordinates `a, b` in `Fq2 q r`. -/
structure Fq4 (q r : Nat) where
  lo : Fq2 q r
  hi : Fq2 q r
  deriving DecidableEq

namespace Fq2

variable {q r : Nat} [NeZero q]

/-- The root `u = 0 + 1 u` of `X^2 − r`. -/
def root : Fq2 q r :=
  ⟨0, 1⟩

/-- `u · (a + b u) = r b + a u`. -/
def mulRoot (x : Fq2 q r) : Fq2 q r :=
  ⟨Fin.ofNat q r * x.im, x.re⟩

end Fq2

namespace Fq4

variable {q r : Nat} [NeZero q]

instance : Zero (Fq4 q r) := ⟨⟨0, 0⟩⟩

instance : One (Fq4 q r) := ⟨⟨1, 0⟩⟩

/-- The sum. -/
def add (x y : Fq4 q r) : Fq4 q r :=
  ⟨x.lo + y.lo, x.hi + y.hi⟩

/-- The difference. -/
def sub (x y : Fq4 q r) : Fq4 q r :=
  ⟨x.lo - y.lo, x.hi - y.hi⟩

/-- `(a + b v)(c + d v) = (a c + u b d) + (a d + b c) v`. -/
def mul (x y : Fq4 q r) : Fq4 q r :=
  ⟨x.lo * y.lo + (x.hi * y.hi).mulRoot, x.lo * y.hi + x.hi * y.lo⟩

instance : Add (Fq4 q r) := ⟨add⟩

instance : Neg (Fq4 q r) := ⟨fun x => ⟨-x.lo, -x.hi⟩⟩

instance : Sub (Fq4 q r) := ⟨sub⟩

instance : Mul (Fq4 q r) := ⟨mul⟩

instance : SMul Nat (Fq4 q r) := ⟨fun n x => ⟨n • x.lo, n • x.hi⟩⟩

instance : SMul Int (Fq4 q r) := ⟨fun n x => ⟨n • x.lo, n • x.hi⟩⟩

instance : NatCast (Fq4 q r) := ⟨fun n => ⟨n, 0⟩⟩

instance : IntCast (Fq4 q r) := ⟨fun n => ⟨n, 0⟩⟩

/-- `x^n` by `n` multiplications. -/
def npow : Nat → Fq4 q r → Fq4 q r
  | 0, _ => 1
  | n + 1, x => npow n x * x

instance : Pow (Fq4 q r) Nat := ⟨fun x n => npow n x⟩

/-- `a^2 − u b^2`, the norm of `a + b v` over `Fq2 q r`. -/
def norm (x : Fq4 q r) : Fq2 q r :=
  x.lo * x.lo - (x.hi * x.hi).mulRoot

/-- `(a + b v)⁻¹ = (a − b v) · (a^2 − u b^2)⁻¹`. -/
instance : Inv (Fq4 q r) := ⟨fun x => ⟨x.lo * x.norm⁻¹, -(x.hi * x.norm⁻¹)⟩⟩

/-- The element `c + 0 v` of `Fq2 q r`. -/
def ofE (c : Fq2 q r) : Fq4 q r :=
  ⟨c, 0⟩

/-- The coordinates over `F_q` on the basis `1, u, v, u v`. -/
def coord (x : Fq4 q r) (i : Fin 4) : Fin q :=
  if i.val = 0 then x.lo.re else if i.val = 1 then x.lo.im else if i.val = 2 then x.hi.re
  else x.hi.im

/-- `c · x` for `c` in `F_q`, on the four coordinates. -/
def scale (c : Fin q) (x : Fq4 q r) : Fq4 q r :=
  ⟨⟨c * x.lo.re, c * x.lo.im⟩, ⟨c * x.hi.re, c * x.hi.im⟩⟩

/-- `e · x` for `e` in `Fq2 q r`, on the two coordinates. -/
def scaleE (e : Fq2 q r) (x : Fq4 q r) : Fq4 q r :=
  ⟨e * x.lo, e * x.hi⟩

end Fq4

end ProtogaLattice.Exec
