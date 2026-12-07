import ProtogaLattice.Foundations.Ring.Rq.Basic

/-!
# The executable field `F_{q^2} = ℤ_q[u]/(u^2 − r)`

DR-003 (`paper/decisions/DR-003-range-proof-embedding.md`, item 1) draws Π_NC's challenges from
`E = F_{q^2}`, `ν = 2`. `Fq2 q r` holds `a + b u`, with `u^2 = r`, by its coordinates
`a, b ∈ Fin q`. Like `Foundations.Ring.Rq.Basic`, which it imports for `ofInt`, this module imports nothing
beyond Lean's core. `Foundations.Field.Fq2.Field` proves that for a prime `q` and a non-square `r` modulo `q`
these operations form a field with basis `1, u` over `ℤ_q`.

* `(a + b u)(c + d u) = (a c + r b d) + (a d + b c) u`.
* `(a + b u)⁻¹ = (a − b u) · n^{q−2}` with `n = a^2 − r b^2`, so `0⁻¹ = 0`. When `r` is not a
  square, `n ≠ 0` for `a + b u ≠ 0`, and `n^{q−2} = n⁻¹` by Fermat.
* `powFin` computes `a^e` in `ℤ_q` by square-and-multiply, by structural recursion on a bound of
  the number of squarings, so the kernel and the compiler run it alike.
* For v1's prime `2^64 − 59`, compiled code adds, subtracts and multiplies on 64-bit words
  (`addNative`, `subNative`, `mulNative`); `add_eq_addFast`, `sub_eq_subFast` and
  `mul_eq_mulFast` (`@[csimp]`) prove the replacements equal to `add`, `sub` and `mul`.
-/

namespace ProtogaLattice.Exec

/-- An element `a + b u` of `ℤ_q[u]/(u^2 − r)`, by its coordinates `a, b ∈ [0, q)`. -/
structure Fq2 (q r : Nat) where
  re : Fin q
  im : Fin q
  deriving DecidableEq

section Residues

variable {q : Nat} [NeZero q]

/-- `acc · a^e` by square-and-multiply, with at most `fuel` squarings. -/
def powFinAux : Nat → Fin q → Nat → Fin q → Fin q
  | 0, _, _, acc => acc
  | fuel + 1, a, e, acc =>
    if e = 0 then acc else powFinAux fuel (a * a) (e / 2) (if e % 2 = 1 then acc * a else acc)

/-- `a^e` in `ℤ_q`. -/
def powFin (a : Fin q) (e : Nat) : Fin q :=
  powFinAux e a e 1

/-- `a^{q−2}`, the inverse of a nonzero residue modulo a prime `q`. -/
def invFin (a : Fin q) : Fin q :=
  powFin a (q - 2)

end Residues

namespace Fq2

variable {q r : Nat} [NeZero q]

instance : Zero (Fq2 q r) := ⟨⟨0, 0⟩⟩

instance : One (Fq2 q r) := ⟨⟨1, 0⟩⟩

/-- The sum. -/
def add (x y : Fq2 q r) : Fq2 q r :=
  ⟨x.re + y.re, x.im + y.im⟩

/-- The difference. -/
def sub (x y : Fq2 q r) : Fq2 q r :=
  ⟨x.re - y.re, x.im - y.im⟩

/-- `(a + b u)(c + d u) = (a c + r b d) + (a d + b c) u`. -/
def mul (x y : Fq2 q r) : Fq2 q r :=
  ⟨x.re * y.re + Fin.ofNat q r * (x.im * y.im), x.re * y.im + x.im * y.re⟩

/-! ### On 64-bit words for v1's prime

`addNative`, `subNative` and `mulNative` compute on `UInt64` (`Foundations.Ring.Rq.Native`) and are the
operations above (`addNative_eq`, …); `@[csimp]` makes compiled code run them when `q` is v1's
modulus. -/

/-- A residue as a word. -/
def word (a : Fin q) : UInt64 :=
  a.val.toUInt64

omit [NeZero q] in
theorem toNat_word (hq : q = Native.P) (a : Fin q) : (word a).toNat = a.val := by
  rw [word, Nat.toUInt64_eq, UInt64.toNat_ofNat']
  exact Nat.mod_eq_of_lt (Nat.lt_trans (Nat.lt_of_lt_of_eq a.isLt hq) (by decide))

omit [NeZero q] in
theorem word_lt (hq : q = Native.P) (a : Fin q) : (word a).toNat < Native.P := by
  rw [toNat_word hq]
  exact Nat.lt_of_lt_of_eq a.isLt hq

/-- A word below `q` as a residue. -/
def ofWord (hq : q = Native.P) (w : UInt64) (h : w.toNat < Native.P) : Fin q :=
  ⟨w.toNat, Nat.lt_of_lt_of_eq h hq.symm⟩

/-- The sum, on words. -/
def addNative (hq : q = Native.P) (x y : Fq2 q r) : Fq2 q r :=
  ⟨ofWord hq (Native.addmod (word x.re) (word y.re)) (Native.addmod_lt _ _ (word_lt hq _) (word_lt hq _)),
    ofWord hq (Native.addmod (word x.im) (word y.im)) (Native.addmod_lt _ _ (word_lt hq _) (word_lt hq _))⟩

/-- The difference, on words. -/
def subNative (hq : q = Native.P) (x y : Fq2 q r) : Fq2 q r :=
  ⟨ofWord hq (Native.submod (word x.re) (word y.re)) (Native.submod_lt _ _ (word_lt hq _) (word_lt hq _)),
    ofWord hq (Native.submod (word x.im) (word y.im)) (Native.submod_lt _ _ (word_lt hq _) (word_lt hq _))⟩

/-- The product, on words: `(a c + r b d) + (a d + b c) u`. -/
def mulNative (hq : q = Native.P) (x y : Fq2 q r) : Fq2 q r :=
  let a := word x.re
  let b := word x.im
  let c := word y.re
  let d := word y.im
  ⟨ofWord hq (Native.addmod (Native.mulmod a c) (Native.mulmod (word (Fin.ofNat q r)) (Native.mulmod b d)))
      (Native.addmod_lt _ _ (Native.mulmod_lt _ _) (Native.mulmod_lt _ _)),
    ofWord hq (Native.addmod (Native.mulmod a d) (Native.mulmod b c))
      (Native.addmod_lt _ _ (Native.mulmod_lt _ _) (Native.mulmod_lt _ _))⟩

omit [NeZero q] in
theorem addNative_eq (hq : q = Native.P) (x y : Fq2 q r) : addNative hq x y = add x y := by
  simp only [addNative, add, ofWord]
  congr 1 <;> refine Fin.ext ?_ <;> simp only <;>
    rw [Native.addmod_toNat _ _ (word_lt hq _) (word_lt hq _), toNat_word hq, toNat_word hq,
      Fin.val_add, ← hq]

omit [NeZero q] in
theorem subNative_eq (hq : q = Native.P) (x y : Fq2 q r) : subNative hq x y = sub x y := by
  simp only [subNative, sub, ofWord]
  congr 1 <;> refine Fin.ext ?_ <;> simp only <;>
    rw [Native.submod_toNat _ _ (word_lt hq _) (word_lt hq _), toNat_word hq, toNat_word hq,
      Fin.val_sub, ← hq, Nat.add_comm]

theorem mulNative_eq (hq : q = Native.P) (x y : Fq2 q r) : mulNative hq x y = mul x y := by
  simp only [mulNative, mul, ofWord]
  congr 1 <;> refine Fin.ext ?_ <;> simp only
  · rw [Native.addmod_toNat _ _ (Native.mulmod_lt _ _) (Native.mulmod_lt _ _), Native.mulmod_toNat,
      Native.mulmod_toNat, Native.mulmod_toNat, toNat_word hq, toNat_word hq, toNat_word hq,
      toNat_word hq, toNat_word hq, Fin.val_add, Fin.val_mul, Fin.val_mul, Fin.val_mul, ← hq]
  · rw [Native.addmod_toNat _ _ (Native.mulmod_lt _ _) (Native.mulmod_lt _ _), Native.mulmod_toNat,
      Native.mulmod_toNat, toNat_word hq, toNat_word hq, toNat_word hq, toNat_word hq, Fin.val_add,
      Fin.val_mul, Fin.val_mul, ← hq]

/-- `add`, by words when `q` is v1's prime. -/
def addFast (x y : Fq2 q r) : Fq2 q r :=
  if hq : q = Native.P then addNative hq x y else add x y

/-- `sub`, by words when `q` is v1's prime. -/
def subFast (x y : Fq2 q r) : Fq2 q r :=
  if hq : q = Native.P then subNative hq x y else sub x y

/-- `mul`, by words when `q` is v1's prime. -/
def mulFast (x y : Fq2 q r) : Fq2 q r :=
  if hq : q = Native.P then mulNative hq x y else mul x y

@[csimp] theorem add_eq_addFast : @add = @addFast := by
  funext q r x y
  unfold addFast
  split
  · exact (addNative_eq ‹_› x y).symm
  · rfl

@[csimp] theorem sub_eq_subFast : @sub = @subFast := by
  funext q r x y
  unfold subFast
  split
  · exact (subNative_eq ‹_› x y).symm
  · rfl

@[csimp] theorem mul_eq_mulFast : @mul = @mulFast := by
  funext q r _ x y
  unfold mulFast
  split
  · exact (mulNative_eq ‹_› x y).symm
  · rfl

instance : Add (Fq2 q r) := ⟨add⟩

instance : Neg (Fq2 q r) := ⟨fun x => ⟨-x.re, -x.im⟩⟩

instance : Sub (Fq2 q r) := ⟨sub⟩

instance : Mul (Fq2 q r) := ⟨mul⟩

instance : SMul Nat (Fq2 q r) := ⟨fun n x => ⟨Fin.ofNat q n * x.re, Fin.ofNat q n * x.im⟩⟩

instance : SMul Int (Fq2 q r) := ⟨fun n x => ⟨ofInt n * x.re, ofInt n * x.im⟩⟩

instance : NatCast (Fq2 q r) := ⟨fun n => ⟨Fin.ofNat q n, 0⟩⟩

instance : IntCast (Fq2 q r) := ⟨fun n => ⟨ofInt n, 0⟩⟩

/-- `x^n` by `n` multiplications. -/
def npow : Nat → Fq2 q r → Fq2 q r
  | 0, _ => 1
  | n + 1, x => npow n x * x

instance : Pow (Fq2 q r) Nat := ⟨fun x n => npow n x⟩

/-- `a^2 − r b^2`, the norm of `a + b u`. -/
def norm (x : Fq2 q r) : Fin q :=
  x.re * x.re - Fin.ofNat q r * (x.im * x.im)

/-- `(a + b u)⁻¹ = (a − b u) · (a^2 − r b^2)^{q−2}`. -/
instance : Inv (Fq2 q r) := ⟨fun x => ⟨x.re * invFin x.norm, -(x.im * invFin x.norm)⟩⟩

/-- The element `c + 0 u` of the base field. -/
def ofBase (c : Fin q) : Fq2 q r :=
  ⟨c, 0⟩

/-- The coordinates of `a + b u`: `a` at `0`, `b` at `1`. -/
def coord (x : Fq2 q r) (i : Fin 2) : Fin q :=
  if i.val = 0 then x.re else x.im

end Fq2

end ProtogaLattice.Exec
