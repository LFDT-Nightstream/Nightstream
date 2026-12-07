import ProtogaLattice.Foundations.Ring.Rq.Native

/-!
# The executable ring `R_q = ℤ_q[X]/(X^N + 1)`

Decision record: `paper/decisions/DR-022-field-ring.md`. Paper: Section 2.3 (lines 187–191),
Sections 2.1 and 2.4 (the norms), Section 5.3 and Appendix D.5 (signed digits), Section 2.6
(Ajtai commitments) of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

`RqC q N` holds the `N` coefficients of an element of `R_q = ℤ_q[X]/(X^N + 1)`, coefficient `i`
being that of `X^i`, each as a residue in `Fin q`, in a `Vector`. v1's ring is `N = 64`. This
module imports nothing beyond Lean's core, so an executable built on it links no Mathlib object
code. `Foundations.Ring.Rq.Ring`, `Foundations.Ring.Rq.Norm`, `Foundations.Ring.Rq.Digits` and `Foundations.Ring.Rq.Ajtai` prove that each function
here computes its counterpart in the specification ring `Math.NegaQ q N`. `Foundations.Ring.Rq.Ring` also
builds the `CommRing` instance and the ring isomorphism from these operations.

* Coefficients are `Fin q`, not `ZMod q`: `ZMod` and its ring structure are Mathlib's. The map
  `a ↦ (a.val : ZMod q)` is a ring isomorphism `Fin q ≃ ZMod q` for `q > 0` (`Foundations.Ring.Rq.Ring`).
* A `Vector` stores the coefficients, so a product is computed from two materialized arrays; with
  coefficients as closures, a chain of products would recompute every factor.
* Multiplication is the negacyclic convolution: `X^N = −1`, so coefficient `k` of the product is
  `∑_{i ≤ k} x_i y_{k−i} − ∑_{i > k} x_i y_{k+N−i}` (`negaStep`, `mulCoeff`). For v1's prime
  `2^64 − 59`, compiled code convolves on 64-bit words (`mulNative`, `Foundations.Ring.Rq.Native`);
  `mul_eq_mulFast` (`@[csimp]`) proves the replacement equal to `mul`.
* `centre a` is the representative of `a` in `(−q/2, q/2]`, Mathlib's `ZMod.valMinAbs`. The norms
  are `infNorm x = max_i |centre x_i|` and `oneNorm x = ∑_i |centre x_i|`.
* `digits b k x` is the coefficient-wise sign-magnitude base-`b` expansion of the centred
  coefficients into `k` digits: digit `j` of `z` is `sign(z) · ⌊|z| / b^j⌋ mod b` for `j < k − 1`,
  and the top digit `j = k − 1` is `sign(z) · ⌊|z| / b^{k−1}⌋`, unreduced. So the digits always
  recompose to `x`, and each lies in `[−(b − 1), b − 1]` when `|z| < b^k`.
* `commit A w` is the Ajtai commitment `A w` for `A` given by rows; `rowMajor` and `ofRowMajor`
  convert between a matrix and its row-major list of entries.
-/

namespace ProtogaLattice.Exec

/-- An element of `R_q = ℤ_q[X]/(X^N + 1)` by its coefficient vector: entry `i` is the
coefficient of `X^i`, a residue in `[0, q)`. -/
structure RqC (q N : Nat) where
  coeffs : Vector (Fin q) N
  deriving DecidableEq

namespace RqC

variable {q N : Nat}

/-- The coefficient of `X^i`. -/
def coeff (x : RqC q N) (i : Fin N) : Fin q :=
  x.coeffs[i]

/-- The element with coefficient `f i` at `X^i`. -/
def ofFn (f : Fin N → Fin q) : RqC q N :=
  ⟨Vector.ofFn f⟩

end RqC

section Residues

variable {q : Nat} [NeZero q]

/-- `∑_i f i` in `ℤ_q`. -/
def sumFin {n : Nat} (f : Fin n → Fin q) : Fin q :=
  Fin.foldl n (fun s i => s + f i) 0

/-- The residue of an integer: `z mod q`. -/
def ofInt (z : Int) : Fin q :=
  if 0 ≤ z then Fin.ofNat q z.toNat else -Fin.ofNat q z.natAbs

/-- The centred representative of a residue, in `(−q/2, q/2]`. -/
def centre (a : Fin q) : Int :=
  if a.val ≤ q / 2 then a.val else (a.val : Int) - q

end Residues

namespace RqC

variable {q N : Nat} [NeZero q]

instance : Zero (RqC q N) := ⟨ofFn fun _ => 0⟩

instance : One (RqC q N) := ⟨ofFn fun i => if i.val = 0 then 1 else 0⟩

instance : Add (RqC q N) := ⟨fun x y => ofFn fun i => x.coeff i + y.coeff i⟩

instance : Neg (RqC q N) := ⟨fun x => ofFn fun i => -x.coeff i⟩

instance : Sub (RqC q N) := ⟨fun x y => ofFn fun i => x.coeff i - y.coeff i⟩

/-- One step of coefficient `k` of the product modulo `X^N + 1`: to the running sum `s`, add
`x_i y_{k−i}` if `i ≤ k`, and subtract `x_i y_{k+N−i}` otherwise, since `X^N = −1`. -/
def negaStep (x y : RqC q N) (k : Fin N) (s : Fin q) (i : Fin N) : Fin q :=
  if h : i.val ≤ k.val then s + x.coeff i * y.coeff ⟨k.val - i.val, by omega⟩
  else s - x.coeff i * y.coeff ⟨k.val + N - i.val, by omega⟩

/-- Coefficient `k` of the product in `ℤ_q[X]/(X^N + 1)`. -/
def mulCoeff (x y : RqC q N) (k : Fin N) : Fin q :=
  Fin.foldl N (negaStep x y k) 0

/-- The product: coefficient `k` is `mulCoeff x y k`. -/
def mul (x y : RqC q N) : RqC q N :=
  ofFn (mulCoeff x y)

/-- The coefficients as 64-bit words. -/
def words (x : RqC q N) : Vector UInt64 N :=
  x.coeffs.map fun c => c.val.toUInt64

/-- The product for v1's prime `2^64 − 59`, on 64-bit words (`Native.negaCoeffW`). -/
def mulNative (hq : q = Native.P) (x y : RqC q N) : RqC q N :=
  let xs := words x
  let ys := words y
  ofFn fun k => ⟨(Native.negaCoeffW xs ys k).toNat, hq ▸ Native.negaCoeffW_lt xs ys k⟩

omit [NeZero q] in
theorem toNat_words (hq : q = Native.P) (x : RqC q N) (i : Nat) (h : i < N) :
    ((words x)[i]'h).toNat = (x.coeff ⟨i, h⟩).val := by
  have hlt : (x.coeff ⟨i, h⟩).val < 2 ^ 64 :=
    Nat.lt_trans (Nat.lt_of_lt_of_eq (x.coeff ⟨i, h⟩).isLt hq) (by decide)
  show (Vector.map (fun c : Fin q => c.val.toUInt64) x.coeffs)[i].toNat = (x.coeffs[i]).val
  rw [Vector.getElem_map, Nat.toUInt64_eq, UInt64.toNat_ofNat']
  exact Nat.mod_eq_of_lt hlt

omit [NeZero q] in
theorem toNat_words_fin (hq : q = Native.P) (x : RqC q N) (i : Fin N) :
    ((words x)[i]).toNat = (x.coeff i).val :=
  toNat_words hq x i.val i.isLt

omit [NeZero q] in
theorem addStep_rel (hq : q = Native.P) {u a b : UInt64} {s c d : Fin q} (hu : u.toNat = s.val)
    (ha : a.toNat = c.val) (hb : b.toNat = d.val) :
    (Native.addmod u (Native.mulmod a b)).toNat = (s + c * d).val := by
  have hu' : u.toNat < Native.P := by rw [hu, ← hq]; exact s.isLt
  rw [Native.addmod_toNat _ _ hu' (Native.mulmod_lt _ _), Native.mulmod_toNat, ha, hb,
    Fin.val_add, Fin.val_mul, hu, ← hq]

omit [NeZero q] in
theorem sub_rel (hq : q = Native.P) {a b : UInt64} {c d : Fin q} (ha : a.toNat = c.val)
    (hb : b.toNat = d.val) : (Native.submod a b).toNat = (c - d).val := by
  have ha' : a.toNat < Native.P := by rw [ha, ← hq]; exact c.isLt
  have hb' : b.toNat < Native.P := by rw [hb, ← hq]; exact d.isLt
  rw [Native.submod_toNat _ _ ha' hb', Fin.sub_def, ha, hb, ← hq, Nat.add_comm]

omit [NeZero q] in
theorem negaStep_rel (hq : q = Native.P) (x y : RqC q N) (k : Fin N) {u : UInt64}
    {s : Fin q} (hu : u.toNat = s.val) (i : Fin N) :
    (Native.negaStepW (words x) (words y) k u i).toNat = (negaStep x y k s i).val := by
  unfold Native.negaStepW negaStep
  by_cases h : i.val ≤ k.val
  · rw [dite_eq_left h, dite_eq_left h]
    exact addStep_rel hq hu (toNat_words_fin hq x i) (toNat_words hq y _ _)
  · rw [dite_eq_right h, dite_eq_right h]
    have hu' : u.toNat = s.val := hu
    rw [sub_rel hq hu' (by
      rw [Native.mulmod_toNat, toNat_words_fin hq x i, toNat_words hq y _ _, ← hq]
      exact (Fin.val_mul _ _).symm)]

theorem mulNative_eq (hq : q = Native.P) (x y : RqC q N) : mulNative hq x y = mul x y := by
  simp only [mulNative, mul, ofFn]
  congr 1
  refine Vector.ext fun k hk => ?_
  simp only [Vector.getElem_ofFn]
  refine Fin.ext ?_
  unfold Native.negaCoeffW mulCoeff
  exact Native.foldl_rel (R := fun (u : UInt64) (s : Fin q) => u.toNat = s.val) _ _
    (fun _ _ i hu => negaStep_rel hq x y ⟨k, hk⟩ hu i) 0 0 (by simp)

/-- `mul`, by words when `q` is v1's prime. -/
def mulFast (x y : RqC q N) : RqC q N :=
  if hq : q = Native.P then mulNative hq x y else mul x y

/-- Compiled code multiplies by `mulFast`. -/
@[csimp] theorem mul_eq_mulFast : @mul = @mulFast := by
  funext q N _ x y
  unfold mulFast
  split
  · rename_i hq
    exact (mulNative_eq hq x y).symm
  · rfl

instance : Mul (RqC q N) := ⟨mul⟩

instance : SMul Nat (RqC q N) := ⟨fun n x => ofFn fun i => Fin.ofNat q n * x.coeff i⟩

instance : SMul Int (RqC q N) := ⟨fun n x => ofFn fun i => ofInt n * x.coeff i⟩

instance : NatCast (RqC q N) := ⟨fun n => ofFn fun i => if i.val = 0 then Fin.ofNat q n else 0⟩

instance : IntCast (RqC q N) := ⟨fun n => ofFn fun i => if i.val = 0 then ofInt n else 0⟩

/-- `x^n` by `n` multiplications. -/
def npow : Nat → RqC q N → RqC q N
  | 0, _ => 1
  | n + 1, x => npow n x * x

instance : Pow (RqC q N) Nat := ⟨fun x n => npow n x⟩

/-- `∑_i f i` in `R_q`. -/
def sum {n : Nat} (f : Fin n → RqC q N) : RqC q N :=
  Fin.foldl n (fun s i => s + f i) 0

/-- `‖x‖_∞ = max_i |centre x_i|`. -/
def infNorm (x : RqC q N) : Nat :=
  Fin.foldl N (fun a i => max a (centre (x.coeff i)).natAbs) 0

/-- `‖x‖_1 = ∑_i |centre x_i|`. -/
def oneNorm (x : RqC q N) : Nat :=
  Fin.foldl N (fun s i => s + (centre (x.coeff i)).natAbs) 0

/-- Membership in v1's challenge set `[−2, 2]^N`: every centred coefficient is in `[−2, 2]`. -/
def isChallenge (x : RqC q N) : Bool :=
  decide (∀ i : Fin N, -2 ≤ centre (x.coeff i) ∧ centre (x.coeff i) ≤ 2)

end RqC

/-- Digit `j` of the sign-magnitude base-`b` expansion of `z` into `k` digits. Below the top digit
it is `sign(z) · (⌊|z| / b^j⌋ mod b)`; the top digit `j = k − 1` is `sign(z) · ⌊|z| / b^j⌋`. -/
def sdigit (b k : Nat) (z : Int) (j : Nat) : Int :=
  let d : Nat := if j + 1 = k then z.natAbs / b ^ j else z.natAbs / b ^ j % b
  if z < 0 then -(d : Int) else d

namespace RqC

variable {q N : Nat} [NeZero q]

/-- The `k` signed base-`b` digits of `x`, coefficient-wise on the centred coefficients. -/
def digits (b k : Nat) (x : RqC q N) (j : Fin k) : RqC q N :=
  ofFn fun i => ofInt (sdigit b k (centre (x.coeff i)) j.val)

/-- The digits of a vector of ring elements: digit `j` of entry `c` is `digits b k (w c) j`. -/
def vecDigits {n : Nat} (b k : Nat) (w : Fin n → RqC q N) (j : Fin k) (c : Fin n) : RqC q N :=
  digits b k (w c) j

/-- The Ajtai commitment `A w`, with `A` given by its entries `A i j`. -/
def commit {κ n : Nat} (A : Fin κ → Fin n → RqC q N) (w : Fin n → RqC q N) (i : Fin κ) :
    RqC q N :=
  sum fun j => A i j * w j

/-- The matrix whose entry `(i, j)` is entry `i n + j` of `l`, and `0` past its end. -/
def ofRowMajor (κ n : Nat) (l : List (RqC q N)) (i : Fin κ) (j : Fin n) : RqC q N :=
  l.getD (i.val * n + j.val) 0

end RqC

/-- The entries of a matrix row by row. -/
def rowMajor {α : Type} {κ n : Nat} (A : Fin κ → Fin n → α) : List α :=
  (List.ofFn fun i => List.ofFn fun j => A i j).flatten

end ProtogaLattice.Exec
