import ProtogaLattice.Foundations.Ring.Rq.Basic
import ProtogaLattice.Foundations.Ring.Nega.Norm

/-!
# The executable ring computes `R_q`

Decision record: `paper/decisions/DR-022-field-ring.md`. Paper: Section 2.3 (lines 187–191)
of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

`toZ a = (a.val : ZMod q)` identifies a residue of `Fin q` with one of `ZMod q` (`toZ_ofZ`,
`ofZ_toZ`), and `zcoeff x` is the coefficient vector of `x : RqC q N` in `ZMod q`. Every operation
of `Foundations.Ring.Rq.Basic` acts on `zcoeff` as the specification ring `NegaQ q N` does on `Nega.cf`
(`zcoeff_add`, …, `zcoeff_mul`, the last against `Nega.cf_mul_eq_sum_negaSign`, through the closed
form `sum_mul_negaSign` of the signs). So `toRq x = cf⁻¹ (zcoeff x)` is injective and commutes with
all of them (`toRq_add`, …, `toRq_intCast`).

`commRingSpec` is the `CommRing` that `Function.Injective.commRing` pulls back along `toRq`. Its
operations are those of `Foundations.Ring.Rq.Basic`, but its term mentions the noncomputable `toRq`, so the
instance `instCommRing` restates it with the computable operations as data and takes every law
from `commRingSpec`. Generic theorems over `[CommRing R]` therefore apply to `RqC q N`, and
`x * y` evaluates by `RqC.mulCoeff` (`mul_def`). `equivRq : RqC q N ≃+* NegaQ q N` is `toRq` as a
ring isomorphism.
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Math Finset

section Residues

variable {q : ℕ}

/-- A residue of `Fin q` as an element of `ZMod q`. -/
def toZ (a : Fin q) : ZMod q :=
  (a.val : ZMod q)

theorem val_toZ (a : Fin q) : (toZ a).val = a.val :=
  ZMod.val_cast_of_lt a.isLt

theorem toZ_add (a b : Fin q) : toZ (a + b) = toZ a + toZ b := by
  simp only [toZ, Fin.val_add, ZMod.natCast_mod, Nat.cast_add]

theorem toZ_mul (a b : Fin q) : toZ (a * b) = toZ a * toZ b := by
  simp only [toZ, Fin.val_mul, ZMod.natCast_mod, Nat.cast_mul]

theorem toZ_neg (a : Fin q) : toZ (-a) = -toZ a := by
  rw [toZ, Fin.neg_def]
  simp only
  rw [ZMod.natCast_mod, Nat.cast_sub a.isLt.le, ZMod.natCast_self, zero_sub]
  rfl

theorem toZ_sub (a b : Fin q) : toZ (a - b) = toZ a - toZ b := by
  rw [toZ, Fin.val_sub, ZMod.natCast_mod, Nat.cast_add, Nat.cast_sub b.isLt.le,
    ZMod.natCast_self, zero_sub, neg_add_eq_sub]
  rfl

variable [NeZero q]

/-- An element of `ZMod q` as a residue of `Fin q`. -/
def ofZ (z : ZMod q) : Fin q :=
  ⟨z.val, ZMod.val_lt z⟩

theorem toZ_ofZ (z : ZMod q) : toZ (ofZ z) = z :=
  ZMod.natCast_zmod_val z

theorem ofZ_toZ (a : Fin q) : ofZ (toZ a) = a :=
  Fin.ext (ZMod.val_cast_of_lt a.isLt)

theorem toZ_injective : Function.Injective (toZ : Fin q → ZMod q) := fun a b h => by
  rw [← ofZ_toZ a, h, ofZ_toZ]

theorem toZ_zero : toZ (0 : Fin q) = 0 := by
  simp [toZ]

theorem toZ_one : toZ (1 : Fin q) = 1 := by
  simp only [toZ, Fin.val_one', ZMod.natCast_mod, Nat.cast_one]

theorem toZ_ofNat (n : ℕ) : toZ (Fin.ofNat q n) = n := by
  simp only [toZ, Fin.ofNat, ZMod.natCast_mod]

theorem toZ_ofInt (z : ℤ) : toZ (ofInt z : Fin q) = z := by
  unfold ofInt
  split_ifs with h
  · rw [toZ_ofNat]
    have hz : ((z.toNat : ℤ) : ZMod q) = (z : ZMod q) := by rw [Int.toNat_of_nonneg h]
    exact_mod_cast hz
  · rw [toZ_neg, toZ_ofNat, ← Int.cast_natCast, Int.ofNat_natAbs_of_nonpos (by omega),
      Int.cast_neg, neg_neg]

theorem toZ_sumFin {n : ℕ} (f : Fin n → Fin q) : toZ (sumFin f) = ∑ i, toZ (f i) := by
  induction n with
  | zero => simp [sumFin, toZ_zero]
  | succ n ih =>
    rw [sumFin, Fin.foldl_succ_last, toZ_add, Fin.sum_univ_castSucc, ← ih]
    rfl

/-- `centre` is Mathlib's centred representative `ZMod.valMinAbs`. -/
theorem centre_eq_valMinAbs (a : Fin q) : centre a = (toZ a).valMinAbs := by
  rw [ZMod.valMinAbs_def_pos, val_toZ]
  rfl

end Residues

/-- `∑_{j < N, i + j = t} f j`, the one term `j = t − i` if it exists. -/
theorem sum_ite_add_eq {M : Type*} [AddCommMonoid M] {N : ℕ} (i t : ℕ) (f : Fin N → M) :
    ∑ j : Fin N, (if i + (j : ℕ) = t then f j else 0) =
      if h : i ≤ t ∧ t - i < N then f ⟨t - i, h.2⟩ else 0 := by
  split_ifs with h
  · rw [Finset.sum_eq_single ⟨t - i, h.2⟩]
    · rw [ite_eq_left (by simp only; omega)]
    · intro j _ hj
      rw [ite_eq_right]
      intro h'
      exact hj (Fin.ext (by simp only; omega))
    · simp
  · refine Finset.sum_eq_zero fun j _ => ite_eq_right fun h' => h ⟨by omega, by have := j.isLt; omega⟩

/-- `∑_j f_j · negaSign N i j k`: the `j` that reach `θ^k` from `θ^i`, `k − i` with sign `+` when
`i ≤ k`, and `k + N − i` with sign `−` otherwise. -/
theorem sum_mul_negaSign {R : Type*} [CommRing R] {N : ℕ} (f : Fin N → R) (i k : Fin N) :
    ∑ j : Fin N, f j * (negaSign N i j k : R) =
      if h : (i : ℕ) ≤ k then f ⟨k - i, by omega⟩ else -f ⟨k + N - i, by omega⟩ := by
  have hi := i.isLt
  have hk := k.isLt
  have e : ∀ j : Fin N, f j * (negaSign N i j k : R) =
      (if (i : ℕ) + j = k then f j else 0) - (if (i : ℕ) + j = k + N then f j else 0) := fun j => by
    unfold negaSign
    split_ifs <;> first | omega | simp
  simp only [e, Finset.sum_sub_distrib, sum_ite_add_eq]
  by_cases h : (i : ℕ) ≤ k
  · rw [dite_eq_left ⟨h, by omega⟩, dite_eq_right (by omega), dite_eq_left h, sub_zero]
  · rw [dite_eq_right (by omega), dite_eq_left ⟨by omega, by omega⟩, dite_eq_right h, zero_sub]

/-- `Fin.foldl` of `+` is the `Finset` sum. -/
theorem foldl_add_eq_sum {M : Type*} [AddCommMonoid M] {n : ℕ} (f : Fin n → M) :
    Fin.foldl n (fun s i => s + f i) 0 = ∑ i, f i := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Fin.foldl_succ_last, Fin.sum_univ_castSucc, ← ih]

namespace RqC

variable {q N : ℕ}

theorem coeff_ofFn (f : Fin N → Fin q) (i : Fin N) : (ofFn f).coeff i = f i := by
  simp [coeff, ofFn]

theorem ofFn_coeff (x : RqC q N) : ofFn x.coeff = x := by
  cases x with
  | mk v => exact congrArg RqC.mk Vector.ofFn_getElem

theorem ext_coeff {x y : RqC q N} (h : ∀ i, x.coeff i = y.coeff i) : x = y := by
  rw [← ofFn_coeff x, ← ofFn_coeff y]
  exact congrArg ofFn (funext h)

/-- The coefficient vector in `ZMod q`. -/
def zcoeff (x : RqC q N) (i : Fin N) : ZMod q :=
  toZ (x.coeff i)

theorem zcoeff_ofFn (f : Fin N → Fin q) : zcoeff (ofFn f) = fun i => toZ (f i) := by
  funext i
  rw [zcoeff, coeff_ofFn]

theorem zcoeff_add (x y : RqC q N) : zcoeff (x + y) = zcoeff x + zcoeff y := by
  funext i
  exact (congrFun (zcoeff_ofFn _) i).trans (toZ_add _ _)

theorem zcoeff_neg (x : RqC q N) : zcoeff (-x) = -zcoeff x := by
  funext i
  exact (congrFun (zcoeff_ofFn _) i).trans (toZ_neg _)

theorem zcoeff_sub (x y : RqC q N) : zcoeff (x - y) = zcoeff x - zcoeff y := by
  funext i
  exact (congrFun (zcoeff_ofFn _) i).trans (toZ_sub _ _)

section

variable [NeZero q]

theorem zcoeff_injective : Function.Injective (zcoeff : RqC q N → Fin N → ZMod q) :=
  fun _ _ h => ext_coeff fun i => toZ_injective (congrFun h i)

theorem zcoeff_zero : zcoeff (0 : RqC q N) = 0 := by
  funext i
  exact (congrFun (zcoeff_ofFn _) i).trans toZ_zero

theorem zcoeff_one : zcoeff (1 : RqC q N) = fun i : Fin N => if (i : ℕ) = 0 then 1 else 0 := by
  funext i
  refine (congrFun (zcoeff_ofFn _) i).trans ?_
  split_ifs
  · exact toZ_one
  · exact toZ_zero

theorem zcoeff_nsmul (n : ℕ) (x : RqC q N) : zcoeff (n • x) = n • zcoeff x := by
  funext i
  refine (congrFun (zcoeff_ofFn _) i).trans ?_
  rw [toZ_mul, toZ_ofNat, Pi.smul_apply, nsmul_eq_mul]
  rfl

theorem zcoeff_zsmul (n : ℤ) (x : RqC q N) : zcoeff (n • x) = n • zcoeff x := by
  funext i
  refine (congrFun (zcoeff_ofFn _) i).trans ?_
  rw [toZ_mul, toZ_ofInt, Pi.smul_apply, zsmul_eq_mul]
  rfl

theorem zcoeff_natCast (n : ℕ) :
    zcoeff (n : RqC q N) = fun i : Fin N => if (i : ℕ) = 0 then (n : ZMod q) else 0 := by
  funext i
  refine (congrFun (zcoeff_ofFn _) i).trans ?_
  split_ifs
  · exact toZ_ofNat n
  · exact toZ_zero

theorem zcoeff_intCast (n : ℤ) :
    zcoeff (n : RqC q N) = fun i : Fin N => if (i : ℕ) = 0 then (n : ZMod q) else 0 := by
  funext i
  refine (congrFun (zcoeff_ofFn _) i).trans ?_
  split_ifs
  · exact toZ_ofInt n
  · exact toZ_zero

/-- A step of `RqC.mulCoeff` adds the step's contribution from `0`. -/
theorem negaStep_eq_add (x y : RqC q N) (k : Fin N) (s : Fin q) (i : Fin N) :
    negaStep x y k s i = s + negaStep x y k 0 i := by
  unfold negaStep
  split_ifs
  · rw [zero_add]
  · rw [zero_sub, sub_eq_add_neg]

theorem mulCoeff_eq_sumFin (x y : RqC q N) (k : Fin N) :
    mulCoeff x y k = sumFin fun i => negaStep x y k 0 i := by
  unfold mulCoeff sumFin
  congr 1
  funext s i
  exact negaStep_eq_add x y k s i

/-- Coefficient `k` of `RqC.mulCoeff`, in `ZMod q`, with the signs of `Math.negaSign` (the shape
of `Nega.cf_mul_eq_sum_negaSign`). -/
theorem zcoeff_mul (x y : RqC q N) (k : Fin N) :
    zcoeff (x * y) k =
      ∑ i : Fin N, ∑ j : Fin N, zcoeff x i * zcoeff y j * (negaSign N i j k : ZMod q) := by
  refine (congrFun (zcoeff_ofFn _) k).trans ?_
  rw [mulCoeff_eq_sumFin, toZ_sumFin]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [mul_assoc]
  rw [← Finset.mul_sum, sum_mul_negaSign (zcoeff y) i k]
  unfold negaStep
  split_ifs
  · simp only [toZ_mul, zcoeff, zero_add]
  · simp only [zcoeff, zero_sub, mul_neg, toZ_neg, toZ_mul]

theorem zcoeff_npow (n : ℕ) (x : RqC q N) : zcoeff (x ^ n) = zcoeff (npow n x) :=
  rfl

/-- The product of the instance is `RqC.mulCoeff`. -/
theorem mul_def (x y : RqC q N) : x * y = ofFn (mulCoeff x y) :=
  rfl

end

section Spec

variable [Fact (1 < q)] [NeZero N]

/-- The element of the specification ring `NegaQ q N` with coefficient vector `zcoeff x`. -/
noncomputable def toRq (x : RqC q N) : NegaQ q N :=
  (Nega.cf (ZMod q) N).symm (zcoeff x)

theorem cf_toRq (x : RqC q N) : Nega.cf (ZMod q) N (toRq x) = zcoeff x := by
  simp [toRq]

theorem toRq_injective : Function.Injective (toRq : RqC q N → NegaQ q N) := fun x y h =>
  zcoeff_injective (by rw [← cf_toRq, h, cf_toRq])

theorem toRq_eq_iff {x : RqC q N} {y : NegaQ q N} : toRq x = y ↔ zcoeff x = Nega.cf (ZMod q) N y :=
  ⟨fun h => by rw [← h, cf_toRq], fun h => (Nega.cf (ZMod q) N).injective (by rw [cf_toRq, h])⟩

theorem toRq_zero : toRq (0 : RqC q N) = 0 :=
  toRq_eq_iff.mpr (by rw [zcoeff_zero, map_zero])

theorem toRq_one : toRq (1 : RqC q N) = 1 :=
  toRq_eq_iff.mpr (by rw [zcoeff_one, Nega.cf_one])

theorem toRq_add (x y : RqC q N) : toRq (x + y) = toRq x + toRq y :=
  toRq_eq_iff.mpr (by rw [zcoeff_add, map_add, cf_toRq, cf_toRq])

theorem toRq_neg (x : RqC q N) : toRq (-x) = -toRq x :=
  toRq_eq_iff.mpr (by rw [zcoeff_neg, map_neg, cf_toRq])

theorem toRq_sub (x y : RqC q N) : toRq (x - y) = toRq x - toRq y :=
  toRq_eq_iff.mpr (by rw [zcoeff_sub, map_sub, cf_toRq, cf_toRq])

theorem toRq_mul (x y : RqC q N) : toRq (x * y) = toRq x * toRq y :=
  toRq_eq_iff.mpr (by
    funext k
    rw [zcoeff_mul, Nega.cf_mul_eq_sum_negaSign, cf_toRq, cf_toRq])

theorem toRq_nsmul (n : ℕ) (x : RqC q N) : toRq (n • x) = n • toRq x :=
  toRq_eq_iff.mpr (by rw [zcoeff_nsmul, map_nsmul, cf_toRq])

theorem toRq_zsmul (n : ℤ) (x : RqC q N) : toRq (n • x) = n • toRq x :=
  toRq_eq_iff.mpr (by rw [zcoeff_zsmul, map_zsmul, cf_toRq])

theorem toRq_npow (x : RqC q N) (n : ℕ) : toRq (x ^ n) = toRq x ^ n := by
  induction n with
  | zero => exact toRq_one
  | succ n ih =>
    show toRq (npow n x * x) = _
    rw [toRq_mul, pow_succ, ← ih]
    rfl

/-- `cf c = c • cf 1` for the image `c` of a scalar. -/
theorem cf_algebraMap (c : ZMod q) :
    Nega.cf (ZMod q) N (algebraMap (ZMod q) (NegaQ q N) c) =
      fun i : Fin N => if (i : ℕ) = 0 then c else 0 := by
  rw [Algebra.algebraMap_eq_smul_one, map_smul, Nega.cf_one]
  funext i
  simp

theorem toRq_natCast (n : ℕ) : toRq (n : RqC q N) = n :=
  toRq_eq_iff.mpr (by rw [zcoeff_natCast, ← map_natCast (algebraMap (ZMod q) (NegaQ q N)) n,
    cf_algebraMap])

theorem toRq_intCast (n : ℤ) : toRq (n : RqC q N) = n :=
  toRq_eq_iff.mpr (by rw [zcoeff_intCast, ← map_intCast (algebraMap (ZMod q) (NegaQ q N)) n,
    cf_algebraMap])

/-- The commutative ring pulled back along `toRq`. Its operations are those of `Foundations.Ring.Rq.Basic`. -/
noncomputable abbrev commRingSpec : CommRing (RqC q N) :=
  toRq_injective.commRing toRq toRq_zero toRq_one toRq_add toRq_mul toRq_neg toRq_sub toRq_nsmul
    toRq_zsmul toRq_npow toRq_natCast toRq_intCast

/-- `R_q`'s ring structure on `RqC q N`, computing with the operations of `Foundations.Ring.Rq.Basic`. -/
instance instCommRing : CommRing (RqC q N) where
  add := (· + ·)
  zero := 0
  one := 1
  mul := (· * ·)
  neg := Neg.neg
  sub := Sub.sub
  nsmul := (· • ·)
  zsmul := (· • ·)
  npow n x := x ^ n
  natCast := Nat.cast
  intCast := Int.cast
  add_assoc := commRingSpec.add_assoc
  zero_add := commRingSpec.zero_add
  add_zero := commRingSpec.add_zero
  nsmul_zero := commRingSpec.nsmul_zero
  nsmul_succ := commRingSpec.nsmul_succ
  add_comm := commRingSpec.add_comm
  mul_assoc := commRingSpec.mul_assoc
  one_mul := commRingSpec.one_mul
  mul_one := commRingSpec.mul_one
  npow_zero := commRingSpec.npow_zero
  npow_succ := commRingSpec.npow_succ
  zero_mul := commRingSpec.zero_mul
  mul_zero := commRingSpec.mul_zero
  left_distrib := commRingSpec.left_distrib
  right_distrib := commRingSpec.right_distrib
  neg_add_cancel := commRingSpec.neg_add_cancel
  sub_eq_add_neg := commRingSpec.sub_eq_add_neg
  zsmul_zero' := commRingSpec.zsmul_zero'
  zsmul_succ' := commRingSpec.zsmul_succ'
  zsmul_neg' := commRingSpec.zsmul_neg'
  natCast_zero := commRingSpec.natCast_zero
  natCast_succ := commRingSpec.natCast_succ
  intCast_ofNat := commRingSpec.intCast_ofNat
  intCast_negSucc := commRingSpec.intCast_negSucc
  mul_comm := commRingSpec.mul_comm

/-- The inverse of `toRq`. -/
noncomputable def ofRq (y : NegaQ q N) : RqC q N :=
  ofFn fun i => ofZ (Nega.cf (ZMod q) N y i)

theorem toRq_ofRq (y : NegaQ q N) : toRq (ofRq y) = y :=
  toRq_eq_iff.mpr (by
    rw [ofRq, zcoeff_ofFn]
    funext i
    exact toZ_ofZ _)

theorem ofRq_toRq (x : RqC q N) : ofRq (toRq x) = x :=
  toRq_injective (toRq_ofRq _)

/-- `RqC q N` and the specification ring `NegaQ q N` are isomorphic through the coefficient
vectors. -/
noncomputable def equivRq : RqC q N ≃+* NegaQ q N where
  toFun := toRq
  invFun := ofRq
  left_inv := ofRq_toRq
  right_inv := toRq_ofRq
  map_mul' := toRq_mul
  map_add' := toRq_add

theorem equivRq_apply (x : RqC q N) : equivRq x = toRq x :=
  rfl

theorem equivRq_symm_apply (y : NegaQ q N) : equivRq.symm y = ofRq y :=
  rfl

theorem sum_eq (n : ℕ) (f : Fin n → RqC q N) : sum f = ∑ i, f i :=
  foldl_add_eq_sum f

end Spec

end RqC

end ProtogaLattice.Exec
