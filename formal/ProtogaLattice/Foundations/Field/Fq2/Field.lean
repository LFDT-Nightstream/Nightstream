import ProtogaLattice.Foundations.Field.Fq2.Basic
import ProtogaLattice.Foundations.Ring.Rq.Ring
import ProtogaLattice.Spec.Parameters.Modulus
import Mathlib.Algebra.QuadraticAlgebra.Basic
import Mathlib.NumberTheory.LegendreSymbol.Basic

/-!
# The executable field computes `F_{q^2}`

DR-003 (`paper/decisions/DR-003-range-proof-embedding.md`, item 1) and DR-002's `ν = 2`. The
specification of the range proof (`Proofs.Folding.Range.Coeff`) takes any field `E` with
`[Algebra (ZMod q) E]` and a basis `bE`. This module makes `Fq2 q r` of `Foundations.Field.Fq2.Basic` such a
field, for a prime `q` and a non-square `r` modulo `q` (`NonSquare q r`).

* `toQA` maps `a + b u` to `a + b ω` in Mathlib's `QuadraticAlgebra (ZMod q) r 0`, where
  `ω^2 = r`, and commutes with every operation (`toQA_add`, …, `toQA_inv`). It is a ring
  isomorphism (`equivQA`), and `QuadraticAlgebra` is a field when `X^2 − r` has no root.
* As in `Foundations.Ring.Rq.Ring`, `commRingSpec` pulls the ring laws back along the injective `toQA`, and
  `instCommRing` restates them with the computable operations as data. `instField` adds the
  computable inverse, with `x x⁻¹ = 1` and `0⁻¹ = 0` from `toQA_inv`.
* `instAlgebra` is `c ↦ c + 0 u`, and `basis` is the basis `1, u` over `ZMod q`, DR-003's `bE`
  with `ν = 2`: `basis.repr x = (a, b)` (`basis_repr`).
* `conjAlgHom` is the conjugation `a + b u ↦ a − b u` as a map of `ZMod q`-algebras, `star` on
  `QuadraticAlgebra` through `toQA` (`toQA_conj`): it sends `u` to `−u` and is an involution.
  DR-015's closed forms of `ẽ_0` and `ẽ_1` read it.
* `toZ_invFin`: `invFin a = a⁻¹` for `a ≠ 0` (Fermat), so `Fq2`'s inverse is the field's.
* `nonSquare_v1`: `2` is not a square modulo v1's prime `2^64 − 59`, since `q ≡ 5 (mod 8)`.
  v1 takes `E = F_q[u]/(u^2 − 2)` (DR-022); `2` is the smallest non-square.
-/

namespace ProtogaLattice.Exec

section Residues

variable {q : ℕ} [NeZero q]

omit [NeZero q] in
theorem toZ_powFinAux : ∀ (fuel : ℕ) (a : Fin q) (e : ℕ) (acc : Fin q), e ≤ fuel →
    toZ (powFinAux fuel a e acc) = toZ acc * toZ a ^ e
  | 0, a, e, acc, h => by
    obtain rfl : e = 0 := by omega
    rw [powFinAux, pow_zero, mul_one]
  | fuel + 1, a, e, acc, h => by
    rw [powFinAux]
    by_cases he : e = 0
    · rw [ite_eq_left he, he, pow_zero, mul_one]
    · rw [ite_eq_right he, toZ_powFinAux fuel _ _ _ (by omega), toZ_mul]
      conv_rhs => rw [← Nat.div_add_mod e 2]
      by_cases hodd : e % 2 = 1
      · rw [ite_eq_left hodd, hodd, toZ_mul, pow_succ, pow_mul, sq]
        ring
      · rw [ite_eq_right hodd, show e % 2 = 0 by omega, add_zero, pow_mul, sq]

theorem toZ_powFin (a : Fin q) (e : ℕ) : toZ (powFin a e) = toZ a ^ e := by
  rw [powFin, toZ_powFinAux e a e 1 le_rfl, toZ_one, one_mul]

/-- `invFin a = a⁻¹` for `a ≠ 0` modulo a prime: `a^{q−2} a = a^{q−1} = 1`. -/
theorem toZ_invFin [Fact q.Prime] {a : Fin q} (ha : toZ a ≠ 0) : toZ (invFin a) = (toZ a)⁻¹ := by
  have h2 := (Fact.out : q.Prime).two_le
  rw [invFin, toZ_powFin]
  refine eq_inv_of_mul_eq_one_left ?_
  rw [← pow_succ, show q - 2 + 1 = q - 1 by omega, ZMod.pow_card_sub_one_eq_one ha]

end Residues

/-- `r` is not a square modulo `q`: `X^2 − r` has no root in `ZMod q`. -/
abbrev NonSquare (q r : ℕ) : Prop :=
  ∀ x : ZMod q, x ^ 2 ≠ (r : ZMod q)

/-- `2` is not a square modulo v1's prime `2^64 − 59`, since `q ≡ 5 (mod 8)`
(`Params.v1_two_not_isSquare`). -/
theorem nonSquare_v1 : NonSquare Params.v1Modulus 2 := fun x hx =>
  Params.v1_two_not_isSquare ⟨x, by rw [← sq, hx, Nat.cast_ofNat]⟩

namespace Fq2

variable {q r : ℕ}

/-- `a + b u ↦ a + b ω` in `QuadraticAlgebra (ZMod q) r 0`, where `ω^2 = r + 0 ω`. -/
def toQA (x : Fq2 q r) : QuadraticAlgebra (ZMod q) (r : ZMod q) 0 :=
  ⟨toZ x.re, toZ x.im⟩

@[simp] theorem re_toQA (x : Fq2 q r) : (toQA x).re = toZ x.re :=
  rfl

@[simp] theorem im_toQA (x : Fq2 q r) : (toQA x).im = toZ x.im :=
  rfl

theorem ext' {x y : Fq2 q r} (h₁ : x.re = y.re) (h₂ : x.im = y.im) : x = y := by
  cases x
  cases y
  cases h₁
  cases h₂
  rfl

theorem toQA_add (x y : Fq2 q r) : toQA (x + y) = toQA x + toQA y := by
  ext <;> exact toZ_add _ _

theorem toQA_neg (x : Fq2 q r) : toQA (-x) = -toQA x := by
  ext <;> exact toZ_neg _

theorem toQA_sub (x y : Fq2 q r) : toQA (x - y) = toQA x - toQA y := by
  ext <;> exact toZ_sub _ _

variable [NeZero q]

theorem toQA_injective : Function.Injective (toQA : Fq2 q r → QuadraticAlgebra (ZMod q) r 0) :=
  fun _ _ h => ext' (toZ_injective (congrArg QuadraticAlgebra.re h))
    (toZ_injective (congrArg QuadraticAlgebra.im h))

theorem toQA_zero : toQA (0 : Fq2 q r) = 0 := by
  ext <;> exact toZ_zero

theorem toQA_one : toQA (1 : Fq2 q r) = 1 := by
  ext
  · exact toZ_one
  · exact toZ_zero

theorem toQA_mul (x y : Fq2 q r) : toQA (x * y) = toQA x * toQA y := by
  ext
  · show toZ (x.re * y.re + Fin.ofNat q r * (x.im * y.im)) = _
    simp only [toZ_add, toZ_mul, toZ_ofNat, QuadraticAlgebra.re_mul, re_toQA, im_toQA]
    ring
  · show toZ (x.re * y.im + x.im * y.re) = _
    simp only [toZ_add, toZ_mul, QuadraticAlgebra.im_mul, re_toQA, im_toQA]
    ring

theorem toQA_nsmul (n : ℕ) (x : Fq2 q r) : toQA (n • x) = n • toQA x := by
  ext
  · show toZ (Fin.ofNat q n * x.re) = _
    rw [toZ_mul, toZ_ofNat, QuadraticAlgebra.re_smul, nsmul_eq_mul, re_toQA]
  · show toZ (Fin.ofNat q n * x.im) = _
    rw [toZ_mul, toZ_ofNat, QuadraticAlgebra.im_smul, nsmul_eq_mul, im_toQA]

theorem toQA_zsmul (n : ℤ) (x : Fq2 q r) : toQA (n • x) = n • toQA x := by
  ext
  · show toZ (ofInt n * x.re) = _
    rw [toZ_mul, toZ_ofInt, QuadraticAlgebra.re_smul, zsmul_eq_mul, re_toQA]
  · show toZ (ofInt n * x.im) = _
    rw [toZ_mul, toZ_ofInt, QuadraticAlgebra.im_smul, zsmul_eq_mul, im_toQA]

theorem toQA_npow (x : Fq2 q r) (n : ℕ) : toQA (x ^ n) = toQA x ^ n := by
  induction n with
  | zero => exact toQA_one
  | succ n ih =>
    show toQA (npow n x * x) = _
    rw [toQA_mul, pow_succ, ← ih]
    rfl

theorem toQA_natCast (n : ℕ) : toQA (n : Fq2 q r) = n := by
  ext
  · exact toZ_ofNat n
  · exact toZ_zero

theorem toQA_intCast (n : ℤ) : toQA (n : Fq2 q r) = n := by
  ext
  · exact toZ_ofInt n
  · exact toZ_zero

/-- The commutative ring pulled back along `toQA`. Its operations are those of `Foundations.Field.Fq2.Basic`. -/
noncomputable abbrev commRingSpec : CommRing (Fq2 q r) :=
  toQA_injective.commRing toQA toQA_zero toQA_one toQA_add toQA_mul toQA_neg toQA_sub toQA_nsmul
    toQA_zsmul toQA_npow toQA_natCast toQA_intCast

/-- The ring structure of `F_{q^2}` on `Fq2 q r`, computing with the operations of
`Foundations.Field.Fq2.Basic`. -/
instance instCommRing : CommRing (Fq2 q r) where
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

/-- The inverse of `toQA`. -/
def ofQA (z : QuadraticAlgebra (ZMod q) (r : ZMod q) 0) : Fq2 q r :=
  ⟨ofZ z.re, ofZ z.im⟩

theorem toQA_ofQA (z : QuadraticAlgebra (ZMod q) (r : ZMod q) 0) : toQA (ofQA z) = z := by
  ext
  · exact toZ_ofZ _
  · exact toZ_ofZ _

theorem ofQA_toQA (x : Fq2 q r) : ofQA (toQA x) = x :=
  toQA_injective (toQA_ofQA _)

/-- `Fq2 q r` and Mathlib's `QuadraticAlgebra (ZMod q) r 0` are isomorphic by
`a + b u ↦ a + b ω`. -/
def equivQA : Fq2 q r ≃+* QuadraticAlgebra (ZMod q) (r : ZMod q) 0 where
  toFun := toQA
  invFun := ofQA
  left_inv := ofQA_toQA
  right_inv := toQA_ofQA
  map_mul' := toQA_mul
  map_add' := toQA_add

theorem equivQA_apply (x : Fq2 q r) : equivQA x = toQA x :=
  rfl

/-- The product of the instance is `Foundations.Field.Fq2.Basic`'s. -/
theorem mul_def (x y : Fq2 q r) :
    x * y = ⟨x.re * y.re + Fin.ofNat q r * (x.im * y.im), x.re * y.im + x.im * y.re⟩ :=
  rfl

theorem toQA_ofBase (c : Fin q) : toQA (ofBase c : Fq2 q r) = ⟨toZ c, 0⟩ := by
  ext
  · rfl
  · exact toZ_zero

/-- `c ↦ c + 0 u`. -/
def ofZHom : ZMod q →+* Fq2 q r where
  toFun c := ofBase (ofZ c)
  map_one' := toQA_injective (by
    rw [toQA_ofBase, toQA_one, toZ_ofZ]
    rfl)
  map_mul' c d := toQA_injective (by
    rw [toQA_mul, toQA_ofBase, toQA_ofBase, toQA_ofBase]
    ext <;> simp [toZ_ofZ])
  map_zero' := toQA_injective (by
    rw [toQA_ofBase, toQA_zero, toZ_ofZ]
    rfl)
  map_add' c d := toQA_injective (by
    rw [toQA_add, toQA_ofBase, toQA_ofBase, toQA_ofBase]
    ext <;> simp [toZ_ofZ])

/-- `F_{q^2}` as a `ZMod q`-algebra by `c ↦ c + 0 u`. -/
instance instAlgebra : Algebra (ZMod q) (Fq2 q r) :=
  ofZHom.toAlgebra

theorem algebraMap_eq (c : ZMod q) : algebraMap (ZMod q) (Fq2 q r) c = ofBase (ofZ c) :=
  rfl

theorem toQA_smul (c : ZMod q) (x : Fq2 q r) : toQA (c • x) = ⟨c * toZ x.re, c * toZ x.im⟩ := by
  rw [Algebra.smul_def, toQA_mul, algebraMap_eq, toQA_ofBase, toZ_ofZ]
  ext <;> simp

/-- The coordinates `(a, b)` of `a + b u` in `ZMod q`, a linear isomorphism. -/
def coordEquiv : Fq2 q r ≃ₗ[ZMod q] (Fin 2 → ZMod q) where
  toFun x i := toZ (x.coord i)
  invFun c := ⟨ofZ (c 0), ofZ (c 1)⟩
  map_add' x y := funext fun i => by
    fin_cases i
    · exact toZ_add x.re y.re
    · exact toZ_add x.im y.im
  map_smul' c x := funext fun i => by
    fin_cases i
    · exact congrArg QuadraticAlgebra.re (toQA_smul c x)
    · exact congrArg QuadraticAlgebra.im (toQA_smul c x)
  left_inv x := ext' (ofZ_toZ _) (ofZ_toZ _)
  right_inv c := funext fun i => by
    fin_cases i
    · exact toZ_ofZ _
    · exact toZ_ofZ _

/-- The basis `1, u` of `F_{q^2}` over `ZMod q`: DR-003's `bE` with `ν = 2`. -/
noncomputable def basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r) :=
  Module.Basis.ofEquivFun coordEquiv

theorem basis_repr (x : Fq2 q r) (i : Fin 2) : basis.repr x i = toZ (x.coord i) :=
  Module.Basis.ofEquivFun_repr_apply _ _ _

theorem ofZ_one : ofZ (1 : ZMod q) = 1 :=
  toZ_injective (by rw [toZ_ofZ, toZ_one])

theorem ofZ_zero : ofZ (0 : ZMod q) = 0 :=
  toZ_injective (by rw [toZ_ofZ, toZ_zero])

theorem basis_zero : (basis 0 : Fq2 q r) = 1 := by
  rw [basis, Module.Basis.coe_ofEquivFun]
  exact ext' (by simp [coordEquiv, ofZ_one]; rfl) (by simp [coordEquiv, ofZ_zero]; rfl)

theorem basis_one : (basis 1 : Fq2 q r) = ⟨0, 1⟩ := by
  rw [basis, Module.Basis.coe_ofEquivFun]
  exact ext' (by simp [coordEquiv, ofZ_zero]) (by simp [coordEquiv, ofZ_one])

/-- Conjugation `a + b u ↦ a − b u`. -/
def conj (x : Fq2 q r) : Fq2 q r :=
  ⟨x.re, -x.im⟩

omit [NeZero q] in
theorem toQA_conj (x : Fq2 q r) : toQA (conj x) = star (toQA x) := by
  ext
  · show toZ x.re = (star (toQA x)).re
    rw [QuadraticAlgebra.re_star, re_toQA, im_toQA, zero_mul, add_zero]
  · show toZ (-x.im) = (star (toQA x)).im
    rw [QuadraticAlgebra.im_star, toZ_neg, im_toQA]

/-- Conjugation as a map of `ZMod q`-algebras: it fixes `ZMod q` and sends `u` to `−u`
(`conjAlgHom_basis_one`), and it is an involution (`conjAlgHom_conjAlgHom`). DR-015 reads it for
the closed forms of `ẽ_0` and `ẽ_1` over `eq(r, ·)` and `eq(r̄, ·)`. -/
def conjAlgHom : Fq2 q r →ₐ[ZMod q] Fq2 q r where
  toFun := conj
  map_one' := toQA_injective (by rw [toQA_conj, toQA_one, star_one])
  map_mul' x y := toQA_injective (by
    rw [toQA_conj, toQA_mul, toQA_mul, toQA_conj, toQA_conj, star_mul'])
  map_zero' := toQA_injective (by rw [toQA_conj, toQA_zero, star_zero])
  map_add' x y := toQA_injective (by
    rw [toQA_conj, toQA_add, toQA_add, toQA_conj, toQA_conj, star_add])
  commutes' c := toQA_injective (by
    show toQA (conj (algebraMap (ZMod q) (Fq2 q r) c)) = toQA (algebraMap (ZMod q) (Fq2 q r) c)
    rw [toQA_conj, algebraMap_eq, toQA_ofBase]
    ext <;> simp [QuadraticAlgebra.re_star, QuadraticAlgebra.im_star])

theorem conjAlgHom_apply (x : Fq2 q r) : conjAlgHom x = conj x :=
  rfl

theorem conjAlgHom_basis_one : conjAlgHom (basis 1 : Fq2 q r) = -basis 1 :=
  toQA_injective (by
    rw [conjAlgHom_apply, toQA_conj, toQA_neg, basis_one]
    ext <;> simp [QuadraticAlgebra.re_star, QuadraticAlgebra.im_star, toZ_zero])

theorem conjAlgHom_conjAlgHom (x : Fq2 q r) : conjAlgHom (conjAlgHom x) = x :=
  toQA_injective (by rw [conjAlgHom_apply, conjAlgHom_apply, toQA_conj, toQA_conj, star_star])

theorem toZ_norm (x : Fq2 q r) : toZ x.norm = (toQA x).norm := by
  rw [norm, toZ_sub, toZ_mul, toZ_mul, toZ_mul, toZ_ofNat, QuadraticAlgebra.norm_def, re_toQA,
    im_toQA]
  ring

section Field

variable [Fact q.Prime] [hr : Fact (NonSquare q r)]

instance factNoRoot : Fact (∀ s : ZMod q, s ^ 2 ≠ (r : ZMod q) + 0 * s) :=
  ⟨fun s h => hr.out s (by rw [h, zero_mul, add_zero])⟩

theorem toQA_inv (x : Fq2 q r) : toQA x⁻¹ = (toQA x)⁻¹ := by
  by_cases hx : toQA x = 0
  · obtain rfl : x = 0 := toQA_injective (hx.trans toQA_zero.symm)
    rw [toQA_zero, inv_zero]
    ext
    · show toZ (0 * invFin _) = 0
      rw [toZ_mul, toZ_zero, zero_mul]
    · show toZ (-(0 * invFin _)) = 0
      rw [toZ_neg, toZ_mul, toZ_zero, zero_mul, neg_zero]
  · have hn : toZ x.norm ≠ 0 := by
      rwa [toZ_norm, ne_eq, QuadraticAlgebra.norm_eq_zero_iff_eq_zero]
    ext
    · show toZ (x.re * invFin x.norm) = _
      rw [toZ_mul, toZ_invFin hn, toZ_norm, QuadraticAlgebra.inv_def, QuadraticAlgebra.re_smul,
        QuadraticAlgebra.re_star, re_toQA, smul_eq_mul]
      ring
    · show toZ (-(x.im * invFin x.norm)) = _
      rw [toZ_neg, toZ_mul, toZ_invFin hn, toZ_norm, QuadraticAlgebra.inv_def,
        QuadraticAlgebra.im_smul, QuadraticAlgebra.im_star, im_toQA, smul_eq_mul]
      ring

theorem mul_inv_cancel' (x : Fq2 q r) (hx : x ≠ 0) : x * x⁻¹ = 1 :=
  toQA_injective (by
    rw [toQA_mul, toQA_inv, toQA_one, mul_inv_cancel₀]
    exact fun h => hx (toQA_injective (h.trans toQA_zero.symm)))

theorem inv_zero' : (0 : Fq2 q r)⁻¹ = 0 :=
  toQA_injective (by rw [toQA_inv, toQA_zero, inv_zero])

omit hr in
theorem zero_ne_one' : (0 : Fq2 q r) ≠ 1 := fun h => by
  have h' : toZ (0 : Fin q) = toZ (1 : Fin q) := congrArg (fun x => toZ x.re) h
  rw [toZ_zero, toZ_one] at h'
  exact zero_ne_one h'

/-- `F_{q^2}` is a field, with the computable inverse of `Foundations.Field.Fq2.Basic`. -/
instance instField : Field (Fq2 q r) where
  __ := instCommRing
  inv := Inv.inv
  exists_pair_ne := ⟨0, 1, zero_ne_one'⟩
  mul_inv_cancel := mul_inv_cancel'
  inv_zero := inv_zero'
  nnqsmul := _
  qsmul := _

end Field

end Fq2

end ProtogaLattice.Exec
