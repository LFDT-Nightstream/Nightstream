import ProtogaLattice.Foundations.Field.Fq4.Basic
import ProtogaLattice.Foundations.Field.Fq2.Field

/-!
# The executable field computes `F_{q^4}`

Roadmap of variant R, unit U2. The compiled accumulation verifier
(`Spec.Accumulation.Hash.Compiled`) takes any field `K` with `[Algebra (ZMod q) K]` and
coordinates `K ≃ₗ[ZMod q] (Fin 4 → ZMod q)`. This module makes `Fq4 q r` of
`Foundations.Field.Fq4.Basic` such a field, for a prime `q`, a non-square `r` modulo `q`
(`NonSquare q r`) and `u` not a square in `Fq2 q r` (`TowerNonSquare q r`).

* `toQA` maps `a + b v` to `a + b ω` in Mathlib's `QuadraticAlgebra (Fq2 q r) u 0`, where
  `ω^2 = u`, and commutes with every operation. `QuadraticAlgebra` is a field when `X^2 − u` has
  no root, so `Fq4 q r` is a field with the computable operations as data (`instField`).
* `towerNonSquare_of_neg`: `u` is not a square in `Fq2 q r` when `−r` is not a square modulo `q`.
  A square root `a + b u` of `u` has `a^2 + r b^2 = 0` and `2 a b = 1`, so `(a / b)^2 = −r`.
* `towerNonSquare_v1`: at v1's prime `2^64 − 59` and `r = 2`, `−2` is not a square, because `−1`
  is one (`q ≡ 1 (mod 4)`) and `2` is not. So v1 takes `K = F_q[v]/(v^4 − 2)`.
* `instAlgebra` is `c ↦ c + 0 u + 0 v`, and `coordEquiv` lists the coordinates on the basis
  `1, u, v, u v`, with `coordEquiv 1 = (1, 0, 0, 0)` (`coordEquiv_one`).
* `card`: `Fq4 q r` has `q^4` elements.
* `add_def`, `mul_def`, `inv_def`, `norm_def` state the operations on the coordinates in
  `Fq2 q r`, and `mul_coord` states the product on the four coordinates in `F_q`: with
  `x = x₀ + x₁ v + x₂ v^2 + x₃ v^3`, coefficient `k` of `x y` is
  `∑_{i + j = k} x_i y_j + r ∑_{i + j = k + 4} x_i y_j`.
-/

namespace ProtogaLattice.Exec

/-- `u` is not a square in `F_{q^2} = ℤ_q[u]/(u^2 − r)`: `X^2 − u` has no root in `Fq2 q r`. -/
abbrev TowerNonSquare (q r : ℕ) [NeZero q] : Prop :=
  ∀ x : Fq2 q r, x * x ≠ Fq2.root

/-- `u` is not a square in `Fq2 q r` when `−r` is not a square modulo the prime `q`. -/
theorem towerNonSquare_of_neg {q r : ℕ} [NeZero q] [Fact q.Prime]
    (h : ∀ x : ZMod q, x ^ 2 ≠ -(r : ZMod q)) : TowerNonSquare q r := fun x hx => by
  have hre : toZ x.re * toZ x.re + (r : ZMod q) * (toZ x.im * toZ x.im) = 0 := by
    have := congrArg (fun z : Fq2 q r => toZ z.re) hx
    simpa only [Fq2.mul_def, Fq2.root, toZ_add, toZ_mul, toZ_ofNat, toZ_zero] using this
  have him : toZ x.re * toZ x.im + toZ x.im * toZ x.re = 1 := by
    have := congrArg (fun z : Fq2 q r => toZ z.im) hx
    simpa only [Fq2.mul_def, Fq2.root, toZ_add, toZ_mul, toZ_one] using this
  have hb : toZ x.im ≠ 0 := fun hb => by
    rw [hb, mul_zero, zero_mul, add_zero] at him
    exact zero_ne_one him
  refine h (toZ x.re / toZ x.im) ?_
  field_simp
  linear_combination hre

/-- At v1's prime `2^64 − 59`, `u` is not a square in `F_q[u]/(u^2 − 2)`: `−1` is a square
(`Params.v1Modulus_mod_four`) and `2` is not (`Params.v1_two_not_isSquare`). -/
theorem towerNonSquare_v1 : TowerNonSquare Params.v1Modulus 2 :=
  towerNonSquare_of_neg fun x hx => by
    obtain ⟨y, hy⟩ := (ZMod.exists_sq_eq_neg_one_iff (p := Params.v1Modulus)).mpr
      (by rw [Params.v1Modulus_mod_four]; norm_num)
    refine Params.v1_two_not_isSquare ⟨x * y, ?_⟩
    push_cast at hx
    linear_combination (-(y * y)) * hx + (-2) * hy

/-- `towerNonSquare_v1` as the fact `Fq4`'s field instance reads. -/
theorem fact_towerNonSquare_v1 : Fact (TowerNonSquare Params.v1Modulus 2) := ⟨towerNonSquare_v1⟩

namespace Fq4

variable {q r : ℕ}

theorem ext' {x y : Fq4 q r} (h₁ : x.lo = y.lo) (h₂ : x.hi = y.hi) : x = y := by
  cases x
  cases y
  cases h₁
  cases h₂
  rfl

variable [NeZero q]

/-- `a + b v ↦ a + b ω` in `QuadraticAlgebra (Fq2 q r) u 0`, where `ω^2 = u + 0 ω`. -/
def toQA (x : Fq4 q r) : QuadraticAlgebra (Fq2 q r) Fq2.root 0 :=
  ⟨x.lo, x.hi⟩

@[simp] theorem re_toQA (x : Fq4 q r) : (toQA x).re = x.lo :=
  rfl

@[simp] theorem im_toQA (x : Fq4 q r) : (toQA x).im = x.hi :=
  rfl

theorem toQA_injective :
    Function.Injective (toQA : Fq4 q r → QuadraticAlgebra (Fq2 q r) Fq2.root 0) :=
  fun _ _ h => ext' (congrArg QuadraticAlgebra.re h) (congrArg QuadraticAlgebra.im h)

/-- `Fq2.mulRoot` is the product with `u`. -/
theorem _root_.ProtogaLattice.Exec.Fq2.mulRoot_eq (z : Fq2 q r) : z.mulRoot = Fq2.root * z :=
  Fq2.toQA_injective (by
    rw [Fq2.toQA_mul]
    ext
    · show toZ (Fin.ofNat q r * z.im) = _
      rw [toZ_mul, toZ_ofNat, QuadraticAlgebra.re_mul]
      show _ = toZ (0 : Fin q) * _ + _ * toZ (1 : Fin q) * _
      rw [toZ_zero, toZ_one, zero_mul, zero_add, mul_one]
      rfl
    · show toZ z.re = _
      rw [QuadraticAlgebra.im_mul]
      show _ = toZ (0 : Fin q) * _ + toZ (1 : Fin q) * _ + 0 * toZ (1 : Fin q) * _
      rw [toZ_zero, toZ_one, zero_mul, zero_add, one_mul, zero_mul, zero_mul, add_zero]
      rfl)

theorem toQA_zero : toQA (0 : Fq4 q r) = 0 :=
  rfl

theorem toQA_one : toQA (1 : Fq4 q r) = 1 :=
  rfl

theorem toQA_add (x y : Fq4 q r) : toQA (x + y) = toQA x + toQA y :=
  rfl

theorem toQA_neg (x : Fq4 q r) : toQA (-x) = -toQA x :=
  rfl

theorem toQA_sub (x y : Fq4 q r) : toQA (x - y) = toQA x - toQA y :=
  rfl

theorem toQA_mul (x y : Fq4 q r) : toQA (x * y) = toQA x * toQA y := by
  ext
  · show x.lo * y.lo + (x.hi * y.hi).mulRoot = _
    rw [Fq2.mulRoot_eq, QuadraticAlgebra.re_mul, re_toQA, im_toQA, re_toQA, im_toQA, mul_assoc]
  · show x.lo * y.hi + x.hi * y.lo = _
    rw [QuadraticAlgebra.im_mul, re_toQA, im_toQA, re_toQA, im_toQA, zero_mul, zero_mul, add_zero]

theorem toQA_nsmul (n : ℕ) (x : Fq4 q r) : toQA (n • x) = n • toQA x :=
  rfl

theorem toQA_zsmul (n : ℤ) (x : Fq4 q r) : toQA (n • x) = n • toQA x :=
  rfl

theorem toQA_npow (x : Fq4 q r) (n : ℕ) : toQA (x ^ n) = toQA x ^ n := by
  induction n with
  | zero => exact toQA_one
  | succ n ih =>
    show toQA (npow n x * x) = _
    rw [toQA_mul, pow_succ, ← ih]
    rfl

theorem toQA_natCast (n : ℕ) : toQA (n : Fq4 q r) = n :=
  rfl

theorem toQA_intCast (n : ℤ) : toQA (n : Fq4 q r) = n :=
  rfl

/-- The commutative ring pulled back along `toQA`. Its operations are those of
`Foundations.Field.Fq4.Basic`. -/
noncomputable abbrev commRingSpec : CommRing (Fq4 q r) :=
  toQA_injective.commRing toQA toQA_zero toQA_one toQA_add toQA_mul toQA_neg toQA_sub toQA_nsmul
    toQA_zsmul toQA_npow toQA_natCast toQA_intCast

/-- The ring structure of `F_{q^4}` on `Fq4 q r`, computing with the operations of
`Foundations.Field.Fq4.Basic`. -/
instance instCommRing : CommRing (Fq4 q r) where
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

omit [NeZero q] in
/-- The sum of the instance is `Foundations.Field.Fq4.Basic`'s. -/
theorem add_def (x y : Fq4 q r) : x + y = ⟨x.lo + y.lo, x.hi + y.hi⟩ :=
  rfl

/-- The product of the instance is `Foundations.Field.Fq4.Basic`'s:
`(a + b v)(c + d v) = (a c + u b d) + (a d + b c) v`. -/
theorem mul_def (x y : Fq4 q r) :
    x * y = ⟨x.lo * y.lo + (x.hi * y.hi).mulRoot, x.lo * y.hi + x.hi * y.lo⟩ :=
  rfl

/-- The norm over `Fq2 q r` is `a^2 − u b^2`. -/
theorem norm_def (x : Fq4 q r) : x.norm = x.lo * x.lo - (x.hi * x.hi).mulRoot :=
  rfl

/-- The inverse of the instance is `Foundations.Field.Fq4.Basic`'s:
`(a + b v)⁻¹ = (a − b v) · (a^2 − u b^2)⁻¹`. -/
theorem inv_def (x : Fq4 q r) : x⁻¹ = ⟨x.lo * x.norm⁻¹, -(x.hi * x.norm⁻¹)⟩ :=
  rfl

/-- The product on the four coordinates in `F_q`. With `x = x₀ + x₁ v + x₂ v^2 + x₃ v^3`, where
`x₀ = x.lo.re`, `x₁ = x.hi.re`, `x₂ = x.lo.im` and `x₃ = x.hi.im`, coefficient `k` of `x y` is
`∑_{i + j = k} x_i y_j + r ∑_{i + j = k + 4} x_i y_j`. -/
theorem mul_coord (x y : Fq4 q r) :
    toZ (x * y).lo.re = toZ x.lo.re * toZ y.lo.re + r * (toZ x.hi.re * toZ y.hi.im +
        toZ x.lo.im * toZ y.lo.im + toZ x.hi.im * toZ y.hi.re) ∧
      toZ (x * y).hi.re = toZ x.lo.re * toZ y.hi.re + toZ x.hi.re * toZ y.lo.re +
        r * (toZ x.lo.im * toZ y.hi.im + toZ x.hi.im * toZ y.lo.im) ∧
      toZ (x * y).lo.im = toZ x.lo.re * toZ y.lo.im + toZ x.hi.re * toZ y.hi.re +
        toZ x.lo.im * toZ y.lo.re + r * (toZ x.hi.im * toZ y.hi.im) ∧
      toZ (x * y).hi.im = toZ x.lo.re * toZ y.hi.im + toZ x.hi.re * toZ y.lo.im +
        toZ x.lo.im * toZ y.hi.re + toZ x.hi.im * toZ y.lo.re := by
  have e : ∀ a b : Fq2 q r, (a + b).re = a.re + b.re ∧ (a + b).im = a.im + b.im :=
    fun _ _ => ⟨rfl, rfl⟩
  simp only [mul_def, Fq2.mulRoot, Fq2.mul_def, fun a b => (e a b).1, fun a b => (e a b).2,
    toZ_add, toZ_mul, toZ_ofNat]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> ring

/-- The inverse of `toQA`. -/
def ofQA (z : QuadraticAlgebra (Fq2 q r) Fq2.root 0) : Fq4 q r :=
  ⟨z.re, z.im⟩

theorem toQA_ofQA (z : QuadraticAlgebra (Fq2 q r) Fq2.root 0) : toQA (ofQA z) = z :=
  rfl

theorem ofQA_toQA (x : Fq4 q r) : ofQA (toQA x) = x :=
  rfl

/-- `Fq4 q r` and Mathlib's `QuadraticAlgebra (Fq2 q r) u 0` are isomorphic by
`a + b v ↦ a + b ω`. -/
def equivQA : Fq4 q r ≃+* QuadraticAlgebra (Fq2 q r) Fq2.root 0 where
  toFun := toQA
  invFun := ofQA
  left_inv := ofQA_toQA
  right_inv := toQA_ofQA
  map_mul' := toQA_mul
  map_add' := toQA_add

theorem equivQA_apply (x : Fq4 q r) : equivQA x = toQA x :=
  rfl

theorem toQA_ofE (c : Fq2 q r) : toQA (ofE c : Fq4 q r) = ⟨c, 0⟩ :=
  rfl

/-- `c ↦ c + 0 v`. -/
def ofEHom : Fq2 q r →+* Fq4 q r where
  toFun := ofE
  map_one' := rfl
  map_mul' c d := toQA_injective (by
    rw [toQA_mul, toQA_ofE, toQA_ofE, toQA_ofE]
    ext <;> simp)
  map_zero' := rfl
  map_add' c d := toQA_injective (by
    rw [toQA_add, toQA_ofE, toQA_ofE, toQA_ofE]
    ext <;> simp)

/-- `F_{q^4}` as a `ZMod q`-algebra by `c ↦ c + 0 u + 0 v`. -/
instance instAlgebra : Algebra (ZMod q) (Fq4 q r) :=
  (ofEHom.comp Fq2.ofZHom).toAlgebra

theorem algebraMap_eq (c : ZMod q) :
    algebraMap (ZMod q) (Fq4 q r) c = ofE (algebraMap (ZMod q) (Fq2 q r) c) :=
  rfl

/-- An element of `F_q` in `F_{q^4}`, from its residue. -/
theorem algebraMap_toZ (c : Fin q) :
    algebraMap (ZMod q) (Fq4 q r) (toZ c) = ofE (Fq2.ofBase c) := by
  rw [algebraMap_eq, Fq2.algebraMap_eq, ofZ_toZ]

/-- The product with `e + 0 v` is `scaleE e`. -/
theorem ofE_mul (e : Fq2 q r) (x : Fq4 q r) : ofE e * x = scaleE e x :=
  toQA_injective (by
    rw [toQA_mul, toQA_ofE]
    ext <;> simp [scaleE])

/-- `scale c` is `scaleE` of `c + 0 u`. -/
theorem scale_eq_scaleE (c : Fin q) (x : Fq4 q r) : scale c x = scaleE (Fq2.ofBase c) x :=
  ext' (Fq2.toQA_injective (by
      rw [show (scaleE (Fq2.ofBase c) x).lo = Fq2.ofBase c * x.lo from rfl, Fq2.toQA_mul,
        Fq2.toQA_ofBase]
      ext <;> simp [scale, toZ_mul]))
    (Fq2.toQA_injective (by
      rw [show (scaleE (Fq2.ofBase c) x).hi = Fq2.ofBase c * x.hi from rfl, Fq2.toQA_mul,
        Fq2.toQA_ofBase]
      ext <;> simp [scale, toZ_mul]))

/-- The product with `c + 0 u + 0 v` is `scale c`. -/
theorem ofBase_mul (c : Fin q) (x : Fq4 q r) : ofE (Fq2.ofBase c) * x = scale c x := by
  rw [ofE_mul, scale_eq_scaleE]

theorem smul_def' (c : ZMod q) (x : Fq4 q r) : c • x = ⟨c • x.lo, c • x.hi⟩ := by
  rw [Algebra.smul_def, algebraMap_eq, ofE_mul, Algebra.smul_def, Algebra.smul_def]
  rfl

/-- The coordinates of `x` in `ZMod q` on the basis `1, u, v, u v`, a linear isomorphism. -/
def coordEquiv : Fq4 q r ≃ₗ[ZMod q] (Fin 4 → ZMod q) where
  toFun x i := toZ (x.coord i)
  invFun c := ⟨⟨ofZ (c 0), ofZ (c 1)⟩, ⟨ofZ (c 2), ofZ (c 3)⟩⟩
  map_add' x y := funext fun i => by
    fin_cases i
    · exact toZ_add x.lo.re y.lo.re
    · exact toZ_add x.lo.im y.lo.im
    · exact toZ_add x.hi.re y.hi.re
    · exact toZ_add x.hi.im y.hi.im
  map_smul' c x := funext fun i => by
    rw [smul_def']
    fin_cases i
    · exact congrArg QuadraticAlgebra.re (Fq2.toQA_smul c x.lo)
    · exact congrArg QuadraticAlgebra.im (Fq2.toQA_smul c x.lo)
    · exact congrArg QuadraticAlgebra.re (Fq2.toQA_smul c x.hi)
    · exact congrArg QuadraticAlgebra.im (Fq2.toQA_smul c x.hi)
  left_inv x := ext' (Fq2.ext' (ofZ_toZ _) (ofZ_toZ _)) (Fq2.ext' (ofZ_toZ _) (ofZ_toZ _))
  right_inv c := funext fun i => by
    fin_cases i
    · exact toZ_ofZ _
    · exact toZ_ofZ _
    · exact toZ_ofZ _
    · exact toZ_ofZ _

theorem coordEquiv_apply (x : Fq4 q r) (i : Fin 4) : coordEquiv x i = toZ (x.coord i) :=
  rfl

/-- The coordinates of `1` are `(1, 0, 0, 0)`. -/
theorem coordEquiv_one : coordEquiv (1 : Fq4 q r) = Pi.single 0 1 := funext fun i => by
  fin_cases i
  · exact toZ_one
  · exact toZ_zero
  · exact toZ_zero
  · exact toZ_zero

/-- `F_{q^4}` by its four coordinates in `F_q`. -/
instance instFintype : Fintype (Fq4 q r) :=
  Fintype.ofEquiv ((Fin q × Fin q) × (Fin q × Fin q))
    ⟨fun p => ⟨⟨p.1.1, p.1.2⟩, ⟨p.2.1, p.2.2⟩⟩, fun x => ((x.lo.re, x.lo.im), (x.hi.re, x.hi.im)),
      fun _ => rfl, fun _ => rfl⟩

omit [NeZero q] in
/-- `F_{q^4}` has `q^4` elements. -/
theorem card (q r : ℕ) : Fintype.card (Fq4 q r) = q ^ 4 := by
  rw [Fintype.ofEquiv_card, Fintype.card_prod, Fintype.card_prod, Fintype.card_fin]
  ring

section Field

variable [Fact q.Prime] [Fact (NonSquare q r)] [ht : Fact (TowerNonSquare q r)]

instance factNoRoot : Fact (∀ s : Fq2 q r, s ^ 2 ≠ (Fq2.root : Fq2 q r) + 0 * s) :=
  ⟨fun s h => ht.out s (by rw [← sq, h, zero_mul, add_zero])⟩

omit ht in
theorem toQA_norm (x : Fq4 q r) : x.norm = (toQA x).norm := by
  rw [norm_def, Fq2.mulRoot_eq, QuadraticAlgebra.norm_def, re_toQA, im_toQA]
  ring

omit ht in
theorem toQA_inv (x : Fq4 q r) : toQA x⁻¹ = (toQA x)⁻¹ := by
  ext
  · show x.lo * x.norm⁻¹ = _
    rw [toQA_norm, QuadraticAlgebra.inv_def, QuadraticAlgebra.re_smul, QuadraticAlgebra.re_star,
      re_toQA, im_toQA, smul_eq_mul]
    ring
  · show -(x.hi * x.norm⁻¹) = _
    rw [toQA_norm, QuadraticAlgebra.inv_def, QuadraticAlgebra.im_smul, QuadraticAlgebra.im_star,
      im_toQA, smul_eq_mul]
    ring

theorem mul_inv_cancel' (x : Fq4 q r) (hx : x ≠ 0) : x * x⁻¹ = 1 :=
  toQA_injective (by
    rw [toQA_mul, toQA_inv, toQA_one, mul_inv_cancel₀]
    exact fun h => hx (toQA_injective (h.trans toQA_zero.symm)))

theorem inv_zero' : (0 : Fq4 q r)⁻¹ = 0 :=
  toQA_injective (by rw [toQA_inv, toQA_zero, inv_zero])

/-- `F_{q^4}` is a field, with the computable inverse of `Foundations.Field.Fq4.Basic`. -/
instance instField : Field (Fq4 q r) where
  __ := instCommRing
  inv := Inv.inv
  exists_pair_ne := ⟨0, 1, fun h => zero_ne_one (congrArg Fq4.lo h)⟩
  mul_inv_cancel := mul_inv_cancel'
  inv_zero := inv_zero'
  nnqsmul := _
  qsmul := _

end Field

end Fq4

end ProtogaLattice.Exec
