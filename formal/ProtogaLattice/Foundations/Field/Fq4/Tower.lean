import ProtogaLattice.Foundations.Field.Fq4.Field
import Mathlib.RingTheory.AlgebraTower

/-!
# `F_{q^4}` as a quadratic extension of `F_{q^2}`

`Fq4 q r` is built as a tower over `Fq2 q r` (`Foundations.Field.Fq4.Basic`): an element is
`a + b v` with `a, b` in `Fq2 q r` and `v^2 = u`. `Foundations.Field.Fq4.Field` makes it a field
and a `ZMod q`-algebra with the coordinates `1, u, v, u v`. This module states the middle step:
`Fq4 q r` is an algebra over `Fq2 q r`, of degree 2, compatible with both structures over
`ZMod q`.

* `instAlgebraE`, `algebraMap_E_eq`: the embedding `c ↦ c + 0 v`.
* `instIsScalarTower`: `ZMod q → Fq2 q r → Fq4 q r` is a tower.
* `gen`, `gen_mul_gen`, `eq_lo_add_hi_gen`: `v`, with `v^2 = u`, and `x = lo + hi · v`.
* `towerEquiv`, `towerBasis`, `towerBasis_zero`, `towerBasis_one`: the coordinates `(lo, hi)`,
  an `Fq2 q r`-linear isomorphism, and the basis `1, v`.
* `finrank_tower`: the degree over `Fq2 q r` is 2.
* `algEquivQA`: `Fq4 q r` is `Fq2 q r [ω] / (ω^2 − u)`, as algebras over `Fq2 q r`.
* `basis`, `basis_repr`: the basis `1, u, v, u v` over `ZMod q`.
* `coordEquiv_tower`: the four coordinates over `ZMod q` are the two coordinates over
  `ZMod q` of each of the two coordinates over `Fq2 q r`.
-/

namespace ProtogaLattice.Exec.Fq4

variable {q r : ℕ} [NeZero q]

/-- `F_{q^4}` as an algebra over `F_{q^2}` by `c ↦ c + 0 v`. -/
instance instAlgebraE : Algebra (Fq2 q r) (Fq4 q r) :=
  ofEHom.toAlgebra

theorem algebraMap_E_eq (c : Fq2 q r) : algebraMap (Fq2 q r) (Fq4 q r) c = ofE c :=
  rfl

instance instIsScalarTower : IsScalarTower (ZMod q) (Fq2 q r) (Fq4 q r) :=
  IsScalarTower.of_algebraMap_eq fun c => algebraMap_eq c

theorem smul_E_def (e : Fq2 q r) (x : Fq4 q r) : e • x = ⟨e * x.lo, e * x.hi⟩ := by
  rw [Algebra.smul_def, algebraMap_E_eq, ofE_mul]
  rfl

/-- `v = 0 + 1 v`, the root of `X^2 − u`. -/
def gen : Fq4 q r :=
  ⟨0, 1⟩

/-- `v^2 = u`. -/
theorem gen_mul_gen : (gen * gen : Fq4 q r) = ofE Fq2.root :=
  toQA_injective (by
    rw [toQA_mul, toQA_ofE]
    ext <;> simp [gen])

/-- `x = lo + hi · v`. -/
theorem eq_lo_add_hi_gen (x : Fq4 q r) : x = ofE x.lo + ofE x.hi * gen :=
  toQA_injective (by
    rw [toQA_add, toQA_mul, toQA_ofE, toQA_ofE]
    ext <;> simp [gen])

/-- The coordinates `(lo, hi)` of `lo + hi v` over `F_{q^2}`, a linear isomorphism. -/
def towerEquiv : Fq4 q r ≃ₗ[Fq2 q r] (Fin 2 → Fq2 q r) where
  toFun x i := if i = 0 then x.lo else x.hi
  invFun c := ⟨c 0, c 1⟩
  map_add' x y := funext fun i => by
    fin_cases i <;> rfl
  map_smul' e x := funext fun i => by
    rw [smul_E_def]
    fin_cases i <;> rfl
  left_inv _ := rfl
  right_inv c := funext fun i => by
    fin_cases i <;> rfl

theorem towerEquiv_zero (x : Fq4 q r) : towerEquiv x 0 = x.lo :=
  rfl

theorem towerEquiv_one (x : Fq4 q r) : towerEquiv x 1 = x.hi :=
  rfl

/-- The basis `1, v` of `F_{q^4}` over `F_{q^2}`. -/
noncomputable def towerBasis : Module.Basis (Fin 2) (Fq2 q r) (Fq4 q r) :=
  Module.Basis.ofEquivFun towerEquiv

theorem towerBasis_repr (x : Fq4 q r) (i : Fin 2) :
    towerBasis.repr x i = if i = 0 then x.lo else x.hi :=
  Module.Basis.ofEquivFun_repr_apply _ _ _

theorem towerBasis_zero : (towerBasis 0 : Fq4 q r) = 1 := by
  rw [towerBasis, Module.Basis.coe_ofEquivFun]
  exact ext' (by simp [towerEquiv]; rfl) (by simp [towerEquiv]; rfl)

theorem towerBasis_one : (towerBasis 1 : Fq4 q r) = gen := by
  rw [towerBasis, Module.Basis.coe_ofEquivFun]
  exact ext' (by simp [towerEquiv, gen]) (by simp [towerEquiv, gen])

/-- **`F_{q^4}` has degree 2 over `F_{q^2}`.** -/
theorem finrank_tower [Fact q.Prime] [Fact (NonSquare q r)] :
    Module.finrank (Fq2 q r) (Fq4 q r) = 2 := by
  rw [Module.finrank_eq_card_basis towerBasis, Fintype.card_fin]

/-- **`F_{q^4} = F_{q^2}[ω] / (ω^2 − u)`**, as algebras over `F_{q^2}`. -/
def algEquivQA : Fq4 q r ≃ₐ[Fq2 q r] QuadraticAlgebra (Fq2 q r) Fq2.root 0 :=
  { equivQA with
    commutes' := fun c => by
      show toQA (ofE c) = _
      rw [toQA_ofE]
      rfl }

theorem algEquivQA_apply (x : Fq4 q r) : algEquivQA x = toQA x :=
  rfl

/-- The basis `1, u, v, u v` of `F_{q^4}` over `ZMod q`. -/
noncomputable def basis : Module.Basis (Fin 4) (ZMod q) (Fq4 q r) :=
  Module.Basis.ofEquivFun coordEquiv

theorem basis_repr (x : Fq4 q r) (i : Fin 4) : basis.repr x i = toZ (x.coord i) :=
  Module.Basis.ofEquivFun_repr_apply _ _ _

/-- **The four coordinates over `ZMod q` through the tower**: coordinate `2 a + b` of `x` is
coordinate `b` over `ZMod q` of coordinate `a` of `x` over `F_{q^2}`. -/
theorem coordEquiv_tower (x : Fq4 q r) (a b : Fin 2) :
    coordEquiv x ⟨2 * a.val + b.val, by omega⟩ = Fq2.coordEquiv (towerEquiv x a) b := by
  fin_cases a <;> fin_cases b <;> rfl

end ProtogaLattice.Exec.Fq4
