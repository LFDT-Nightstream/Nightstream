import ProtogaLattice.Foundations.Norms.Norm
import Mathlib.Data.ZMod.ValMinAbs
import Mathlib.LinearAlgebra.Basis.Defs
import Mathlib.Algebra.Algebra.Defs

/-!
# The centred norms of a `ℤ_q`-algebra with a coefficient basis: a `NormModel`

Decision records: DR-012, item 5, and `paper/decisions/DR-022-field-ring.md`. Paper: Section 2.1
(`‖·‖ = ‖·‖_∞`) and equation (1) of Section 2.4, lines 159–200 of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

A residue `a ∈ ℤ_q` has the centred absolute value `cabs a = |a.valMinAbs|`, where `valMinAbs` is
the representative in `(−q/2, q/2]`; it is the least `|z|` over the integers `z ≡ a`
(`cabs_le_natAbs`). Let `R` be a commutative `ℤ_q`-algebra with a basis `b_0, …, b_{n−1}`, and
write `x_j` for the coordinates of `x` in it.

* `basisInfNorm b x = max_j cabs x_j`, the paper's `‖x‖_∞`.
* `basisRow b c k = ∑_j cabs (c b_j)_k` is row `k` of the centred matrix of `x ↦ c x`, and
  `basisOpNorm b c = max_k basisRow b c k` is its ℓ∞ operator norm, equation (1)'s expansion
  factor computed exactly.

Coordinate `k` of `c x` is `∑_j x_j (c b_j)_k` (`repr_mul_eq_sum`), so
`cabs (c x)_k ≤ ∑_j cabs x_j · cabs (c b_j)_k` (`cabs_repr_mul_le`, using
`cabs (a b) ≤ cabs a · cabs b`, `cabs_mul_le`). Hence `‖c x‖_∞ ≤ ‖c‖_op ‖x‖_∞`, and because
`(a c) b_j = a (c b_j)`, the operator norm is submultiplicative. `basisNorm b` packages the laws as
a `NormModel`. Nothing here depends on the ring's modulus: `Foundations.Ring.Nega.Norm` applies it to
`ℤ_q[X]/(X^N + 1)`.

An integer in `[−a, a]` is its own centred residue modulo `q ≥ 2a + 1`
(`valMinAbs_intCast_of_mem_Icc`), which both challenge sets use.
-/

namespace ProtogaLattice.Math

open Finset

section centred

variable {q : ℕ}

/-- The centred absolute value of `a ∈ ℤ_q`: `|a|` for the representative `a ∈ (−q/2, q/2]`. -/
def cabs (a : ZMod q) : ℕ := a.valMinAbs.natAbs

theorem cabs_zero : cabs (0 : ZMod q) = 0 := by
  simp [cabs]

theorem cabs_eq_zero {a : ZMod q} : cabs a = 0 ↔ a = 0 := by
  simp [cabs]

theorem cabs_neg (a : ZMod q) : cabs (-a) = cabs a :=
  ZMod.natAbs_valMinAbs_neg a

theorem cabs_add_le (a b : ZMod q) : cabs (a + b) ≤ cabs a + cabs b :=
  (ZMod.natAbs_valMinAbs_add_le a b).trans (Int.natAbs_add_le _ _)

variable [NeZero q]

/-- The centred representative is the shortest: `cabs a ≤ |z|` for every integer `z ≡ a`. -/
theorem cabs_le_natAbs {a : ZMod q} {z : ℤ} (h : (z : ZMod q) = a) : cabs a ≤ z.natAbs :=
  ZMod.natAbs_min_of_le_div_two q a.valMinAbs z (by rw [ZMod.coe_valMinAbs, h])
    (ZMod.natAbs_valMinAbs_le a)

theorem cabs_intCast_le (z : ℤ) : cabs (z : ZMod q) ≤ z.natAbs :=
  cabs_le_natAbs rfl

theorem cabs_one_le : cabs (1 : ZMod q) ≤ 1 := by
  simpa using cabs_intCast_le (q := q) 1

/-- An integer in `[−a, a]` is its own centred residue modulo `q ≥ 2a + 1`. -/
theorem valMinAbs_intCast_of_mem_Icc {a : ℕ} (hq : 2 * a + 1 ≤ q) {z : ℤ}
    (hz : -(a : ℤ) ≤ z ∧ z ≤ a) : (z : ZMod q).valMinAbs = z := by
  refine (ZMod.valMinAbs_spec _ _).mpr ⟨rfl, ?_, ?_⟩ <;> omega

end centred

section cabs

variable {q : ℕ}

/-- `cabs (a b) ≤ cabs a · cabs b`: the product of the centred representatives represents `a b`. -/
theorem cabs_mul_le [NeZero q] (a b : ZMod q) : cabs (a * b) ≤ cabs a * cabs b := by
  refine (cabs_le_natAbs (z := a.valMinAbs * b.valMinAbs) ?_).trans ?_
  · rw [Int.cast_mul, ZMod.coe_valMinAbs, ZMod.coe_valMinAbs]
  · rw [Int.natAbs_mul]
    rfl

theorem cabs_sum_le {ι : Type*} (s : Finset ι) (f : ι → ZMod q) :
    cabs (∑ i ∈ s, f i) ≤ ∑ i ∈ s, cabs (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [cabs_zero]
  | insert a s ha ih =>
    rw [sum_insert ha, sum_insert ha]
    exact (cabs_add_le _ _).trans (Nat.add_le_add_left ih _)

end cabs

variable {q n : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R]
  (b : Module.Basis (Fin n) (ZMod q) R)

/-- `‖x‖_∞ = max_j cabs x_j` in the coordinates of `b`. -/
noncomputable def basisInfNorm (x : R) : ℕ := univ.sup fun j => cabs (b.repr x j)

/-- Row `k` of the centred matrix of `x ↦ c x`: `∑_j cabs (c b_j)_k`. -/
noncomputable def basisRow (c : R) (k : Fin n) : ℕ := ∑ j, cabs (b.repr (c * b j) k)

/-- The ℓ∞ operator norm of `x ↦ c x`, the largest row sum of its centred matrix. -/
noncomputable def basisOpNorm (c : R) : ℕ := univ.sup (basisRow b c)

variable {b}

theorem cabs_le_basisInfNorm (x : R) (j : Fin n) : cabs (b.repr x j) ≤ basisInfNorm b x :=
  le_sup (f := fun j => cabs (b.repr x j)) (mem_univ j)

theorem basisInfNorm_le_iff {x : R} {B : ℕ} :
    basisInfNorm b x ≤ B ↔ ∀ j, cabs (b.repr x j) ≤ B := by
  simp [basisInfNorm, Finset.sup_le_iff]

theorem basisRow_le_basisOpNorm (c : R) (k : Fin n) : basisRow b c k ≤ basisOpNorm b c :=
  le_sup (f := basisRow b c) (mem_univ k)

/-- Coordinate `k` of `c x` is `∑_j x_j (c b_j)_k`. -/
theorem repr_mul_eq_sum (c x : R) (k : Fin n) :
    b.repr (c * x) k = ∑ j, b.repr x j * b.repr (c * b j) k := by
  conv_lhs => rw [← b.sum_repr x, Finset.mul_sum]
  simp only [mul_smul_comm, map_sum, map_smul, Finsupp.coe_finsetSum, Finsupp.coe_smul,
    Finset.sum_apply, Pi.smul_apply, smul_eq_mul]

theorem cabs_repr_mul_le [NeZero q] (c x : R) (k : Fin n) :
    cabs (b.repr (c * x) k) ≤ ∑ j, cabs (b.repr x j) * cabs (b.repr (c * b j) k) := by
  rw [repr_mul_eq_sum]
  exact (cabs_sum_le _ _).trans (sum_le_sum fun j _ => cabs_mul_le _ _)

theorem basisInfNorm_mul_le [NeZero q] (c x : R) :
    basisInfNorm b (c * x) ≤ basisOpNorm b c * basisInfNorm b x := by
  refine Finset.sup_le fun k _ => (cabs_repr_mul_le c x k).trans ?_
  calc ∑ j, cabs (b.repr x j) * cabs (b.repr (c * b j) k)
      ≤ ∑ j, basisInfNorm b x * cabs (b.repr (c * b j) k) :=
        sum_le_sum fun j _ => Nat.mul_le_mul_right _ (cabs_le_basisInfNorm x j)
    _ = basisInfNorm b x * basisRow b c k := by rw [basisRow, mul_sum]
    _ ≤ basisInfNorm b x * basisOpNorm b c := Nat.mul_le_mul_left _ (basisRow_le_basisOpNorm c k)
    _ = basisOpNorm b c * basisInfNorm b x := mul_comm _ _

theorem basisInfNorm_add_le (x y : R) :
    basisInfNorm b (x + y) ≤ basisInfNorm b x + basisInfNorm b y :=
  Finset.sup_le fun j _ => by
    rw [map_add, Finsupp.add_apply]
    exact (cabs_add_le _ _).trans
      (Nat.add_le_add (cabs_le_basisInfNorm x j) (cabs_le_basisInfNorm y j))

theorem basisInfNorm_neg (x : R) : basisInfNorm b (-x) = basisInfNorm b x := by
  simp [basisInfNorm, cabs_neg]

theorem basisInfNorm_zero : basisInfNorm b (0 : R) = 0 := by
  simp [basisInfNorm, cabs_zero]

theorem basisInfNorm_eq_zero {x : R} : basisInfNorm b x = 0 ↔ x = 0 := by
  rw [← Nat.le_zero, basisInfNorm_le_iff]
  simp only [Nat.le_zero, cabs_eq_zero]
  constructor
  · intro h
    exact b.repr.injective (by ext j; simpa using h j)
  · rintro rfl j
    simp

theorem basisRow_add_le (a c : R) (k : Fin n) :
    basisRow b (a + c) k ≤ basisRow b a k + basisRow b c k := by
  rw [basisRow, basisRow, basisRow, ← sum_add_distrib]
  exact sum_le_sum fun j _ => by
    rw [add_mul, map_add, Finsupp.add_apply]
    exact cabs_add_le _ _

theorem basisOpNorm_add_le (a c : R) :
    basisOpNorm b (a + c) ≤ basisOpNorm b a + basisOpNorm b c :=
  Finset.sup_le fun k _ => (basisRow_add_le a c k).trans
    (Nat.add_le_add (basisRow_le_basisOpNorm a k) (basisRow_le_basisOpNorm c k))

theorem basisOpNorm_neg (c : R) : basisOpNorm b (-c) = basisOpNorm b c := by
  unfold basisOpNorm
  congr 1
  funext k
  simp only [basisRow, neg_mul, map_neg, Finsupp.neg_apply, cabs_neg]

theorem basisOpNorm_one_le [NeZero q] : basisOpNorm b (1 : R) ≤ 1 :=
  Finset.sup_le fun k _ => by
    rw [basisRow]
    simp only [one_mul, Module.Basis.repr_self]
    rw [Finset.sum_eq_single k]
    · simpa using cabs_one_le
    · intro j _ hj
      rw [Finsupp.single_eq_of_ne (Ne.symm hj), cabs_zero]
    · simp

theorem basisOpNorm_mul_le [NeZero q] (a c : R) :
    basisOpNorm b (a * c) ≤ basisOpNorm b a * basisOpNorm b c :=
  Finset.sup_le fun k _ => by
    calc basisRow b (a * c) k
        ≤ ∑ j, ∑ l, cabs (b.repr (c * b j) l) * cabs (b.repr (a * b l) k) := by
          refine sum_le_sum fun j _ => ?_
          rw [mul_assoc]
          exact cabs_repr_mul_le a (c * b j) k
      _ = ∑ l, cabs (b.repr (a * b l) k) * basisRow b c l := by
          rw [sum_comm]
          refine sum_congr rfl fun l _ => ?_
          rw [basisRow, mul_sum]
          exact sum_congr rfl fun j _ => mul_comm _ _
      _ ≤ ∑ l, cabs (b.repr (a * b l) k) * basisOpNorm b c :=
          sum_le_sum fun l _ => Nat.mul_le_mul_left _ (basisRow_le_basisOpNorm c l)
      _ = basisRow b a k * basisOpNorm b c := by rw [basisRow, sum_mul]
      _ ≤ basisOpNorm b a * basisOpNorm b c :=
          Nat.mul_le_mul_right _ (basisRow_le_basisOpNorm a k)

variable (b) in
/-- The norm model of `R` in the basis `b`: `‖·‖ = ‖·‖_∞` and `‖·‖_op` the exact ℓ∞ operator norm,
both with centred coordinates. -/
noncomputable def basisNorm [NeZero q] : NormModel R where
  norm := basisInfNorm b
  opNorm := basisOpNorm b
  norm_zero := basisInfNorm_zero
  norm_neg := basisInfNorm_neg
  norm_add_le := basisInfNorm_add_le
  norm_mul_le := basisInfNorm_mul_le
  opNorm_one_le := basisOpNorm_one_le
  opNorm_add_le := basisOpNorm_add_le
  opNorm_neg := basisOpNorm_neg
  opNorm_mul_le := basisOpNorm_mul_le

theorem basisNorm_norm [NeZero q] (x : R) : (basisNorm b).norm x = basisInfNorm b x := rfl

theorem basisNorm_opNorm [NeZero q] (x : R) : (basisNorm b).opNorm x = basisOpNorm b x := rfl

end ProtogaLattice.Math
