import ProtogaLattice.Foundations.Commitments.ConstantColumnSIS
import ProtogaLattice.Spec.Parameters.V1

/-! # Integer minors of coefficient-bounded constant-column witnesses -/

namespace ProtogaLattice.Relations.ConstantColumnSIS

theorem minor_zero_iff {q B : ℕ} (fit : 2 * (B : ℤ)^2 < q)
    {a b c d : ℤ} (ha : |a| ≤ B) (hb : |b| ≤ B) (hc : |c| ≤ B) (hd : |d| ≤ B) :
    (a : ZMod q) * d - b * c = 0 ↔ a*d - b*c = 0 := by
  have product {x y : ℤ} (hx : |x| ≤ B) (hy : |y| ≤ B) : |x*y| ≤ (B : ℤ)^2 := by
    rw [abs_mul,pow_two]
    exact mul_le_mul hx hy (abs_nonneg _) (by positivity)
  have bound : |a*d-b*c| < (q : ℤ) := calc
    |a*d-b*c| ≤ |a*d| + |b*c| := abs_sub _ _
    _ ≤ (B : ℤ)^2 + (B : ℤ)^2 := add_le_add (product ha hd) (product hb hc)
    _ < q := by linarith
  rw [← Int.cast_mul,← Int.cast_mul,← Int.cast_sub,ZMod.intCast_zmod_eq_zero_iff_dvd]
  exact ⟨fun h => Int.eq_zero_of_abs_lt_dvd h bound,fun h => h ▸ dvd_zero _⟩

theorem chain_minor_zero_iff {ι : Type*} {x y : ι → ℤ}
    (hx : ∀ i, |x i| ≤ Params.v1.chainMSIS) (hy : ∀ i, |y i| ≤ Params.v1.chainMSIS) (i j : ι) :
    (x i : ZMod Params.v1Modulus) * y j - x j * y i = 0 ↔ x i * y j - x j * y i = 0 :=
  minor_zero_iff (by decide) (hx i) (hx j) (hy i) (hy j)

theorem multiple_of_vanishing_minors {ι : Type*} [Fintype ι] {x y : ι → ℤ}
    (coeff : ι → ℤ) (primitive : ∑ i, coeff i * x i = 1)
    (minors : ∀ i j, x i * y j - x j * y i = 0) :
    ∀ j, y j = (∑ i, coeff i * y i) * x j := by
  intro j
  calc
    y j = (∑ i, coeff i * x i) * y j := by rw [primitive,one_mul]
    _ = (∑ i, coeff i * y i) * x j := by
      simp only [Finset.sum_mul,mul_assoc]
      exact Finset.sum_congr rfl fun i _ => congrArg (coeff i * ·)
        ((sub_eq_zero.mp (minors i j)).trans (mul_comm _ _))

theorem primitive_chain_lines {ι : Type*} [Fintype ι] {x y : ι → ℤ}
    (hx : ∀ i, |x i| ≤ Params.v1.chainMSIS) (hy : ∀ i, |y i| ≤ Params.v1.chainMSIS)
    (a b : ι → ℤ) (px : ∑ i, a i * x i = 1) (py : ∑ i, b i * y i = 1)
    (minors : ∀ i j, (x i : ZMod Params.v1Modulus) * y j - x j * y i = 0) :
    y = x ∨ y = -x := by
  have scale := multiple_of_vanishing_minors a px (fun i j => (chain_minor_zero_iff hx hy i j).mp (minors i j))
  let m := ∑ i, a i * y i
  have unit : m * (∑ i, b i * x i) = 1 := calc
    _ = ∑ i, b i * y i := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by rw [scale i]; change m * _ = _ * (m * _); ring
    _ = 1 := py
  have divides : m ∣ 1 := ⟨_,unit.symm⟩
  have sign := Int.isUnit_iff.mp (isUnit_of_dvd_one divides)
  change m = 1 ∨ m = -1 at sign
  rcases sign with h | h
  · exact Or.inl (funext fun i => by simpa only [show (∑ j, a j * y j) = m from rfl,h,one_mul] using scale i)
  · right
    funext i
    change y i = -(x i)
    simpa only [show (∑ j, a j * y j) = m from rfl,h,neg_one_mul] using scale i

set_option exponentiation.threshold 2786 in
theorem chain_box_counts :
    let B := Params.v1.chainMSIS
    let q := Params.v1Modulus
    ((2*B+1)^2781-1)*2^106 < q^1088 ∧
      (2*B+1)^2786 > B*(B+1)^2786 + 2*131082*q^1088 := by decide

end ProtogaLattice.Relations.ConstantColumnSIS
