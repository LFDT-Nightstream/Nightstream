import tests.Whiteout.NativeRelation

/-! # Factoring aligned scalarity weights through the negacyclic involution -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open Finset

theorem weight_zero (pt : List E) : weight pt 0 = 1 := by
  induction pt with
  | nil => rfl
  | cons x xs ih => simp [weight_bit,ih]

theorem aligned_weight (pt : List E) (b k j : ℕ) (hj : j < 2^k) :
    weight pt (2^k*b+j) = weight pt (2^k*b) * weight pt j := by
  induction k generalizing pt j with
  | zero =>
    obtain rfl : j = 0 := by simpa using hj
    rw [Nat.add_zero,weight_zero,mul_one]
  | succ k ih =>
    cases pt with
    | nil => exact (one_mul (1 : E)).symm
    | cons x xs =>
      rw [pow_succ] at hj
      rw [pow_succ,show 2^k * 2 * b = 2 * (2^k*b) by ring,
        weight_bit,weight_bit,weight_bit,
        show (2 * (2^k*b) + j)%2 = j%2 by omega,
        show (2 * (2^k*b) + j)/2 = 2^k*b + j/2 by omega,
        show (2 * (2^k*b))%2 = 0 by omega,show (2 * (2^k*b))/2 = 2^k*b by omega,
        ite_eq_right zero_ne_one,one_mul,ih xs (j/2) (by omega),mul_left_comm]

theorem ct_axis (j : Fin 64) (z : ExtRing) : ct (negaTwR (axis j) * z) = coeff j z := by
  rw [ct_dot]
  simp [axis,ite_mul]

theorem coeff_ext {x y : ExtRing} (h : ∀ i, coeff i x = coeff i y) : x = y :=
  (Nega.cf E 64).injective (funext h)

theorem twist_sum (d : Fin 64 → E) :
    negaTwR d = ∑ j, scalar (d j) * negaTwR (axis j) := by
  apply coeff_ext
  intro i
  rw [← ct_axis,mul_comm,ct_dot,map_sum]
  apply sum_congr rfl
  intro j _
  rw [coeff_scalar_mul,← ct_axis j,← ct_axis i (negaTwR (axis j)),mul_comm (negaTwR (axis j))]

def lowWeights (pt : List E) (j : Fin 64) := if j = 0 then 0 else weight pt j.val

variable {n : ℕ}

theorem scalar_block (pt : List E) (b : ℕ) (x : Term n) (v w : Input n) :
    (∑ j : Fin 64, scalar (weight pt (64*b+j.val)) * tailRow x j v w) =
      unitTerm v * (negaTwR (lowWeights pt) * (scalar (weight pt (64*b)) * x w)) := by
  rw [twist_sum,sum_mul,mul_sum]
  apply sum_congr rfl
  intro j _
  by_cases h : j = 0
  · simp [tailRow,lowWeights,h,scalar]
  · have fact : weight pt (64*b+j.val) = weight pt (64*b) * weight pt j.val :=
      aligned_weight pt b 6 j.val j.isLt
    rw [fact,tailRow,ite_eq_right h,lowWeights,ite_eq_right h]
    change scalar (_ * _) * (unitTerm v * (negaTwR (axis j) * x w)) = _
    unfold scalar
    rw [map_mul]
    ring

end
end Whiteout.Native
