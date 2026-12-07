import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Integer frame bounds for the terminal Akita frequency check
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaIntegerFrame
open Finset

def power {I : Type*} [Fintype I] (x : I → ℤ) := ∑ i, (x i)^2

def applyMatrix {I J : Type*} [Fintype J] (a : I → J → ℤ) (v : J → ℤ) (i : I) := ∑ j, a i j * v j

def gram {I J : Type*} [Fintype I] (a : I → J → ℤ) (i j : J) := ∑ k, a k i * a k j

theorem power_apply {I J : Type*} [Fintype I] [Fintype J] (a : I → J → ℤ) (v : J → ℤ) :
    power (applyMatrix a v) = ∑ i, ∑ j, gram a i j * v i * v j := by
  simp only [power,applyMatrix,gram,sq,sum_mul,mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring

theorem bilinear_bound {I : Type*} [Fintype I] (a : I → I → ℤ) (v : I → ℤ) (m : ℤ)
    (rows : ∀ i, ∑ j, |a i j| ≤ m) (cols : ∀ j, ∑ i, |a i j| ≤ m) :
    |∑ i, ∑ j, a i j * v i * v j| ≤ m * power v := by
  let w (i j : I) := |a i j|
  have cell (i j : I) : 2*|a i j * v i * v j| ≤ w i j * (v i^2+v j^2) := by
    simp only [abs_mul,w]
    have bound : 2*(|v i| * |v j|) ≤ v i^2+v j^2 := by nlinarith [sq_nonneg (|v i| - |v j|),sq_abs (v i),sq_abs (v j)]
    calc
      _ = |a i j| * (2*(|v i| * |v j|)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left bound (abs_nonneg _)
  have l : (∑ i, ∑ j, w i j * (v i)^2) ≤ m * power v := by
    simp only [← sum_mul,power,mul_sum]
    exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (rows i) (sq_nonneg _)
  have r : (∑ i, ∑ j, w i j * (v j)^2) ≤ m * power v := by
    rw [sum_comm]
    simp only [← sum_mul,power,mul_sum]
    exact sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (cols j) (sq_nonneg _)
  have total : 2*|∑ i, ∑ j, a i j * v i * v j| ≤ 2*(m*power v) := calc
    _ ≤ 2*(∑ i, ∑ j, |a i j*v i*v j|) := by
      gcongr
      exact (abs_sum_le_sum_abs ..).trans (sum_le_sum fun i _ => abs_sum_le_sum_abs ..)
    _ ≤ ∑ i, ∑ j, w i j * (v i^2+v j^2) := by
      simp only [mul_sum]
      exact sum_le_sum fun i _ => sum_le_sum fun j _ => cell i j
    _ ≤ _ := by simp only [mul_add,sum_add_distrib]; linarith
  linarith

theorem frame_bounds {I J : Type*} [Fintype I] [Fintype J] [DecidableEq J]
    (a : I → J → ℤ) (d m : ℤ) (v : J → ℤ)
    (error : ∀ i, ∑ j, |gram a i j - (if i = j then d else 0)| ≤ m) :
    (d-m)*power v ≤ power (applyMatrix a v) ∧ power (applyMatrix a v) ≤ (d+m)*power v := by
  let err i j := gram a i j - (if i = j then d else 0)
  have symmetric (i j : J) : err i j = err j i := by simp [err,gram,eq_comm,mul_comm]
  have cols (j : J) : ∑ i, |err i j| ≤ m := by
    simp_rw [fun i => symmetric i j]
    exact error j
  have bound := bilinear_bound err v m error cols
  have diag (i : J) : (∑ j, (if i=j then d else 0) * v i * v j) = d*(v i)^2 := by
    rw [sum_eq_single i]
    · simp [sq,mul_assoc]
    · intro j _ ne; simp [Ne.symm ne]
    · simp
  have eqn : (∑ i, ∑ j, err i j * v i * v j) = power (applyMatrix a v) - d*power v := by
    rw [power_apply]
    simp only [err,sub_mul,sum_sub_distrib,diag,← mul_sum,power]
  rw [eqn,abs_le] at bound
  constructor <;> nlinarith [bound.1,bound.2]

theorem power_add {I : Type*} [Fintype I] (a b : I → ℤ) :
    16*power (fun i => a i+b i) ≤ 17*power a+272*power b := by
  simp only [power,mul_sum,← sum_add_distrib]
  exact sum_le_sum fun i _ => by nlinarith [sq_nonneg (a i-16*b i)]

theorem power_scale {I : Type*} [Fintype I] (c : ℤ) (x : I → ℤ) :
    power (fun i => c*x i) = c^2*power x := by simp only [power,mul_pow,mul_sum]

theorem filtered_bound {I J : Type*} [Fintype I] [Fintype J]
    (a : I → J → ℤ) (p : ℤ) (pos : 0 < p) (x y : J → ℤ) (image difference : I → ℤ)
    (lo : 31*p^2*power y ≤ power (applyMatrix a y))
    (hi : power (applyMatrix a x) ≤ 33*p^2*power x)
    (spectral : power image ≤ 18^2*p^2*power (applyMatrix a x))
    (residual : power difference ≤ p^4*power x)
    (eqn : ∀ i, p*applyMatrix a y i = image i+difference i) :
    power y ≤ 20^2*power x := by
  have h := power_add image difference
  rw [show (fun i => image i+difference i) = (fun i => p*applyMatrix a y i) from funext (fun i => (eqn i).symm),power_scale] at h
  have low := mul_le_mul_of_nonneg_left lo (sq_nonneg p)
  have upper := mul_le_mul_of_nonneg_left hi (show 0 ≤ 18^2*p^2 by positivity)
  have px : 0 ≤ power x := sum_nonneg fun _ _ => sq_nonneg _
  apply le_of_mul_le_mul_left (a := p^4) _ (by positivity)
  nlinarith only [h,low,upper,spectral,residual,mul_nonneg (sq_nonneg (p^2)) px]

theorem error_energy {I J : Type*} [Fintype I] [Fintype J] (e : I → ℤ) (v : J → ℤ) (b : ℤ)
    (h : ∀ i, |e i| ≤ b*∑ j, |v j|) :
    power e ≤ (Fintype.card I : ℤ) * (Fintype.card J : ℤ) * b^2 * power v := by
  have sumsq : (∑ j, |v j|)^2 ≤ (Fintype.card J : ℤ)*power v := by
    simpa [power] using (sum_mul_sq_le_sq_mul_sq (R := ℤ) univ (fun _ : J => 1) (fun j => |v j|))
  have cell (i : I) : (e i)^2 ≤ b^2*((Fintype.card J : ℤ)*power v) := calc
    _ = |e i|^2 := (sq_abs _).symm
    _ ≤ (b*∑ j, |v j|)^2 := pow_le_pow_left₀ (abs_nonneg _) (h i) 2
    _ ≤ _ := by rw [mul_pow]; exact mul_le_mul_of_nonneg_left sumsq (sq_nonneg _)
  refine (sum_le_sum fun i _ => cell i).trans_eq ?_
  simp; ring

end ProtogaLattice.Exec.IVC.Lane.AkitaIntegerFrame
