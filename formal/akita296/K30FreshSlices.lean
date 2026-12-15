import K30FreshEliminate

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder

namespace Sampling

variable {K : Type} [Field K] {m n : ℕ}

namespace Frame

variable [DecidableEq K] (s : Frame K m)

variable [Fintype K] (d : Cube m → K)

def integral (f : Mask (Cube m) K → ℝ) : ℝ :=
  𝔼 M, if s.Agrees M d then f M else 0

def mass : ℝ := s.integral d (fun _ => 1)

omit [DecidableEq K] in
theorem const (c : ℝ) : s.integral d (fun _ => c) = s.mass d * c := by
  unfold mass integral
  rw [Finset.expect_mul]
  simp only [ite_mul, one_mul, zero_mul]

variable (z : Wire K m) (i j : Cube m)

theorem forced (ok : s.Good) (noneLeft : s.pivot z = none)
    (f : K → Mask (Cube m) K → ℝ) :
    s.integral d (fun M => f (evaluate M d z) M) =
      (s.extend z).integral d (f (s.determined d z)) := by
  apply Finset.expect_congr rfl
  intro M _
  change (if s.Agrees M d then _ else _) = (if s.Agrees M d then _ else _)
  by_cases agree : s.Agrees M d
  · rw [ite_eq_left agree, ite_eq_left agree, s.determined_eq ok z noneLeft agree]
  · rw [ite_eq_right agree, ite_eq_right agree]

theorem partition (f : K → Mask (Cube m) K → ℝ) :
    s.integral d (fun M => f (evaluate M d z) M) =
      ∑ y, (s.insert z i j y).integral d (f y) := by
  unfold integral
  rw [← Finset.expect_sum_comm]
  apply Finset.expect_congr rfl
  intro M _
  rw [Finset.sum_eq_single (evaluate M d z)]
  · simp only [agrees_insert, and_true]
  · intro y _ ne
    rw [ite_eq_right (fun h => ne ((s.agrees_insert z i j y M d).mp h).2.symm)]
  · exact fun h => (h (Finset.mem_univ _)).elim

theorem equal_mass (ok : s.Good) (pick : s.pivot z = some (i, j)) (x y : K) :
    (s.insert z i j x).mass d = (s.insert z i j y).mass d := by
  obtain ⟨N, hz, past⟩ := s.free z i j ok pick
  apply Fintype.expect_equiv (Equiv.addRight ((y - x) • N))
  intro M
  change (if (s.insert z i j x).Agrees M d then _ else _) =
    (if (s.insert z i j y).Agrees (M + (y - x) • N) d then _ else _)
  have heq : evaluate M d z + (y - x) = y ↔ evaluate M d z = x := by
    rw [← add_sub_assoc, sub_eq_iff_eq_add, add_comm y, add_left_inj]
  simp only [agrees_insert]
  simp only [Agrees, linear_eval, past, hz, mul_one, mul_zero, add_zero, heq]
  congr 1

theorem average (ok : s.Good) (pick : s.pivot z = some (i, j)) (f : K → ℝ) :
    ∑ y, (s.insert z i j y).mass d * f y = s.mass d * 𝔼 y, f y := by
  have eq : s.mass d = ∑ y, (s.insert z i j y).mass d :=
    s.partition d z i j (fun _ _ => 1)
  rw [eq]
  simp_rw [fun y => s.equal_mass d z i j ok pick y 0]
  rw [← Finset.mul_sum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
    ← Fintype.card_smul_expect, nsmul_eq_mul]
  ring

end Frame

end Sampling

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.integral
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.mass
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.const
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.forced
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.partition
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.equal_mass
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.average
