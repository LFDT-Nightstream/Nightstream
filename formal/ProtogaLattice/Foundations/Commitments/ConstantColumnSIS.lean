import ProtogaLattice.Foundations.Ring.Nega.Norm
import ProtogaLattice.Foundations.Commitments.Ajtai

/-! # Embedding scalar SIS solutions as constant module columns -/

namespace ProtogaLattice.Relations.ConstantColumnSIS

open Math Relations
open scoped Matrix

variable {q N κ : ℕ} [Fact (1 < q)] [NeZero N]

local notation "F" => ZMod q
local notation "R" => NegaQ q N

noncomputable def columns {m : ℕ} :
    Matrix (Fin κ) (Fin m) R ≃ Matrix (Fin κ × Fin N) (Fin m) F where
  toFun A x i := Nega.cf F N (A x.1 i) x.2
  invFun A k i := (Nega.cf F N).symm (fun j => A (k,j) i)
  left_inv A := by funext k i; exact (Nega.cf F N).symm_apply_apply (A k i)
  right_inv A := by
    funext x i
    exact congrFun ((Nega.cf F N).apply_symm_apply (fun j => A (x.1,j) i)) x.2

noncomputable def constant (s : F) : R := s • (1 : R)

theorem coefficients (s : F) (k : Fin N) :
    Nega.cf F N (constant s) k = if k.val = 0 then s else 0 := by
  simp only [constant, map_smul, Nega.cf_one, Pi.smul_apply, smul_eq_mul]
  split <;> simp

/-- A solution on the independent scalar columns lifts to the same coefficient bound
on the original module matrix, with one constant polynomial per column. -/
theorem lift {m B : ℕ} (A : Matrix (Fin κ) (Fin m) R) (s : Fin m → F)
    (nz : s ≠ 0) (ker : columns A *ᵥ s = 0) (small : ∀ i, cabs (s i) ≤ B) :
    IsMSISSolution (negaNorm q N) A B (constant ∘ s) := by
  refine ⟨fun h => nz ?_, ?_, (negaNorm _ _).vecNorm_le_iff.mpr fun i => ?_⟩
  · funext i
    have h0 := congrArg (fun v : Fin m → R => Nega.cf F N (v i) 0) h
    simpa [Function.comp_apply, coefficients] using h0
  · funext k
    apply (Nega.cf F N).injective
    funext j
    have row := congrFun ker (k,j)
    change (∑ i, Nega.cf F N (A k i) j * s i) = 0 at row
    change Nega.cf F N (∑ i, A k i * (s i • (1 : R))) j = Nega.cf F N 0 j
    simpa [mul_smul_comm, map_sum, Finset.sum_apply, mul_comm] using row
  · apply negaInfNorm_le_iff.mpr
    intro j
    rw [Function.comp_apply, coefficients]
    split
    · exact small i
    · simp [cabs_zero]

end ProtogaLattice.Relations.ConstantColumnSIS
