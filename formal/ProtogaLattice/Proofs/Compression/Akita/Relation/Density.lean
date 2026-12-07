import ProtogaLattice.Proofs.Compression.Algebra.Batch

/-!
# Batching the coefficients and rows of the Akita ring relation

Akita d50f700, `proof/relation.rs::relation_claim_from_compressed_rhs_extension`.
Each row is evaluated at alpha and the resulting table is evaluated at tau1.
Rows and coefficients past their physical extent may be padded with zeros.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRelationDensity

open Finset Compression.Lib Compression.Algebra

variable {K : Type} [Field K]

def scalar (width : ℕ) (table : ℕ → ℕ → K) (alpha : K) (tau : List K) : K :=
  mle tau fun j => value width alpha (table j)

theorem scalar_sub (width : ℕ) (a b : ℕ → ℕ → K) (x : K) (tau : List K) :
    scalar width (fun j k => a j k - b j k) x tau = scalar width a x tau - scalar width b x tau := by
  unfold scalar
  rw [← mle_sub]
  congr 1
  funext j
  simp [value,sub_mul,sum_sub_distrib]

variable [Fintype K] [DecidableEq K]

/-- For two tables fixed before independent uniform alpha and tau, a differing
coefficient in the evaluated rectangle gives a (width - 1 + variables)/|K| bound. -/
theorem collision (width vars : ℕ) (a b : ℕ → ℕ → K)
    (diff : ∃ j < 2^vars, ∃ k < width, a j k ≠ b j k) :
    density (univ.filter fun p : K × (Fin vars → K) =>
      scalar width a p.1 (List.ofFn p.2) = scalar width b p.1 (List.ofFn p.2)) ≤
        ((vars : ℝ) + (width - 1 : ℕ)) / Fintype.card K := by
  classical
  obtain ⟨j,inside,k,lane,ne⟩ := diff
  let err := fun j k => a j k - b j k
  let bad := univ.filter fun x => value width x (err j) = 0
  have loss : density bad ≤ ((width - 1 : ℕ) : ℝ) / Fintype.card K :=
    value_zero_density width (err j) k lane (sub_ne_zero.mpr ne)
  refine (density_prod_le' _ bad (vars / (Fintype.card K : ℝ)) (by positivity) ?_).trans ?_
  · intro x outside
    have nz : value width x (err j) ≠ 0 := by simpa [bad] using outside
    apply (density_mono (T := univ.filter fun t : Fin vars → K =>
      mle (List.ofFn t) (fun j => value width x (err j)) = 0) ?_).trans
      (density_mle_zero_le vars _ ⟨j,inside,nz⟩)
    intro t mem
    simp only [mem_filter,mem_univ,true_and] at mem ⊢
    exact (scalar_sub width a b x _).trans (sub_eq_zero.mpr mem)
  · rw [add_div]
    exact add_le_add_right loss _

end ProtogaLattice.Exec.IVC.Lane.AkitaRelationDensity
