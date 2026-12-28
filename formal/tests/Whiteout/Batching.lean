import tests.Whiteout.CompletionPadding

/-! # Error bounds for random linear and multilinear checks -/

namespace Whiteout.Completion

open ProtogaLattice.Exec.IVC.Lane CompressedArgument ProtogaLattice.Exec.Circuit
open ProtogaLattice.Compression.Lib Finset
attribute [local instance] fact_nonSquare_v1
noncomputable section

variable {n : ℕ}

def LinearMiss (b : E) (a x : Chunk n) : Prop :=
  b + ∑ i, x i * a i = 0 ∧ ¬(b = 0 ∧ ∀ i, a i = 0)

open scoped Classical in
theorem linear_miss_bound (b : E) (a : Chunk n) :
    density (univ.filter (LinearMiss b a)) ≤ 1 / Fintype.card E := by
  by_cases h : ∃ i, a i ≠ 0
  · apply le_trans _ (density_linear_le n a (-b) h)
    apply density_mono
    intro x hx
    exact mem_filter.mpr ⟨mem_univ _, eq_neg_of_add_eq_zero_right (mem_filter.mp hx).2.1⟩
  · push Not at h
    have empty : (univ.filter (LinearMiss b a)) = ∅ := by
      ext
      simp [LinearMiss,h]
    rw [empty,density_empty]
    positivity

def CubeMiss (t : ℕ → E) (target : E) (x : Chunk n) : Prop :=
  mle (List.ofFn x) t = target ∧ ¬(∀ i, i < 2^n → t i = target)

open scoped Classical in
theorem cube_miss_bound (t : ℕ → E) (target : E) :
    density (univ.filter (CubeMiss (n := n) t target)) ≤ (n : ℝ) / Fintype.card E := by
  by_cases h : ∀ i, i < 2^n → t i = target
  · have empty : (univ.filter (CubeMiss (n := n) t target)) = ∅ := by
      ext
      simp [CubeMiss]
      exact fun _ => h
    rw [empty,density_empty]
    positivity
  · push Not at h
    obtain ⟨i,hi,ne⟩ := h
    apply le_trans _ (density_mle_zero_le n (fun j => t j - target) ⟨i,hi,sub_ne_zero.mpr ne⟩)
    apply density_mono
    intro x hx
    refine mem_filter.mpr ⟨mem_univ _, ?_⟩
    rw [mle_sub _ t (fun _ => target),mle_const,(mem_filter.mp hx).2.1,sub_self]

theorem separate {b : E} {a x : Chunk n} (good : ¬LinearMiss b a x)
    (eq : b + ∑ i, x i * a i = 0) : b = 0 ∧ ∀ i, a i = 0 := by
  by_contra h
  exact good ⟨eq,h⟩

theorem pointwise {t : ℕ → E} {target : E} {x : Chunk n}
    (good : ¬CubeMiss t target x) (eq : mle (List.ofFn x) t = target) :
    ∀ i, i < 2^n → t i = target := by
  by_contra h
  exact good ⟨eq,h⟩

end
end Whiteout.Completion
