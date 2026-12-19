import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SharedTape

/-! # Replacing the unused coordinate of a uniform history tape -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
open Finset Fintype
open scoped BigOperators

theorem resample_coordinate {cap : ℕ} (i : Fin 64)
    (g : (Fin 64 → Word cap) → Word cap → ℝ)
    (stable : ∀ t u v, g (Function.update t i u) v = g t v) :
    (𝔼 t, g t (t i)) = 𝔼 t, 𝔼 u, g t u := by
  let swap : (Fin 64 → Word cap) × Word cap → (Fin 64 → Word cap) × Word cap :=
    fun p => (Function.update p.1 i p.2, p.1 i)
  have inv : Function.Involutive swap := by
    rintro ⟨t,u⟩
    simp [swap]
  calc
    _ = 𝔼 t, 𝔼 _ : Word cap, g t (t i) := by simp only [Fintype.expect_const]
    _ = _ := by
      simp only [← expect_product', univ_product_univ]
      exact Fintype.expect_bijective swap inv.bijective _ _ fun p => (stable p.1 p.2 (p.1 i)).symm

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
