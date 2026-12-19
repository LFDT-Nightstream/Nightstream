import ProtogaLattice.Proofs.Compression.Batch.Compile
import ProtogaLattice.Proofs.Compression.Batch.Space

/-! # Module-SIS for a uniform matrix with no external oracle -/

namespace ProtogaLattice.RoK.Batch

open Gates Finset Math
open scoped BigOperators Classical

noncomputable scoped instance ringFinite : Fintype Ring64 :=
  Fintype.ofEquiv (Fin 64 → Base) (Nega.cf Base 64).symm.toEquiv

def MatrixMSIS (cost : ℕ) (δ : ℝ) : Prop :=
  ∀ {K : Type} [Fintype K], Width K (2^52) → ∀ c : Local K Key Column cost,
    (𝔼 M : Key, if Wins M (c.output M) then (1:ℝ) else 0) ≤ δ

theorem MatrixMSIS.simulated {cost : ℕ} {δ : ℝ} (hard : MatrixMSIS cost δ)
    {K : Type} [Fintype K] (size : Width K (2^52)) (f : World K → Column)
    (priced : Build id ∅ f cost) :
    (𝔼 M : Key, 𝔼 O : K → Coins, if Wins M (f (M,O)) then (1:ℝ) else 0) ≤ δ := by
  obtain ⟨T,fin,ne,c,law⟩ := priced.local_law
  have eq (M : Key) := law M (fun v => if Wins M v then (1:ℝ) else 0)
  simp_rw [← eq]
  rw [expect_comm]
  exact (expect_le_expect (g := fun _ => δ) (fun t _ => hard size (c t))).trans_eq
    (Fintype.expect_const _)

end ProtogaLattice.RoK.Batch
