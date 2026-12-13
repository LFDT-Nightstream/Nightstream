import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowTransport
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaSlice

/-! # Transport of nonnegative weights through a distinct gamma retry -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointGamma (E)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

theorem transport (test : E → Bool) (n : ℕ) (f : E → ℝ) (pos : ∀ g, 0 ≤ f g) :
    (𝔼 g, if test g then (𝔼 t : Retry.Tape E n,
      ((distinctReturn g (Retry.search test n t)).1.map f).getD 0) else 0) ≤
      𝔼 g, if test g then f g else 0 := by
  have drop (g : E) (out : Option E × ℕ) :
      ((distinctReturn g out).1.map f).getD 0 ≤ (out.1.map f).getD 0 := by
    rcases out with ⟨_|y,m⟩
    · exact le_rfl
    · by_cases h : g = y <;> simp [distinctReturn, Option.filter, h, pos]
  calc
    _ ≤ 𝔼 g, if test g then (𝔼 t : Retry.Tape E n,
        ((Retry.search test n t).1.map f).getD 0) else 0 := by
      refine expect_le_expect fun g _ => ?_
      split
      · exact expect_le_expect fun t _ => drop g _
      · exact le_rfl
    _ ≤ _ := search_transport test n f pos

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
