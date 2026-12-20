import ProtogaLattice.Proofs.Compression.Game.SumCheck
import ProtogaLattice.Proofs.Compression.Game.Reach

/-! # Honest sum-check with a draw budget -/

namespace ProtogaLattice.Compression.Game

open Lib Polynomial

theorem Reach.sumcheck_complete {K : Type} [Field K] [Fintype K] [DecidableEq K] {n d : Nat}
    {truth : List K → K} {round : List K → K[X]} (δ : ℝ)
    (model : RoundTruth d n truth round) (remaining : Nat)
    (point : List K) (room : point.length + remaining = n) :
    Reach δ (sumcheck d round remaining point (truth point))
      (fun out => ∃ p, out = some (p,truth p) ∧ p.length = n) remaining 0 := by
  induction remaining generalizing point with
  | zero => exact ⟨point,rfl,by simpa using room⟩
  | succ r ih =>
    have short : point.length < n := by omega
    refine ⟨fun i => (round point).coeff i,?_⟩
    dsimp only
    rw [coeffPoly_coeff _ (model.degree point short),model.halves point short,ite_eq_left rfl]
    apply Reach.draw
    intro c
    rw [model.binds point c short]
    exact ih _ (by simp; omega)

end ProtogaLattice.Compression.Game
