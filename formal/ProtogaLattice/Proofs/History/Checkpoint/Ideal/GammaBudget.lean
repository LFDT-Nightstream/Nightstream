import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaMean
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaProgram

/-! # Joint failure and forward query costs of the same bounded restoration program -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointInitialAverage (capLoss)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (n : ℕ) (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Q^5)
local notation "run" => program a seed A n

open HistoryFoldCollision
open CheckpointInitialBlock (rawInput)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)

theorem program_return (p : World) (t : Retry.Tape E n) (g : E)
    (hit : ((Restoration.program a seed A n t).run p).1 = some g) :
    ∃ r, result A (environment a seed p) = some r ∧ ¬escape a seed A p ∧
      let x := rawInput a seed r.1 p
      let q := edit x p g
      ∃ s, result A (environment a seed q) = some s ∧ ¬escape a seed A q ∧
        RoK.Agrees q (visitKey a seed A p x).2 ∧ rawInput a seed s.1 q = x ∧
        visitKey a seed A q (rawInput a seed s.1 q) = visitKey a seed A p x ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) s.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) ∧
        (statement a seed r.1 = statement a seed s.1 ∨
          CheckpointTerminalRows.DigestCollision a seed r.1 s.1) :=
  Restoration.returned a seed A n p t g ((Restoration.program_run a seed A n t p) ▸ hit)

include budget in
theorem worst_queries (p : World) (t : Retry.Tape E n) :
    (((run) t).trace p).length ≤ N + 6 + n * N :=
  (program_cost a seed A n t p N budget).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right N (hard_limit a seed A n p t)) _)

include budget room in
theorem expected_queries :
    (𝔼 p : World, 𝔼 t, ((((run) t).trace p).length:ℝ)) ≤ (N:ℝ) + 6 + N * N := by
  have cost := mul_le_mul_of_nonneg_right (expected_calls a seed A n N budget room)
    (Nat.cast_nonneg N : (0:ℝ) ≤ N)
  refine le_trans ?_ (add_le_add le_rfl cost)
  rw [Finset.expect_mul,← Fintype.expect_const (ι := World) ((N:ℝ)+6),← expect_add_distrib]
  refine expect_le_expect fun p _ => ?_
  rw [Finset.expect_mul,← Fintype.expect_const (ι := Retry.Tape E n) ((N:ℝ)+6),← expect_add_distrib]
  refine expect_le_expect fun t _ => ?_
  exact_mod_cast program_cost a seed A n t p N budget

include budget room in
theorem program_miss :
    (𝔼 p : World, 𝔼 t, indicator ((result A (environment a seed p)).isSome ∧
      (((run) t).run p).1 = none)) ≤ gammaLoss N n := by
  simp only [program_run]
  exact joint_miss a seed A n N budget room

include budget room in
theorem success_mass :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) ≤
      (𝔼 p : World, 𝔼 t, indicator (((run) t).run p).1.isSome) + gammaLoss N n := by
  refine le_trans ?_ (add_le_add le_rfl (program_miss a seed A n N budget room))
  rw [← expect_add_distrib]
  refine expect_le_expect fun p _ => ?_
  rw [← expect_add_distrib]
  apply le_expect univ_nonempty
  intro t _
  have split (b : Bool) (out : Option E) :
      indicator b ≤ indicator out.isSome + indicator (b ∧ out = none) := by
    cases b <;> cases out <;> norm_num [indicator]
  exact split _ _

theorem profile_bounds :
    gammaLoss (2^20) (2^142) < 1/2^100 ∧
    (2:ℝ)^20 + 6 + 2^20 * 2^20 < 2^41 ∧
    (1:ℝ)/2^28 < 2^100 * (1/(Q:ℝ)^2) := by
  unfold gammaLoss CheckpointBlockChosen.capacityLoss capLoss
  rw [Params.v1Modulus_eq]
  norm_num

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
