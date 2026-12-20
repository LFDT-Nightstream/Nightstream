import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaBudget

/-! # Stopped gamma restoration under a uniform permutation and independent uniform quadratic challenges -/

namespace ProtogaLattice.Claims.Security

open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Restoration (gammaLoss edit)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer escape)
open CheckpointInitialBlock (rawInput)
open CheckpointBlockLeaf (leafOracle)
open CheckpointRoundCausal (ch)
open CheckpointGamma (E)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (n : ℕ)

theorem permutation_gamma_return (p : World) (t : Retry.Tape E n) (g : E)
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
  Restoration.program_return a seed A n p t g hit

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)

include budget in
theorem permutation_gamma_worst_queries (p : World) (t : Retry.Tape E n) :
    ((Restoration.program a seed A n t).trace p).length ≤ N + 6 + n * N :=
  Restoration.worst_queries a seed A n N budget p t

include budget room

theorem permutation_gamma_expected_queries :
    (𝔼 p : World, 𝔼 t, (((Restoration.program a seed A n t).trace p).length:ℝ)) ≤
      (N:ℝ) + 6 + N * N :=
  Restoration.expected_queries a seed A n N budget room

theorem permutation_gamma_joint_miss :
    (𝔼 p : World, 𝔼 t, indicator ((result A (environment a seed p)).isSome ∧
      ((Restoration.program a seed A n t).run p).1 = none)) ≤ gammaLoss N n :=
  Restoration.program_miss a seed A n N budget room

theorem permutation_gamma_success_mass :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) ≤
      (𝔼 p : World, 𝔼 t, indicator ((Restoration.program a seed A n t).run p).1.isSome) + gammaLoss N n :=
  Restoration.success_mass a seed A n N budget room

omit budget room in
theorem permutation_gamma_profile :
    gammaLoss (2^20) (2^142) < 1/2^100 ∧
    (2:ℝ)^20 + 6 + 2^20 * 2^20 < 2^41 ∧
    (1:ℝ)/2^28 < 2^100 * (1/(Params.v1Modulus:ℝ)^2) :=
  Restoration.profile_bounds

end ProtogaLattice.Claims.Security
