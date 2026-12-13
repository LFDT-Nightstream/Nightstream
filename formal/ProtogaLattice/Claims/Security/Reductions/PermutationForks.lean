import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaReference

/-! # Two checked final ring forks and a capped report for the original statement -/

namespace ProtogaLattice.Claims.Security

open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer)
open CheckpointBlockLeaf (leafOracle)
open CheckpointRoundCausal (ch)
open CheckpointGamma (E)
open CheckpointPairFuel (limit)
open Lazy (Saved saveFork joinSaved)
open Restoration (landing forkProgram capped pairLoss forkCost residualMass cappedLoss)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n L : ℕ)

theorem permutation_forks_saved (t : Retry.Tape E n) (b : Bits slack m) (p : World)
    (x y : Saved a seed) (hit : (forkProgram a seed A slack m n t b).run p = some (x,y)) :
    ∃ (q : World) (u v : Fork a seed A),
      landing a seed A n p t = some q ∧
      u.val.original = environment a seed p ∧ v.val.original = environment a seed q ∧
      x = saveFork u ∧ y = saveFork v ∧ Compatible u v ∧
      (let c := ch a seed (leafOracle a seed p) u.val.first.1
       let d := ch a seed (leafOracle a seed q) v.val.first.1
       d.α = c.α ∧ d.βlo = c.βlo ∧ c.γ ≠ d.γ) ∧
      (joinSaved x y = none → (invalidLabel u).isSome ∧ invalidLabel v = invalidLabel u) :=
  Restoration.fork_saved a seed A slack m n t b p x y hit

theorem permutation_forks_cap (t : Retry.Tape E n) (b : Bits slack m) :
    (capped a seed A slack m n L t b).QueryBound L :=
  Restoration.capped_bound a seed A slack m n L t b

theorem permutation_forks_sound (t : Retry.Tape E n) (b : Bits slack m) (p : World)
    (e : ReturnProof a seed) (hit : (capped a seed A slack m n L t b).run p = some e) :
    ∃ r, result A (environment a seed p) = some r ∧ Proves (statement a seed r.1) e :=
  Restoration.capped_sound a seed A slack m n L t b p e hit

theorem permutation_forks_profile :
    pairLoss (2^20) (2^142) (2^142) 16 < 1/2^100 ∧
    forkCost (2^20) 16 < 2^43 ∧
    cappedLoss (2^20) 16 (2^142) (2^142) (2^147) < 1/2^100 ∧
    (1:ℝ)/2^58 < forkCost (2^20) 16 / (2^100+1) :=
  Restoration.fork_profile

section Reference

open LaneCost Lazy.Recursive
open Private (exampleKey)
open Restoration (referenceRow)
attribute [local irreducible] Finset.expect
variable (salt : Fin 32 → UInt8) (z : Fin 4 → Fin Params.v1Modulus)
  (c : Private.Profile) (t : Tapes c.width)

theorem permutation_forks_reference :
    (result (referenceRow salt z c t) (environment (KeyInput.app (exampleKey salt))
      (List.ofFn (KeyInput.seed (exampleKey salt))) CheckpointDeployedWorld.world)).isSome ∧
    (𝔼 p : World, indicator (result (referenceRow salt z c t)
      (environment (KeyInput.app (exampleKey salt)) (List.ofFn (KeyInput.seed (exampleKey salt))) p)).isSome)
        < 1/2^100 :=
  Restoration.reference_mass salt z c t

theorem permutation_forks_reference_empty (ys : Retry.Tape E n) (b : Bits slack m) (p : World) :
    (capped (KeyInput.app (exampleKey salt)) (List.ofFn (KeyInput.seed (exampleKey salt)))
      (referenceRow salt z c t) slack m n L ys b).run p = none :=
  Restoration.reference_empty salt z c t slack m n L ys b p

end Reference

variable (g : Predictor seed) (N : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)

include budget in
theorem permutation_forks_worst (t : Retry.Tape E n) (b : Bits slack m) (p : World) :
    ((forkProgram a seed A slack m n t b).trace p).length ≤ N + 6 + n * N + 2 * limit N m :=
  Restoration.fork_worst a seed A slack m n N budget t b p

include budget room

theorem permutation_forks_transport (cost : World → ℝ) (pos : ∀ q, 0 ≤ cost q) :
    (𝔼 p, 𝔼 t, ((landing a seed A n p t).map cost).getD 0) ≤ 𝔼 q, cost q :=
  Restoration.landing_mean a seed A n N budget room cost pos

theorem permutation_forks_expected :
    (𝔼 p : World, 𝔼 t, 𝔼 b, (((forkProgram a seed A slack m n t b).trace p).length:ℝ)) ≤
      forkCost N slack :=
  Restoration.fork_expected a seed A slack m n N budget room

theorem permutation_forks_joint_miss :
    (𝔼 p : World, 𝔼 t, 𝔼 b, indicator ((result A (environment a seed p)).isSome ∧
      (forkProgram a seed A slack m n t b).run p = none)) ≤ pairLoss N m n slack :=
  Restoration.fork_loss a seed A slack m n N budget room

theorem permutation_forks_capped_loss :
    (𝔼 p : World, 𝔼 t, 𝔼 b, indicator ((result A (environment a seed p)).isSome ∧
      (capped a seed A slack m n L t b).run p = none)) ≤
        cappedLoss N slack m n L + residualMass a seed A slack m n g :=
  Restoration.capped_loss a seed A slack m n L g N budget room

end ProtogaLattice.Claims.Security
