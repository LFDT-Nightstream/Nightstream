import ProtogaLattice.Proofs.History.Checkpoint.Honest.RandomClock
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RandomWitness

/-! # Randomized gamma and predecessor recovery from a single word -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer escape)
open Rows.Sampler (compact randomRun randomLimit randomWidth randomSplit limitedLoss siteLoss)
open HistoryHonest (stateAfter producer)
open Kind14Verifier (reference)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect result randomRun compact Restoration.program limitedLoss siteLoss Restoration.finiteLoss
set_option maxRecDepth 4096

open CheckpointGamma (E)
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes)
open CheckpointInitialBlock (rawInput)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)

open Restoration (GammaWords decodeTape gammaLimit gammaTicks gammaMean finiteLoss)

section
variable (s h N : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget

theorem permutation_random_worst (p : World) (t : GammaWords s h) :
    gammaTicks a seed A s h p t ≤ gammaLimit N s h :=
  Restoration.gamma_worst a seed A s h p t N budget

include room

theorem permutation_random_mean :
    (𝔼 p : World, 𝔼 t, (gammaTicks a seed A s h p t:ℝ)) ≤ gammaMean N s :=
  Restoration.gamma_mean a seed A s h N budget room

theorem permutation_random_failure :
    (𝔼 p : World, 𝔼 t, indicator ((result A (environment a seed p)).isSome ∧
      ((Restoration.program a seed A h (decodeTape s h t)).run p).1 = none)) ≤ finiteLoss N s h :=
  Restoration.finite_failure a seed A s h N budget room

end

section
variable (slack m n N d L B s h : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem permutation_random_cutoff (p : World) (w : Lazy.Word (randomWidth B s h)) :
    let parts := randomSplit B s h w
    let gamma := (Restoration.program a seed A h (decodeTape s h parts.1)).run p
    ∃ used ≤ randomLimit N n L B s h, ∀ ticks, randomRun a seed A slack m n N d L B s h p w ticks =
      if used ≤ ticks then some (gamma.1,compact a seed A slack m n N d L p B parts.2) else none :=
  Rows.Sampler.random_cutoff a seed A slack m n N d L B s h budget p w

theorem permutation_random_return (p : World) (w : Lazy.Word (randomWidth B s h)) (ticks : ℕ) (g : E) (e : ReturnProof a seed)
    (hit : randomRun a seed A slack m n N d L B s h p w ticks = some (some g,some (some e))) :
    ∃ r, result A (environment a seed p) = some r ∧ ¬escape a seed A p ∧ Proves (statement a seed r.1) e ∧
      let x := rawInput a seed r.1 p
      let q := Restoration.edit x p g
      ∃ z, result A (environment a seed q) = some z ∧ ¬escape a seed A q ∧
        RoK.Agrees q (visitKey a seed A p x).2 ∧ rawInput a seed z.1 q = x ∧
        visitKey a seed A q (rawInput a seed z.1 q) = visitKey a seed A p x ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) z.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) ∧
        (statement a seed r.1 = statement a seed z.1 ∨
          CheckpointTerminalRows.DigestCollision a seed r.1 z.1) :=
  Rows.Sampler.random_return a seed A slack m n N d L B s h budget p w ticks g e hit

theorem permutation_random_success (room : N < Params.v1Modulus^5) (ticks : ℕ)
    (enough : randomLimit N n L B s h ≤ ticks) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      (limitedLoss N slack m n d L B + finiteLoss N s h) ≤
      𝔼 p : World, 𝔼 w, indicator (∃ g e,
        randomRun a seed A slack m n N d L B s h p w ticks = some (some g,some (some e))) :=
  Rows.Sampler.random_success a seed A slack m n N d L B s h budget room ticks enough

theorem permutation_random_witnesses (ticks : ℕ) (room : N < Params.v1Modulus^5) (enough : randomLimit N n L B s h ≤ ticks) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      (limitedLoss N slack m n d L B + finiteLoss N s h) -
      Rows.Sampler.randomRate a seed A slack m n N d L B s h ticks (fun _ e => Solved seed (reportBytes e)) -
      Rows.Sampler.randomRate a seed A slack m n N d L B s h ticks (fun r e => Collides r (reportBytes e)) ≤
      Rows.Sampler.randomRate a seed A slack m n N d L B s h ticks (fun r e => Opens r (witnesses e)) :=
  Rows.Sampler.random_witnesses a seed A slack m n N d L B s h ticks budget room enough

end

theorem permutation_random_guarded (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20)) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - 1/2^100 ≤
      𝔼 p : World, 𝔼 w, indicator (∃ g e, randomRun a seed A 16 (2^142) (2^142) (2^20)
        3 (2^147) (2^158+2^151) 16 (2^136) p w (2^161) = some (some g,some (some e))) :=
  Rows.Sampler.random_guarded a seed A budget

theorem permutation_random_limits :
    randomWidth (2^158+2^151) 16 (2^136) < 2^159 ∧
    randomLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136) < 2^161 ∧
    randomWidth 16575889408 16 (2^22) = 2^34 ∧
    randomLimit 135252 (2^30) (2^28) 16575889408 16 (2^22) = 944203010474 ∧
    randomWidth (2^132-144*2^121) 16 (2^121) = 2^132 ∧
    randomLimit 135252 (2^142) (2^124) (2^132-144*2^121) 16 (2^121) < 2^143 :=
  Rows.Sampler.random_limits

theorem permutation_random_guarded_loss :
    limitedLoss (2^20) 16 (2^142) (2^142) 3 (2^147) (2^158+2^151) +
      finiteLoss (2^20) 16 (2^136) < 1/2^100 :=
  Rows.Sampler.random_guarded_loss

theorem permutation_random_reference_loss :
    1/10 < siteLoss 1 135252 16 (2^25) (2^25) 1 (2^26) (2^34-144*2^24) 1 +
      finiteLoss 135252 16 (2^24) ∧
    siteLoss 1 135252 16 (2^30) (2^30) 1 (2^28) 16575889408 1 +
      finiteLoss 135252 16 (2^22) < 9/100 ∧
    siteLoss 1 135252 16 (2^142) (2^142) 3 (2^124) (2^132-144*2^121) 1 +
      finiteLoss 135252 16 (2^121) < 1/2^100 ∧
    gammaMean 135252 16 < 2^35 :=
  Rows.Sampler.random_reference_loss

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
include hi

theorem permutation_random_small :
    1 - (9:ℝ)/100 < 𝔼 p : World, 𝔼 w, indicator (∃ g,
      randomRun reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^30) (2^30) 135252 1 (2^28) 16575889408 16 (2^22) p w 944203010474 =
        some (some g,some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))))) :=
  HistoryHonest.random_small salt x i hi

theorem permutation_random_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 w, indicator (∃ g,
      randomRun reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^142) (2^142) 135252 3 (2^124) (2^132-144*2^121) 16 (2^121) p w (2^143) =
        some (some g,some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))))) :=
  HistoryHonest.random_short salt x i hi

end ProtogaLattice.Claims.Security
