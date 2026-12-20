import ProtogaLattice.Proofs.History.Checkpoint.Honest.Short

/-! # Exhaustion, recovery and collision probabilities with fewer random bits -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer)
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes)
open Rows.Sampler (compact reserve requests bitMean bitLoss limitedLoss limitedRate)
open HistoryHonest (stateAfter producer)
open Kind14Verifier (reference)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect result compact requests reserve Restoration.program
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n N d L B : ℕ)

theorem permutation_tail_change (p : World) (event : Option (ReturnProof a seed) → Prop)
    (miss : ¬event none) :
    (𝔼 t, indicator (event (compact a seed A slack m n N d L p (reserve slack m d L) t).join)) ≤
      (𝔼 t, indicator (event (compact a seed A slack m n N d L p B t).join)) +
        𝔼 t, indicator (compact a seed A slack m n N d L p B t = none) :=
  Rows.Sampler.report_change a seed A slack m n N d L B p event miss

section
variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem permutation_tail_mean (cap : ℕ) :
    (𝔼 p : World, (requests a seed A slack m n N d cap p).mean (320+slack) (1024*d)) ≤
      bitMean N m slack d :=
  Rows.Sampler.requests_mean a seed A slack m n N d budget room cap

theorem permutation_tail_exhaustion :
    (𝔼 p : World, 𝔼 t, indicator (compact a seed A slack m n N d L p B t = none)) ≤
      bitLoss N m slack d B :=
  Rows.Sampler.exhaustion_bound a seed A slack m n N d L B budget room

theorem permutation_tail_success :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - limitedLoss N slack m n d L B ≤
      𝔼 p : World, 𝔼 t, indicator (compact a seed A slack m n N d L p B t).join.isSome :=
  Rows.Sampler.limited_success a seed A slack m n N d L B budget room

theorem permutation_tail_witnesses :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - limitedLoss N slack m n d L B -
      limitedRate a seed A slack m n N d L B (fun _ e => Solved seed (reportBytes e)) -
      limitedRate a seed A slack m n N d L B (fun r e => Collides r (reportBytes e)) ≤
        limitedRate a seed A slack m n N d L B (fun r e => Opens r (witnesses e)) :=
  Rows.Sampler.limited_witnesses a seed A slack m n N d L B budget room

end

theorem permutation_tail_obstruction (m slack d B : ℕ) (pos : 1 ≤ d) (cap : B ≤ 2^45) :
    1 < bitLoss 135252 m slack d B :=
  Rows.Sampler.cap_obstruction m slack d B pos cap

theorem permutation_tail_profile :
    bitMean (2^20) (2^142) 16 3 < 2^54 ∧
    bitLoss (2^20) (2^142) 16 3 (2^60) < 1/100 ∧
    1 < bitLoss 135252 (2^142) 16 3 (2^40) :=
  Rows.Sampler.tail_profile

theorem permutation_tail_joint_threshold :
    limitedLoss (2^20) 16 (2^142) (2^142) 3 (2^147) (2^158) < 1/2^100 ∧
    1/2^100 < limitedLoss (2^20) 16 (2^142) (2^142) 3 (2^147) (2^158) +
      Restoration.gammaLoss (2^20) (2^142) ∧
    limitedLoss (2^20) 16 (2^142) (2^142) 3 (2^147) (2^158+2^145) +
      Restoration.gammaLoss (2^20) (2^142) < 1/2^100 :=
  Rows.Sampler.joint_threshold

theorem permutation_tail_reference_threshold :
    limitedLoss 135252 16 (2^142) (2^142) 3 (2^147) (2^148) +
      Restoration.gammaLoss 135252 (2^142) < 1/2^100 ∧
    limitedLoss 135252 16 (2^25) (2^25) 3 (2^44) (2^51) +
      Restoration.gammaLoss 135252 (2^25) < 1/10 :=
  Rows.Sampler.reference_threshold

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
include hi

theorem permutation_tail_selected_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^142) (2^142) 135252 3 (2^147) p (2^148) b =
        some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) (2^142) t).run p).1.isSome) :=
  HistoryHonest.selected_short salt x i hi

theorem permutation_tail_selected_small :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^25) (2^25) 135252 3 (2^44) p (2^51) b =
        some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) (2^25) t).run p).1.isSome) :=
  HistoryHonest.selected_small salt x i hi

end ProtogaLattice.Claims.Security
