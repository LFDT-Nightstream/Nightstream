import ProtogaLattice.Proofs.History.Checkpoint.Honest.Fresh

/-! # Private bit charges by fresh input and selectable visit -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer)
open Rows.Sampler (compact requests freshMean widthMean widthLoss)
open HistoryHonest (stateAfter producer)
open Kind14Verifier (reference)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect result compact requests Restoration.program
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n N d L B : ℕ)

theorem permutation_fresh_mean :
    (𝔼 p : World, (requests a seed A slack m n N d L p).mean (320+slack) (1024*d)) ≤
      freshMean a seed A slack m d :=
  Rows.Sampler.requests_fresh a seed A slack m n N d L

theorem permutation_fresh_exhaustion :
    (𝔼 p : World, 𝔼 b, indicator (compact a seed A slack m n N d L p B b = none)) ≤
      freshMean a seed A slack m d / ((B:ℝ)+1) :=
  Rows.Sampler.fresh_exhaustion a seed A slack m n N d L B

section
variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5) (J : ℕ)
  (width : ∀ j, (supported (visited a seed A slack m) (Rows.pick a seed A slack m) j).card ≤ J)
include budget room width

theorem permutation_fresh_cap :
    freshMean a seed A slack m d ≤ widthMean J N m slack d :=
  Rows.Sampler.fresh_cap a seed A slack m N d budget room J width

theorem permutation_fresh_success (cap bits : ℕ) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      widthLoss J N slack m n d cap bits ≤
      𝔼 p : World, 𝔼 b, indicator (compact a seed A slack m n N d cap p bits b).join.isSome :=
  Rows.Sampler.width_success a seed A slack m n N d budget room J width cap bits

end

theorem permutation_fresh_unique (ps : (a.lane seed).ProverState) (extra retries : ℕ) (j : Sample extra retries) :
    (supported (visited a seed (producer a seed ps) extra retries)
      (Rows.pick a seed (producer a seed ps) extra retries) j).card ≤ 1 :=
  HistoryHonest.support_one a seed ps extra retries j

theorem permutation_fresh_reference_threshold :
    widthLoss 1 135252 16 (2^142) (2^142) 3 (2^147) (2^147) +
      Restoration.gammaLoss 135252 (2^142) < 1/2^100 ∧
    widthLoss 1 135252 16 (2^36) (2^36) 3 (2^50) (2^50) +
      Restoration.gammaLoss 135252 (2^36) < 1/10 :=
  Rows.Sampler.fresh_threshold

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
include hi

theorem permutation_fresh_selected_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^142) (2^142) 135252 3 (2^147) p (2^147) b =
        some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) (2^142) t).run p).1.isSome) :=
  HistoryHonest.fresh_short salt x i hi

theorem permutation_fresh_selected_small :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^36) (2^36) 135252 3 (2^50) p (2^50) b =
        some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) (2^36) t).run p).1.isSome) :=
  HistoryHonest.fresh_small salt x i hi

end ProtogaLattice.Claims.Security
