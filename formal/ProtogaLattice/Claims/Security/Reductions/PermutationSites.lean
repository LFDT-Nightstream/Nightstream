import ProtogaLattice.Proofs.History.Checkpoint.Honest.Linear

/-! # Query and bit budgets from the selected initial and final visits -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer)
open Rows.Sampler (compact freshMean siteBits siteLoss)
open HistoryHonest (stateAfter producer)
open Kind14Verifier (reference)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect result compact Restoration.program
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n N d : ℕ)

theorem permutation_sites_final (ps : (a.lane seed).ProverState) (tries limit : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed (producer a seed ps))) limit)
    (room : limit < Params.v1Modulus^5) :
    (𝔼 p : World, (CheckpointBlockChosen.selected a seed (producer a seed ps) p tries).2) ≤ 1 :=
  HistoryHonest.final_draws a seed ps tries limit budget room

section
variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5) (R : ℝ)
  (draws : (𝔼 p : World, (CheckpointBlockChosen.selected a seed A p m).2) ≤ R)
  (J : ℕ)
  (width : ∀ j, (supported (visited a seed A slack m) (Rows.pick a seed A slack m) j).card ≤ J)

include budget draws width in
theorem permutation_sites_queries :
    (𝔼 j, Rows.meanCalls a seed A slack m n j) ≤ Rows.siteQueries J N slack R :=
  Rows.site_queries a seed A slack m n N budget R draws J width

include budget room draws width

theorem permutation_sites_bits :
    freshMean a seed A slack m d ≤ siteBits J N m slack d R :=
  Rows.Sampler.site_bits a seed A slack m N d budget room R draws J width

theorem permutation_sites_success (L B : ℕ) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      siteLoss J N slack m n d L B R ≤
      𝔼 p : World, 𝔼 b, indicator (compact a seed A slack m n N d L p B b).join.isSome :=
  Rows.Sampler.site_success a seed A slack m n N d budget room R draws J width L B

end

theorem permutation_sites_threshold :
    siteLoss 1 135252 16 (2^142) (2^142) 3 (2^124) (2^132) 1 +
      Restoration.gammaLoss 135252 (2^142) < 1/2^100 ∧
    siteLoss 1 135252 16 (2^25) (2^25) 3 (2^28) (2^35) 1 +
      Restoration.gammaLoss 135252 (2^25) < 1/10 ∧
    siteLoss 1 135252 16 (2^25) (2^25) 1 (2^26) (2^34) 1 +
      Restoration.gammaLoss 135252 (2^25) < 1/10 ∧
    siteLoss 1 135252 16 (2^30) (2^30) 1 (2^30) (2^33) 1 +
      Restoration.gammaLoss 135252 (2^30) < 1/10 :=
  Rows.Sampler.linear_threshold

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
include hi

theorem permutation_sites_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^142) (2^142) 135252 3 (2^124) p (2^132) b =
        some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) (2^142) t).run p).1.isSome) :=
  HistoryHonest.linear_short salt x i hi

theorem permutation_sites_small :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^25) (2^25) 135252 3 (2^28) p (2^35) b =
        some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) (2^25) t).run p).1.isSome) :=
  HistoryHonest.linear_small salt x i hi

theorem permutation_sites_single :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^25) (2^25) 135252 1 (2^26) p (2^34) b =
        some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) (2^25) t).run p).1.isSome) :=
  HistoryHonest.linear_single salt x i hi

theorem permutation_sites_gib :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^30) (2^30) 135252 1 (2^30) p (2^33) b =
        some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) (2^30) t).run p).1.isSome) :=
  HistoryHonest.linear_gib salt x i hi

end ProtogaLattice.Claims.Security
