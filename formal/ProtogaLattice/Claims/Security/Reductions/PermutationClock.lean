import ProtogaLattice.Proofs.History.Checkpoint.Honest.Clock

/-! # One clock for permutation replay, cache operations and sampler bits -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer)
open Rows.Sampler (compact timed clockLimit siteLoss)
open HistoryHonest (stateAfter producer)
open Kind14Verifier (reference)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect result timed compact Restoration.program
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n N d : ℕ)

section
variable (L : ℕ) (p : World)
  (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem permutation_clock_cutoff (B : ℕ) (b : Lazy.Word B) :
    ∃ used ≤ clockLimit N n L B, ∀ ticks,
      timed a seed A slack m n N d L p B b ticks =
        if used ≤ ticks then some (compact a seed A slack m n N d L p B b) else none :=
  Rows.Sampler.timed_cutoff a seed A slack m n N d L p budget B b

theorem permutation_clock_exact (B : ℕ) (b : Lazy.Word B) (ticks : ℕ) (room : clockLimit N n L B ≤ ticks) :
    timed a seed A slack m n N d L p B b ticks = some (compact a seed A slack m n N d L p B b) :=
  Rows.Sampler.timed_exact a seed A slack m n N d L p budget B b ticks room

theorem permutation_clock_success (room : N < Params.v1Modulus^5) (R : ℝ)
    (draws : (𝔼 w : World, (CheckpointBlockChosen.selected a seed A w m).2) ≤ R)
    (J : ℕ) (width : ∀ j, (supported (visited a seed A slack m) (Rows.pick a seed A slack m) j).card ≤ J)
    (B ticks : ℕ) (enoughTime : clockLimit N n L B ≤ ticks) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - siteLoss J N slack m n d L B R ≤
      𝔼 p : World, 𝔼 b, indicator (timed a seed A slack m n N d L p B b ticks).join.join.isSome :=
  Rows.Sampler.timed_success a seed A slack m n N d L budget room R draws J width B ticks enoughTime

end

theorem permutation_clock_profiles :
    clockLimit 135252 (2^25) (2^26) (2^34) = 172537774416 ∧
    clockLimit 135252 (2^142) (2^124) (2^132) < 2^143 :=
  HistoryHonest.clock_profiles

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
include hi

theorem permutation_clock_single :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (timed reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^25) (2^25) 135252 1 (2^26) p (2^34) b 172537774416 =
        some (some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w))))) ∧
        ((Restoration.program reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) (2^25) t).run p).1.isSome) :=
  HistoryHonest.clock_single salt x i hi

theorem permutation_clock_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (timed reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^142) (2^142) 135252 3 (2^124) p (2^132) b (2^143) =
        some (some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w))))) ∧
        ((Restoration.program reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) (2^142) t).run p).1.isSome) :=
  HistoryHonest.clock_short salt x i hi

end ProtogaLattice.Claims.Security
