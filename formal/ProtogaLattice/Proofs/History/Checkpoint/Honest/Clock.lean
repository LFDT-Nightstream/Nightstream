import ProtogaLattice.Proofs.History.Checkpoint.Honest.Linear
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ClockSampler

/-! # Joint honest recovery at finite sampler clocks -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal.Byte
  InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open CheckpointBlockChosen (World)
open Math
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

open Rows.Sampler (timed compact clockLimit)
open Kind14Verifier (reference)
attribute [local irreducible] timed compact Restoration.program Finset.expect

theorem clock_profiles :
    clockLimit 135252 (2^25) (2^26) (2^34) = 172537774416 ∧
    clockLimit 135252 (2^142) (2^124) (2^132) < 2^143 := by decide +kernel

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
local notation "s" => List.ofFn salt
local notation "state" => stateAfter salt x i
local notation "actor" => producer reference s state
include hi

theorem clock_single :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (timed reference s actor 16 (2^25) (2^25) 135252 1 (2^26) p (2^34) b 172537774416 =
        some (some (some (.inl (.inl ((state).run.w,(state).w))))) ∧
        ((Restoration.program reference s actor (2^25) t).run p).1.isSome) := by
  simp only [fun p b => Rows.Sampler.timed_exact reference s actor 16 (2^25) (2^25) 135252 1
    (2^26) p (calls reference s state) (2^34) b 172537774416 clock_profiles.1.le,Option.some.injEq]
  exact linear_single salt x i hi

theorem clock_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (timed reference s actor 16 (2^142) (2^142) 135252 3 (2^124) p (2^132) b (2^143) =
        some (some (some (.inl (.inl ((state).run.w,(state).w))))) ∧
        ((Restoration.program reference s actor (2^142) t).run p).1.isSome) := by
  simp only [fun p b => Rows.Sampler.timed_exact reference s actor 16 (2^142) (2^142) 135252 3
    (2^124) p (calls reference s state) (2^132) b (2^143) clock_profiles.2.le,Option.some.injEq]
  exact linear_short salt x i hi

end ProtogaLattice.Exec.IVC.HistoryHonest
