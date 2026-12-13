import ProtogaLattice.Proofs.History.Checkpoint.Honest.Short
import ProtogaLattice.Proofs.History.Checkpoint.Honest.FinalDraws
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Unique
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SiteMean

/-! # Reference fold with one initial visit and one expected final retry -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open CheckpointPairFuel (limit)

set_option exponentiation.threshold 1024 in
theorem linear_threshold :
    siteLoss 1 135252 16 (2^142) (2^142) 3 (2^124) (2^132) 1 +
      Restoration.gammaLoss 135252 (2^142) < 1/2^100 ∧
    siteLoss 1 135252 16 (2^25) (2^25) 3 (2^28) (2^35) 1 +
      Restoration.gammaLoss 135252 (2^25) < 1/10 ∧
    siteLoss 1 135252 16 (2^25) (2^25) 1 (2^26) (2^34) 1 +
      Restoration.gammaLoss 135252 (2^25) < 1/10 ∧
    siteLoss 1 135252 16 (2^30) (2^30) 1 (2^30) (2^33) 1 +
      Restoration.gammaLoss 135252 (2^30) < 1/10 := by
  norm_num [siteLoss,siteQueries,siteBits,pricedMean,siteReads,Restoration.gammaLoss,fee,
    Lazy.gap,fuel,limit,loss,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,
    remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,
    Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler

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

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "Q" => Params.v1Modulus
local notation "A" => producer a seed ps
open Finset Fintype
open Rows.Sampler (compact siteLoss)
open Kind14Verifier (reference)
attribute [local irreducible] result Finset.expect compact Restoration.program siteLoss Restoration.gammaLoss

theorem linear_joint (m n d L B : ℕ) (δ : ℝ)
    (price : siteLoss 1 135252 16 m n d L B 1 + Restoration.gammaLoss 135252 n < δ)
    (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - δ < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact a seed A 16 m n 135252 d L p B b =
        some (some (.inl (.inl (ps.run.w,ps.w)))) ∧
        ((Restoration.program a seed A n t).run p).1.isSome) :=
  joint_of_pair a seed ps m n L B _ δ (pair_of_report a seed ps m n L B _
    (Rows.Sampler.site_success a seed A 16 m n 135252 d (calls a seed ps) (by decide +kernel)
      1 (final_draws a seed ps m 135252 (calls a seed ps) (by decide +kernel))
      1 (support_one a seed ps 16 m) L B) ok) price ok

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
local notation "s" => List.ofFn salt
local notation "state" => stateAfter salt x i
local notation "actor" => producer reference s state
include hi

theorem linear_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference s actor 16 (2^142) (2^142) 135252 3 (2^124) p (2^132) b =
        some (some (.inl (.inl ((state).run.w,(state).w)))) ∧
        ((Restoration.program reference s actor (2^142) t).run p).1.isSome) :=
  linear_joint reference s state (2^142) (2^142) 3 (2^124) (2^132) _
    Rows.Sampler.linear_threshold.1 (selected_accept salt x i hi)

theorem linear_small :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference s actor 16 (2^25) (2^25) 135252 3 (2^28) p (2^35) b =
        some (some (.inl (.inl ((state).run.w,(state).w)))) ∧
        ((Restoration.program reference s actor (2^25) t).run p).1.isSome) :=
  linear_joint reference s state (2^25) (2^25) 3 (2^28) (2^35) _
    Rows.Sampler.linear_threshold.2.1 (selected_accept salt x i hi)

theorem linear_single :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference s actor 16 (2^25) (2^25) 135252 1 (2^26) p (2^34) b =
        some (some (.inl (.inl ((state).run.w,(state).w)))) ∧
        ((Restoration.program reference s actor (2^25) t).run p).1.isSome) :=
  linear_joint reference s state (2^25) (2^25) 1 (2^26) (2^34) _
    Rows.Sampler.linear_threshold.2.2.1 (selected_accept salt x i hi)

theorem linear_gib :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference s actor 16 (2^30) (2^30) 135252 1 (2^30) p (2^33) b =
        some (some (.inl (.inl ((state).run.w,(state).w)))) ∧
        ((Restoration.program reference s actor (2^30) t).run p).1.isSome) :=
  linear_joint reference s state (2^30) (2^30) 1 (2^30) (2^33) _
    Rows.Sampler.linear_threshold.2.2.2 (selected_accept salt x i hi)

end ProtogaLattice.Exec.IVC.HistoryHonest
