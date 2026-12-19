import ProtogaLattice.Proofs.History.Checkpoint.Honest.Short
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Unique
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.FreshMean

/-! # Smaller reference tapes from a single selectable visit -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open CheckpointPairFuel (limit)

set_option exponentiation.threshold 1024 in
theorem fresh_threshold :
    widthLoss 1 135252 16 (2^142) (2^142) 3 (2^147) (2^147) +
      Restoration.gammaLoss 135252 (2^142) < 1/2^100 ∧
    widthLoss 1 135252 16 (2^36) (2^36) 3 (2^50) (2^50) +
      Restoration.gammaLoss 135252 (2^36) < 1/10 := by
  norm_num [widthLoss,widthMean,pricedMean,total,Restoration.gammaLoss,fee,Lazy.gap,fuel,limit,
    charge,cost,loss,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,
    replayCalls,replayDraws,Params.v1Modulus_eq]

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
open Rows.Sampler (compact widthLoss)
open Kind14Verifier (reference)
attribute [local irreducible] result Finset.expect compact Restoration.program widthLoss Restoration.gammaLoss

theorem fresh_joint (m n L B : ℕ) (δ : ℝ)
    (price : widthLoss 1 135252 16 m n 3 L B + Restoration.gammaLoss 135252 n < δ)
    (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - δ < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact a seed A 16 m n 135252 3 L p B b =
        some (some (.inl (.inl (ps.run.w,ps.w)))) ∧
        ((Restoration.program a seed A n t).run p).1.isSome) :=
  joint_of_pair a seed ps m n L B _ δ (pair_of_report a seed ps m n L B _
    (Rows.Sampler.width_success a seed A 16 m n 135252 3 (calls a seed ps) (by decide +kernel)
      1 (support_one a seed ps 16 m) L B) ok) price ok

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
local notation "s" => List.ofFn salt
local notation "state" => stateAfter salt x i
local notation "actor" => producer reference s state
include hi

theorem fresh_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference s actor 16 (2^142) (2^142) 135252 3 (2^147) p (2^147) b =
        some (some (.inl (.inl ((state).run.w,(state).w)))) ∧
        ((Restoration.program reference s actor (2^142) t).run p).1.isSome) :=
  fresh_joint reference s state (2^142) (2^142) (2^147) (2^147) _
    Rows.Sampler.fresh_threshold.1 (selected_accept salt x i hi)

theorem fresh_small :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference s actor 16 (2^36) (2^36) 135252 3 (2^50) p (2^50) b =
        some (some (.inl (.inl ((state).run.w,(state).w)))) ∧
        ((Restoration.program reference s actor (2^36) t).run p).1.isSome) :=
  fresh_joint reference s state (2^36) (2^36) (2^50) (2^50) _
    Rows.Sampler.fresh_threshold.2 (selected_accept salt x i hi)

end ProtogaLattice.Exec.IVC.HistoryHonest
