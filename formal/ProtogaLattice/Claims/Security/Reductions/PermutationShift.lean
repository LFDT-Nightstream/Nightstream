import ProtogaLattice.Proofs.History.Checkpoint.Honest.JointClock

/-! # Deterministic gamma restoration for one fixed honest state -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer)
open Rows.Sampler (compact jointRun jointLimit)
open HistoryHonest (stateAfter producer)
open Kind14Verifier (reference)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect result jointRun compact Restoration.step
set_option maxRecDepth 4096

open CheckpointGamma (E)
open CheckpointInitialBlock (rawInput)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)

theorem permutation_shift_queries (p : World) (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    ((Restoration.step a seed A).trace p).length ≤ 2*N + 6 :=
  Restoration.step_queries a seed A p N budget

theorem permutation_shift_cutoff (slack m n N d L : ℕ) (p : World) (B : ℕ) (b : Lazy.Word B)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    ∃ used ≤ jointLimit N n L B, ∀ ticks,
      jointRun a seed A slack m n N d L p B b ticks =
        if used ≤ ticks then some (((Restoration.step a seed A).run p).1,compact a seed A slack m n N d L p B b)
        else none :=
  Rows.Sampler.joint_cutoff a seed A slack m n N d L p B b budget

variable (ps : (a.lane seed).ProverState)

theorem permutation_shift_success (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed (producer a seed ps))) N)
    (room : N < Params.v1Modulus^5)
    (ok : ∀ p : World, (result (producer a seed ps) (environment a seed p)).isSome = true) :
    1 ≤ (𝔼 p : World, indicator ((Restoration.step a seed (producer a seed ps)).run p).1.isSome) +
      HistoryHonest.shiftLoss N :=
  HistoryHonest.shift_success a seed ps N budget room ok

theorem permutation_shift_scale : HistoryHonest.shiftLoss 135252 < 1/2^218 :=
  HistoryHonest.shift_scale

theorem permutation_shift_changed (slack m n d L : ℕ) (p : World) (B : ℕ) (b : Lazy.Word B) (ticks : ℕ) (g : E)
    (out : Option (Option (ReturnProof a seed)))
    (hit : jointRun a seed (producer a seed ps) slack m n 135252 d L p B b ticks = some (some g,out)) :
    ∃ r, result (producer a seed ps) (environment a seed p) = some r ∧
      let q := Restoration.edit (rawInput a seed r.1 p) p g
      ∃ s, result (producer a seed ps) (environment a seed q) = some s ∧
        statement a seed r.1 = statement a seed s.1 ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) s.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) :=
  HistoryHonest.joint_changed a seed ps slack m n d L p B b ticks g out hit

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
include hi

theorem permutation_shift_single :
    1 - (17:ℝ)/200 < 𝔼 p : World, 𝔼 b,
      indicator (∃ g, jointRun reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^25) (2^25) 135252 1 (2^26) p (2^34) b 172538044926 =
        some (some g,some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))))) :=
  HistoryHonest.shift_single salt x i hi

theorem permutation_shift_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b,
      indicator (∃ g, jointRun reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^142) (2^142) 135252 3 (2^124) p (2^132) b (2^143) =
        some (some g,some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w)))))) :=
  HistoryHonest.shift_short salt x i hi

end ProtogaLattice.Claims.Security
