import ProtogaLattice.Proofs.History.Checkpoint.Honest.Confirm

/-! # Checked gamma disagreements and witness recovery for both accepted statements -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer escape)
open Rows.Sampler (confirmedRun confirmedLimit randomRun randomWidth limitedLoss confirmedRate)
open HistoryHonest (stateAfter producer)
open Kind14Verifier (reference)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect result randomRun confirmedRun limitedLoss Restoration.finiteLoss
set_option maxRecDepth 4096

open CheckpointGamma (E)
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes DigestAt ValidPair)
open CheckpointInitialBlock (rawInput)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)

open Restoration (edit finiteLoss confirmLimit)
open CheckpointPhysicalReport (checkBytes)

theorem permutation_confirm_queries (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (p : World) (g : E) (e : ReturnProof a seed) :
    ((Restoration.confirm a seed A g e).trace p).length ≤ N + (6 + N) :=
  Restoration.confirm_queries a seed A g e p N budget

section
variable (slack m n N d L B s h : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem permutation_confirm_iff (ticks : ℕ) (p : World) (w : Lazy.Word (randomWidth B s h)) :
    (∃ g e, confirmedRun a seed A slack m n N d L B s h p w (confirmLimit N + ticks) = some (some (g,e))) ↔
      ∃ g e, randomRun a seed A slack m n N d L B s h p w ticks = some (some g,some (some e)) :=
  Rows.Sampler.confirmed_iff a seed A slack m n N d L B s h ticks budget p w

theorem permutation_confirm_return (p : World) (w : Lazy.Word (randomWidth B s h))
    (ticks : ℕ) (g : E) (e : ReturnProof a seed) (out : confirmedRun a seed A slack m n N d L B s h p w ticks = some (some (g,e))) :
    ∃ r, result A (environment a seed p) = some r ∧ ¬escape a seed A p ∧
      Proves (statement a seed r.1) e ∧
      let x := rawInput a seed r.1 p
      let q := edit x p g
      ∃ z, result A (environment a seed q) = some z ∧ ¬escape a seed A q ∧
        RoK.Agrees q (visitKey a seed A p x).2 ∧ rawInput a seed z.1 q = x ∧
        visitKey a seed A q (rawInput a seed z.1 q) = visitKey a seed A p x ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) z.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) ∧
        (statement a seed r.1 = statement a seed z.1 ∨
          e = .inr (r.1,z.1) ∧ DigestAt a seed r.1.running (reportBytes (some e)) ∧
          ∃ bs, reportBytes (some e) = some bs ∧ checkBytes a seed bs = true) :=
  Rows.Sampler.confirmed_return a seed A slack m n N d L B s h budget p w ticks g e out

theorem permutation_confirm_opening (p : World) (w : Lazy.Word (randomWidth B s h))
    (ticks : ℕ) (g : E) (pair : Lazy.Delivery.Pair)
    (out : confirmedRun a seed A slack m n N d L B s h p w ticks = some (some (g,.inl (.inl pair)))) :
    ∃ r, result A (environment a seed p) = some r ∧ ValidPair a seed r.1 pair ∧
      let q := edit (rawInput a seed r.1 p) p g
      ∃ z, result A (environment a seed q) = some z ∧
        statement a seed r.1 = statement a seed z.1 ∧ ValidPair a seed z.1 pair :=
  Rows.Sampler.confirmed_opening a seed A slack m n N d L B s h budget p w ticks g pair out

theorem permutation_confirm_success (ticks : ℕ) (room : N < Params.v1Modulus^5)
    (enough : confirmedLimit N n L B s h ≤ ticks) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      (limitedLoss N slack m n d L B + finiteLoss N s h) ≤
      𝔼 p : World, 𝔼 w, indicator (∃ g e, confirmedRun a seed A slack m n N d L B s h p w ticks = some (some (g,e))) :=
  Rows.Sampler.confirmed_success a seed A slack m n N d L B s h ticks budget room enough

theorem permutation_confirm_witnesses (ticks : ℕ) (room : N < Params.v1Modulus^5)
    (enough : confirmedLimit N n L B s h ≤ ticks) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      (limitedLoss N slack m n d L B + finiteLoss N s h) -
      confirmedRate a seed A slack m n N d L B s h ticks (fun _ e => Solved seed (reportBytes e)) -
      confirmedRate a seed A slack m n N d L B s h ticks (fun r e => Collides r (reportBytes e)) ≤
      confirmedRate a seed A slack m n N d L B s h ticks (fun r e => Opens r (witnesses e)) :=
  Rows.Sampler.confirmed_witnesses a seed A slack m n N d L B s h ticks budget room enough

end

theorem permutation_confirm_limits :
    confirmedLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136) < 2^161 ∧
    confirmedLimit 135252 (2^30) (2^28) 16575889408 16 (2^22) = 948498501601 ∧
    confirmedLimit 135252 (2^142) (2^124) (2^132-144*2^121) 16 (2^121) < 2^143 :=
  HistoryHonest.confirmed_limits

theorem permutation_confirm_guarded (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20)) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - 1/2^100 -
      confirmedRate a seed A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161)
        (fun _ e => Solved seed (reportBytes e)) -
      confirmedRate a seed A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161)
        (fun r e => Collides r (reportBytes e)) ≤
      confirmedRate a seed A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161)
        (fun r e => Opens r (witnesses e)) :=
  Rows.Sampler.confirmed_guarded a seed A budget

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
include hi

theorem permutation_confirm_small :
    1 - (9:ℝ)/100 < 𝔼 p : World, 𝔼 w, indicator (∃ g,
      confirmedRun reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^30) (2^30) 135252 1 (2^28) 16575889408 16 (2^22) p w 948498501601 =
        some (some (g,.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w))))) :=
  HistoryHonest.confirmed_small salt x i hi

theorem permutation_confirm_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 w, indicator (∃ g,
      confirmedRun reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^142) (2^142) 135252 3 (2^124) (2^132-144*2^121) 16 (2^121) p w (2^143) =
        some (some (g,.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w))))) :=
  HistoryHonest.confirmed_short salt x i hi

end ProtogaLattice.Claims.Security
