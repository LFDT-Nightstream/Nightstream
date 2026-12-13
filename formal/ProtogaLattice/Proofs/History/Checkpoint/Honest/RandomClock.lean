import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RandomOutput
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Linear

/-! # Joint recovery with finite randomized gamma for a chosen reference fold -/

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
open Rows.Sampler (compact randomRun randomLimit siteLoss)
open Restoration (finiteLoss)
open Kind14Verifier (reference)
open Finset Fintype
attribute [local irreducible] randomRun compact Finset.expect result siteLoss finiteLoss

theorem random_recovery (m n d L B h ticks : ℕ) (δ : ℝ)
    (enough : randomLimit 135252 n L B 16 h ≤ ticks)
    (price : siteLoss 1 135252 16 m n d L B 1 + finiteLoss 135252 16 h < δ)
    (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - δ < 𝔼 p : World, 𝔼 w, indicator (∃ g,
      randomRun a seed A 16 m n 135252 d L B 16 h p w ticks =
        some (some g,some (some (.inl (.inl (ps.run.w,ps.w)))))) := by
  have guard := calls a seed ps
  have room : 135252 < Params.v1Modulus^5 := by decide +kernel
  have pair := Rows.Sampler.site_success a seed A 16 m n 135252 d guard room
    1 (final_draws a seed ps m 135252 guard room) 1 (support_one a seed ps 16 m) L B
  have acc : (𝔼 p : World, indicator (result A (environment a seed p)).isSome) = 1 := by
    simp only [ok,indicator,ite_true,Fintype.expect_const]
  rw [acc] at pair
  refine lt_of_lt_of_le (sub_lt_sub_left price 1) ?_
  rw [← sub_sub]
  refine le_trans ((sub_le_sub pair le_rfl).trans
    (Rows.Sampler.random_mass a seed A 16 m n 135252 d L B 16 h guard room ticks enough)) ?_
  refine expect_le_expect fun p _ => expect_le_expect fun w _ => ?_
  unfold indicator
  split
  next hit =>
    obtain ⟨g,e,out⟩ := hit
    have got := (Rows.Sampler.random_parts a seed A 16 m n 135252 d L B 16 h guard p w ticks g e out).2
    have eq := evidence a seed ps 16 m n 135252 d L p B _ e got
    rw [eq] at out
    split
    · exact le_rfl
    next no => exact False.elim (no ⟨g,out⟩)
  · split <;> norm_num

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
local notation "s" => List.ofFn salt
local notation "state" => stateAfter salt x i
local notation "actor" => producer reference s state
include hi

theorem random_small :
    1 - (9:ℝ)/100 < 𝔼 p : World, 𝔼 w, indicator (∃ g,
      randomRun reference s actor 16 (2^30) (2^30) 135252 1 (2^28) 16575889408 16 (2^22) p w 944203010474 =
        some (some g,some (some (.inl (.inl ((state).run.w,(state).w)))))) :=
  random_recovery reference s state (2^30) (2^30) 1 (2^28) 16575889408 (2^22) 944203010474 _
    Rows.Sampler.random_limits.2.2.2.1.le Rows.Sampler.random_reference_loss.2.1 (selected_accept salt x i hi)

theorem random_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 w, indicator (∃ g,
      randomRun reference s actor 16 (2^142) (2^142) 135252 3 (2^124) (2^132-144*2^121) 16 (2^121) p w (2^143) =
        some (some g,some (some (.inl (.inl ((state).run.w,(state).w)))))) :=
  random_recovery reference s state (2^142) (2^142) 3 (2^124) (2^132-144*2^121) (2^121) (2^143) _
    Rows.Sampler.random_limits.2.2.2.2.2.le Rows.Sampler.random_reference_loss.2.2.1 (selected_accept salt x i hi)

end ProtogaLattice.Exec.IVC.HistoryHonest
