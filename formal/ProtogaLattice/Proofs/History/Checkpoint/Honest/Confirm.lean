import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmMass
import ProtogaLattice.Proofs.History.Checkpoint.Honest.RandomClock

/-! # The confirmed replay preserves the exact reference predecessor pair -/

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
open Rows.Sampler (confirmedRun confirmedLimit randomRun siteLoss)
open Restoration (finiteLoss)
open Kind14Verifier (reference)
open Finset Fintype
attribute [local irreducible] randomRun confirmedRun Finset.expect result siteLoss finiteLoss

theorem confirmed_recovery (m n d L B h ticks : ℕ) (δ : ℝ)
    (enough : confirmedLimit 135252 n L B 16 h ≤ ticks)
    (price : siteLoss 1 135252 16 m n d L B 1 + finiteLoss 135252 16 h < δ)
    (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - δ < 𝔼 p : World, 𝔼 w, indicator (∃ g,
      confirmedRun a seed A 16 m n 135252 d L B 16 h p w ticks =
        some (some (g,.inl (.inl (ps.run.w,ps.w))))) := by
  have guard := calls a seed ps
  obtain ⟨u,rfl⟩ := Nat.exists_eq_add_of_le (le_trans (Nat.le_add_right _ _) enough)
  have bound := random_recovery a seed ps m n d L B h u δ (Nat.le_of_add_le_add_left enough) price ok
  refine lt_of_lt_of_le bound (expect_le_expect fun p _ => expect_le_expect fun w _ => ?_)
  unfold indicator
  split
  next success =>
    obtain ⟨g,hit⟩ := success
    obtain ⟨r,first,clean,_,z,second,_⟩ :=
      Rows.Sampler.random_return a seed A 16 m n 135252 d L B 16 h guard p w u g _ hit
    have out := Rows.Sampler.confirmed_hit a seed A 16 m n 135252 d L B 16 h p w u g _ guard hit r z first clean second
    rw [result] at first second
    change Returned a seed (environment a seed p) A r at first
    change Returned a seed (environment a seed (Restoration.edit (CheckpointInitialBlock.rawInput a seed r.1 p) p g)) A z at second
    rw [Rows.Sampler.keep_report a seed r z _ (same_statement a seed ps _ _ r z first second)] at out
    rw [ite_eq_left (show ∃ g, confirmedRun a seed A 16 m n 135252 d L B 16 h p w
      (Restoration.confirmLimit 135252 + u) = some (some (g,.inl (.inl (ps.run.w,ps.w)))) from ⟨g,out⟩)]
  · split <;> norm_num

theorem confirmed_limits :
    confirmedLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136) < 2^161 ∧
    confirmedLimit 135252 (2^30) (2^28) 16575889408 16 (2^22) = 948498501601 ∧
    confirmedLimit 135252 (2^142) (2^124) (2^132-144*2^121) 16 (2^121) < 2^143 := by
  decide +kernel

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
local notation "s" => List.ofFn salt
local notation "state" => stateAfter salt x i
local notation "actor" => producer reference s state
include hi

theorem confirmed_small :
    1 - (9:ℝ)/100 < 𝔼 p : World, 𝔼 w, indicator (∃ g,
      confirmedRun reference s actor 16 (2^30) (2^30) 135252 1 (2^28) 16575889408 16 (2^22) p w 948498501601 =
        some (some (g,.inl (.inl ((state).run.w,(state).w))))) :=
  confirmed_recovery reference s state (2^30) (2^30) 1 (2^28) 16575889408 (2^22) 948498501601 _
    confirmed_limits.2.1.le Rows.Sampler.random_reference_loss.2.1 (selected_accept salt x i hi)

theorem confirmed_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 w, indicator (∃ g,
      confirmedRun reference s actor 16 (2^142) (2^142) 135252 3 (2^124) (2^132-144*2^121) 16 (2^121) p w (2^143) =
        some (some (g,.inl (.inl ((state).run.w,(state).w))))) :=
  confirmed_recovery reference s state (2^142) (2^142) 3 (2^124) (2^132-144*2^121) (2^121) (2^143) _
    confirmed_limits.2.2.le Rows.Sampler.random_reference_loss.2.2.1 (selected_accept salt x i hi)

end ProtogaLattice.Exec.IVC.HistoryHonest
