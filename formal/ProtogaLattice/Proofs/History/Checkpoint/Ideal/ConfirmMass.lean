import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmReturn

/-! # Charge either type of collision once on the confirmed run -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype HistoryFoldCollision
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open CheckpointInitialBlock (rawInput)
open Lazy (Word)
open Restoration (confirmLimit confirmClock prioritize edit)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h : ℕ)
local notation "base" => randomRun a seed A slack m n N d L B s h
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes)
open Restoration (finiteLoss)
attribute [local irreducible] result randomRun confirmedRun Finset.expect Opens Solved Collides prioritize
local notation "checked" => confirmedRun a seed A slack m n N d L B s h
variable (ticks : ℕ)

noncomputable def confirmedRate (event : Event a seed) :=
  𝔼 p : World, 𝔼 w, indicator
    (event (result A (environment a seed p)) (((checked p w ticks).join).map Prod.snd))

local notation "mass" => confirmedRate a seed A slack m n N d L B s h ticks
variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem confirmed_iff (p : World) (w : Word (randomWidth B s h)) :
    (∃ g e, checked p w (confirmLimit N + ticks) = some (some (g,e))) ↔
      ∃ g e, base p w ticks = some (some g,some (some e)) := by
  constructor
  · rintro ⟨g,e,out⟩
    obtain ⟨_,old,hit⟩ := confirmed_source a seed A slack m n N d L B s h p w _ g e budget out
    rw [Nat.add_sub_cancel_left] at hit
    exact ⟨g,old,hit⟩
  · rintro ⟨g,e,hit⟩
    obtain ⟨r,ok,clean,_,z,other,_⟩ := random_return a seed A slack m n N d L B s h budget p w _ g e hit
    exact ⟨g,_,confirmed_hit a seed A slack m n N d L B s h p w _ g e budget hit r z ok clean other⟩

theorem confirmed_partition :
    (𝔼 p : World, 𝔼 w, indicator (∃ g e, checked p w ticks = some (some (g,e)))) =
      mass (fun r e => Opens r (witnesses e)) +
      mass (fun _ e => Solved seed (reportBytes e)) +
      mass (fun r e => Collides r (reportBytes e)) := by
  unfold confirmedRate
  rw [← expect_add_distrib,← expect_add_distrib]
  refine expect_congr rfl fun p _ => ?_
  rw [← expect_add_distrib,← expect_add_distrib]
  refine expect_congr rfl fun w _ => ?_
  rcases out : checked p w ticks with _|_|⟨g,e⟩
  · simp [witnesses,reportBytes,Lazy.Delivery.no_kernel,Lazy.Delivery.no_opening,
      Lazy.Delivery.no_digest,indicator]
  · simp [witnesses,reportBytes,Lazy.Delivery.no_kernel,Lazy.Delivery.no_opening,
      Lazy.Delivery.no_digest,indicator]
  · obtain ⟨r,hit,_,valid,_⟩ := confirmed_return a seed A slack m n N d L B s h budget p w ticks g e out
    have eq := Lazy.Delivery.row_partition (some r) (some e) (by
      rintro z zhit
      cases Option.some.inj zhit
      exact ⟨r,rfl,valid⟩)
    rw [hit]
    simp only [Option.isSome_some,true_and,reduceCtorEq,Option.join_some,Option.map_some,
      Option.some.injEq,Prod.mk.injEq] at eq ⊢
    by_cases good : Opens (some r) (witnesses (some e)) <;>
      simp [indicator,good] at eq ⊢ <;> linarith only [eq]

variable (room : N < Params.v1Modulus^5) (enough : confirmedLimit N n L B s h ≤ ticks)
include room enough

theorem confirmed_success :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      (limitedLoss N slack m n d L B + finiteLoss N s h) ≤
      𝔼 p : World, 𝔼 w, indicator (∃ g e, checked p w ticks = some (some (g,e))) := by
  obtain ⟨u,rfl⟩ := Nat.exists_eq_add_of_le (le_trans (Nat.le_add_right _ _) enough)
  simp only [confirmed_iff a seed A slack m n N d L B s h u budget]
  exact random_success a seed A slack m n N d L B s h budget room u (Nat.le_of_add_le_add_left enough)

theorem confirmed_witnesses :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      (limitedLoss N slack m n d L B + finiteLoss N s h) -
      mass (fun _ e => Solved seed (reportBytes e)) -
      mass (fun r e => Collides r (reportBytes e)) ≤
      mass (fun r e => Opens r (witnesses e)) := by
  have bound := confirmed_success a seed A slack m n N d L B s h ticks budget room enough
  rw [confirmed_partition a seed A slack m n N d L B s h ticks budget] at bound
  rw [sub_le_iff_le_add,sub_le_iff_le_add,add_right_comm]
  exact bound

omit budget room enough in
theorem confirmed_guarded (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20)) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - 1/2^100 -
      confirmedRate a seed A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161)
        (fun _ e => Solved seed (reportBytes e)) -
      confirmedRate a seed A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161)
        (fun r e => Collides r (reportBytes e)) ≤
      confirmedRate a seed A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161)
        (fun r e => Opens r (witnesses e)) :=
  (sub_le_sub (sub_le_sub (sub_le_sub le_rfl random_guarded_loss.le) le_rfl) le_rfl).trans
    (confirmed_witnesses a seed A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151)
      16 (2^136) (2^161) budget (by decide +kernel) (by decide +kernel))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
