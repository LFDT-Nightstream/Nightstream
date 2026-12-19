import ProtogaLattice.Proofs.History.Checkpoint.Honest.GammaShift

/-! # Charging failures of a deterministic gamma replay to the original and edited worlds -/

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
open CheckpointBlockChosen (escape capacityLoss)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open Restoration (Ready)
open Finset Fintype

theorem injective_charge {Ω : Type} [Fintype Ω] (event target : Ω → Prop)
    (move back : Ω → Ω) (lift : ∀ p, event p → back (move p) = p ∧ target (move p)) :
    (𝔼 p, indicator (event p)) ≤ 𝔼 p, indicator (target p) := by
  unfold indicator
  rw [Fintype.expect_eq_sum_div_card,Fintype.expect_eq_sum_div_card,
    Finset.sum_boole,Finset.sum_boole]
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  apply Nat.cast_le.mpr
  refine Finset.card_le_card_of_injOn move ?_ ?_
  · intro p hp
    exact mem_filter.mpr ⟨mem_univ _,(lift p (mem_filter.mp hp).2).2⟩
  · intro p hp q hq eq
    exact (lift p (mem_filter.mp hp).2).1.symm.trans
      ((congrArg back eq).trans (lift q (mem_filter.mp hq).2).1)

noncomputable def shiftLoss (N : ℕ) := Restoration.entryLoss N + capacityLoss N

local notation "attempt" => Restoration.step a seed A
attribute [local irreducible] result producer Restoration.step Restoration.Ready Finset.expect

theorem shift_success (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 ≤ (𝔼 p : World, indicator ((attempt).run p).1.isSome) + shiftLoss N := by
  let bad := fun p : World => Ready a seed A p ∧ ¬ ((attempt).run p).1.isSome
  have inj : (𝔼 p, indicator (bad p)) ≤ 𝔼 p, indicator (escape a seed A p) := by
    refine injective_charge bad _ (advance a seed ps) (retreat a seed ps) ?_
    rintro p ⟨ready,miss⟩
    obtain ⟨back,success⟩ := reversible a seed ps p ready
    refine ⟨back,?_⟩
    by_contra clean
    exact miss (by rw [success (ok _) clean]; rfl)
  have entry := Restoration.entry_failure a seed A N budget room
  simp only [ok,true_and] at entry
  refine le_trans ?_ (add_le_add le_rfl (add_le_add entry
    (inj.trans (escape_rate a seed A N budget room))))
  rw [← expect_add_distrib,← expect_add_distrib]
  refine le_expect univ_nonempty fun p _ => ?_
  by_cases ready : Ready a seed A p <;> cases success : ((attempt).run p).1 <;>
    norm_num [bad,indicator,ready,success]

theorem shift_scale : shiftLoss 135252 < 1/2^218 := by
  norm_num [shiftLoss,Restoration.entryLoss,capacityLoss,CheckpointInitialAverage.capLoss,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.HistoryHonest
