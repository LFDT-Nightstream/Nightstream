import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaStep

/-! # How often the selected six-block walk cannot be edited -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape capacityLoss)
open CheckpointGamma (E)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointInitialAverage (capLoss)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "pick" => selected a seed A

noncomputable def skipped : Statistic := fun z => indicator (z.2 = 0)

theorem skipped_nonneg (z : Option E × ℕ) : 0 ≤ skipped z := by
  unfold skipped indicator
  split <;> norm_num

theorem skipped_rate : Rate 1 skipped 0 := by
  intro test
  refine expect_le univ_nonempty fun g _ => ?_
  split
  · refine expect_le univ_nonempty fun t _ => ?_
    obtain ⟨x,t⟩ := t
    cases t
    cases eq : test x <;> simp [skipped,indicator,distinctReturn,Retry.search,eq]
  · exact le_rfl

def Ready (p : World) : Prop :=
  ∃ k, pick p = some k ∧ FreshProfile k.2 k.1 (profile p k.1)

noncomputable def entryLoss (N : ℕ) : ℝ := capacityLoss N + N * capLoss N

attribute [local irreducible] selected result Finset.expect

theorem skipped_charge (n : ℕ) (p : World) (k : VisitKey)
    (bad : ¬ FreshProfile k.2 k.1 (profile p k.1)) :
    tally a seed A n skipped k p = 1 := by
  unfold tally
  simp only [retryAt,ite_eq_right bad,Fintype.expect_const]
  simp [skipped,indicator]

theorem entry_point (n : ℕ) (p : World) :
    indicator ((result A (environment a seed p)).isSome ∧ ¬ Ready a seed A p) ≤
      indicator (escape a seed A p) + atReturn pick (tally a seed A n skipped) p := by
  have pos : 0 ≤ atReturn pick (tally a seed A n skipped) p := by
    unfold atReturn
    cases pick p with
    | none => exact le_rfl
    | some k =>
      change 0 ≤ tally a seed A n skipped k p
      unfold tally
      apply expect_nonneg
      exact fun _ _ => skipped_nonneg _
  unfold indicator
  split
  next bad =>
    split
    · exact le_add_of_nonneg_right pos
    next clean =>
      obtain ⟨r,ok⟩ := Option.isSome_iff_exists.mp bad.1
      have hit := (select_iff a seed A p _).mpr ⟨r,ok,clean,rfl⟩
      rw [zero_add,atReturn,hit,Option.map_some,Option.getD_some,
        skipped_charge a seed A n p _ (fun good => bad.2 ⟨_,hit,good⟩)]
  · exact add_nonneg (by split <;> norm_num) pos

theorem entry_failure (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, indicator ((result A (environment a seed p)).isSome ∧ ¬ Ready a seed A p)) ≤
      entryLoss N := by
  have mean := adaptive_mean a seed A 1 skipped N budget room skipped_rate le_rfl
    (by simp [skipped,indicator])
  rw [show skipped (none,0) = 1 by simp [skipped,indicator],one_mul,zero_add] at mean
  refine le_trans ?_ (add_le_add (escape_rate a seed A N budget room) mean)
  rw [← expect_add_distrib]
  exact expect_le_expect fun p _ => entry_point a seed A 1 p

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
