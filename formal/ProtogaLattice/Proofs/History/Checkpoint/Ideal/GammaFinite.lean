import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaDraw

/-! # Adaptive gamma recovery and expected retries from bounded integer draws -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape capacityLoss)
open CheckpointGamma (E)
open CheckpointPermutation (Block)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "pick" => selected a seed A
variable (s n : ℕ) (p : World)
local notation "trialRun" => attempt a seed A n p
local notation "actual" => fun t => trialRun (decodeTape s n t)
local notation "paid" => attempt a seed A (n+1) p

noncomputable def finiteLoss (N s n : ℕ) := entryLoss N + drawFee s n * N

attribute [local irreducible] selected result Finset.expect

theorem finite_work_point :
    (𝔼 t, (((actual) t).2:ℝ)) ≤ inflation s * 𝔼 t, ((trialRun t).2:ℝ) := by
  unfold attempt
  cases pick p with
  | none => simp
  | some k =>
    by_cases ok : FreshProfile k.2 k.1 (profile p k.1)
    · simp only [retryAt,ite_eq_left ok,distinctReturn,decodeTape,CheckpointSampledWork.search_mapped]
      rw [Retry.cost,Retry.cost]
      exact draw_calls s n _
    · simp [retryAt,ok]

theorem finite_miss_point :
    (𝔼 t, indicator ((result A (environment a seed p)).isSome ∧ ((actual) t).1 = none)) ≤
      indicator ((result A (environment a seed p)).isSome ∧ ¬ Ready a seed A p) +
        drawFee s n * 𝔼 t, ((paid t).2:ℝ) := by
  by_cases ready : Ready a seed A p
  · rw [show indicator ((result A (environment a seed p)).isSome ∧ ¬ Ready a seed A p) = 0 from
      ite_eq_right (fun h => h.2 ready),zero_add]
    obtain ⟨k,hit,good⟩ := ready
    obtain ⟨r,ok,_,_⟩ := (select_iff a seed A p k).mp hit
    simp only [attempt,hit,retryAt,ite_eq_left good,ok,Option.isSome_some,true_and]
    refine le_trans (draw_miss s n _ _) ?_
    simp only [distinctReturn,Retry.cost,le_refl]
  · have cost : 0 ≤ drawFee s n * 𝔼 t, ((paid t).2:ℝ) := by
      refine mul_nonneg (by unfold drawFee inflation; positivity) ?_
      exact expect_nonneg fun _ _ => Nat.cast_nonneg _
    refine le_trans ?_ (le_add_of_nonneg_right cost)
    refine expect_le univ_nonempty fun t _ => ?_
    simp only [indicator,ready,not_false_eq_true,and_true]
    split_ifs <;> norm_num
    tauto

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem finite_calls :
    (𝔼 p : World, 𝔼 t, ((attempt a seed A n p (decodeTape s n t)).2:ℝ)) ≤ inflation s * N := by
  refine le_trans (expect_le_expect fun p _ => finite_work_point a seed A s n p) ?_
  rw [← Finset.mul_expect]
  exact mul_le_mul_of_nonneg_left (expected_calls a seed A n N budget room)
    (zero_le_one.trans (unit_le_inflation s))

theorem finite_failure :
    (𝔼 p : World, 𝔼 t, indicator ((result A (environment a seed p)).isSome ∧
      ((program a seed A n (decodeTape s n t)).run p).1 = none)) ≤ finiteLoss N s n := by
  simp only [program_run]
  refine le_trans (expect_le_expect fun p _ => finite_miss_point a seed A s n p) ?_
  rw [expect_add_distrib,← Finset.mul_expect]
  exact add_le_add (entry_failure a seed A N budget room)
    (mul_le_mul_of_nonneg_left (expected_calls a seed A (n+1) N budget room)
      (by unfold drawFee inflation; positivity))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
