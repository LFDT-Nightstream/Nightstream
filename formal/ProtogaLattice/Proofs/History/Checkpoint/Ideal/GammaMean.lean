import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaRetry
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.FrontLoss

/-! # Averaging the stopped gamma search over adaptively selected initial visits -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound mixed_bound)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointInitialAverage (capLoss restrict_mean)
open RoK.SelectedCheckpoint (inspect)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open CheckpointInitialBlock (absorbedOps)
open CheckpointBlockChosen (capacityLoss)
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (n : ℕ) (stat : Statistic)
local notation "pick" => selected a seed A
local notation "keys" => stageKeys a seed A (absorbedOps a seed)

noncomputable def tally (k : VisitKey) (p : World) : ℝ :=
  𝔼 t, stat (retryAt a seed A n p t k)

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Q^5)

include budget room in
theorem adaptive_mean {δ : ℝ} (rate : Rate n stat δ) (pos : 0 ≤ δ) (stop : 0 ≤ stat (none,0)) :
    (𝔼 p, atReturn pick (tally a seed A n stat) p) ≤ N * (δ + stat (none,0) * capLoss N) := by
  have queried := CheckpointInitialBlock.query a seed
  have cover := key_cover a seed A (fun _ => True) (absorbedOps a seed) queried
  simp_rw [at_sum keys pick cover (tally a seed A n stat)]
  refine le_trans (visit_weight keys (fun k p => if reached pick p k then tally a seed A n stat k p else 0)
    (δ + stat (none,0) * capLoss N) ?_) ?_
  · rintro k ⟨p,mem⟩
    have possible := (mem_filter.mp mem).2
    obtain ⟨s,he,fresh,live,w,ag⟩ := stage_site a seed A (absorbedOps a seed) queried k possible
    have size : k.2.length ≤ N := by
      rw [← he]
      have site := (live w ag).1
      unfold FirstVisit at site
      rw [inspect,ite_eq_right (by simp)] at site
      exact CheckpointBlockChosen.found_length _ _ [] w s N (mixed_bound a seed _ N budget) site |>.trans
        (by simp)
    rw [he] at fresh ag
    let test := fun q => reached pick q k
    let score := fun q => if test q then tally a seed A n stat k q else 0
    refine (expect_subset (pool keys k) (fun q => RoK.Agrees q k.2)
      (pool_keys a seed A (absorbedOps a seed) queried k possible) score).trans_le ?_
    refine restrict_mean ⟨w,ag⟩ fresh (fun q => score q.val) δ pos _ stop N size
      ((Nat.add_le_add_right room.le 6).trans (by decide +kernel)) ?_ ?_
    · intro cs good inh
      refine le_trans (le_of_eq ?_) (slice_mean n stat rate test good inh)
      refine expect_congr rfl fun q _ => ?_
      have ok : FreshProfile k.2 k.1 (profile q.val k.1) := q.property.2.symm ▸ good
      simp only [score,tally,retryAt,ite_eq_left ok,average,test]
    · intro q dirty
      simp only [score,tally,retryAt,ite_eq_right dirty,Fintype.expect_const]
      split <;> first | exact le_rfl | exact stop
  · refine mul_le_mul_of_nonneg_right (stage_limit a seed A (absorbedOps a seed) N budget) ?_
    unfold capLoss
    positivity

noncomputable def gammaLoss (N n : ℕ) : ℝ :=
  capacityLoss N + N * (1/((n:ℝ)+1) + 1/(Q:ℝ)^2 + capLoss N)

include budget room in
theorem joint_miss :
    (𝔼 p, 𝔼 t, indicator ((result A (environment a seed p)).isSome ∧ (attempt a seed A n p t).1 = none)) ≤
      gammaLoss N n := by
  have mean := adaptive_mean a seed A n failure N budget room (failure_rate n) (by positivity)
    (by simp [failure,indicator])
  rw [show failure (none,0) = 1 by simp [failure,indicator],one_mul] at mean
  refine le_trans ?_ (add_le_add (escape_rate a seed A N budget room) mean)
  rw [← expect_add_distrib]
  refine expect_le_expect fun p _ => ?_
  unfold atReturn
  cases h : pick p with
  | some k =>
    obtain ⟨r,ok,clean,_⟩ := (select_iff a seed A p k).mp h
    have zero : indicator (escape a seed A p) = 0 := ite_eq_right clean
    simp only [attempt,h,ok,Option.isSome_some,true_and,zero,zero_add,Option.map_some,Option.getD_some,tally,failure,le_refl]
  | none =>
    by_cases esc : escape a seed A p
    · simp only [indicator,ite_eq_left esc,Option.map_none,Option.getD_none,add_zero]
      exact expect_le univ_nonempty fun _ _ => by split <;> norm_num
    · have no : result A (environment a seed p) = none := by
        cases out : result A (environment a seed p) with
        | none => rfl
        | some r =>
          have yes := (select_iff a seed A p _).mpr ⟨r,out,esc,rfl⟩
          rw [h] at yes
          exact nomatch yes
      simp [indicator,no,esc]

include budget room in
theorem expected_calls :
    (𝔼 p, 𝔼 t, ((attempt a seed A n p t).2 : ℝ)) ≤ N := by
  have mean := adaptive_mean a seed A n calls N budget room (calls_rate n) zero_le_one
    (by simp [calls])
  rw [show calls (none,0) = 0 by simp [calls],zero_mul,add_zero,mul_one] at mean
  refine le_trans (le_of_eq ?_) mean
  refine expect_congr rfl fun p _ => ?_
  unfold atReturn attempt
  cases pick p <;> simp [tally,calls]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
