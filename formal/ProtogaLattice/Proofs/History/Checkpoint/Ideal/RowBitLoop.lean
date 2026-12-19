import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitPrice
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.VisitWork

/-! # Expected bit use for private attempts at a selected original visit -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointFullOutput (blockCodec)
open Lazy (Plan Demand Source pairDraws)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "u" => 320+slack
local notation "v" => 1024*d
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "drawsUsed" => pairDraws a seed A slack m
local notation "front" => scanPrice a seed A slack m d
local notation "back" => replayPrice a seed A slack m d
local notation "bill" => searchBill V P front back
variable (k : VisitKey) (i : Sample slack m)
attribute [local irreducible] Finset.expect pairDraws replayPrice scanPrice searchBill trialPlan

noncomputable def trialBits :=
  Source.freshBill u v (k.2.map Prod.fst).toFinset (fun _ => 0)
    ((trialPlan a seed A slack m k).supply i.2) i.1

local notation "price" => trialBits a seed A slack m d
local notation "work" => visitWork V P price

theorem trial_nonneg : 0 ≤ price k i := add_nonneg (Nat.cast_nonneg _) le_rfl

theorem trial_fresh (b : ℝ) :
    Source.freshBill u v (k.2.map Prod.fst).toFinset (fun x => if x.isSome then 0 else b)
      ((trialPlan a seed A slack m k).supply i.2) i.1 =
      price k i + if P i = some k then 0 else b := by
  unfold trialBits Source.freshBill
  rw [add_zero,trial_plan]
  have h := congrArg Prod.fst (observed a seed A slack m k i)
  dsimp only at h
  rw [h,view]
  split <;> simp only [Option.isSome_some,Option.isSome_none,ite_true,Bool.false_eq_true,ite_false]

theorem trial_le :
    price k i ≤ (front i:ℝ) + if P i = some k then back i else 0 := by
  rw [← trial_bill a seed A slack m d k i 0,← add_zero (price k i)]
  have h := trial_fresh a seed A slack m d k i 0
  simp only [ite_self] at h
  rw [← h]
  simp only [ite_self]
  exact Source.freshBill_le (320+slack) (1024*d) (fun _ : Option (Reply a seed) => 0)
    (k.2.map Prod.fst).toFinset ((trialPlan a seed A slack m k).supply i.2) i.1

attribute [local irreducible] visitWork trialBits Source.freshBill

theorem work_le (hit : P i = some k) : work n k i ≤ bill n k i := by
  have live := active_pool V k i (cover a seed A slack m i k hit)
  induction n with
  | zero => rw [work_zero,bill_zero]
  | succ n ih =>
    rw [work_step,bill_step]
    refine expect_le_expect fun j _ => ?_
    refine (add_le_add (trial_le a seed A slack m d k j.val) le_rfl).trans ?_
    split
    · rw [add_zero]
    · rw [add_zero]
      exact add_le_add le_rfl ih

theorem attempts_fresh (hit : P i = some k) (r : Reply a seed) (L : ℕ) :
    (attempts a seed A slack m N d k r n L).mean u v ≤ work n k i := by
  let base : CheckpointFullOutput.Completion k.2 := ⟨i.1,base_agrees a seed A slack m k i hit⟩
  induction n generalizing L with
  | zero => rw [attempts,Source.mean_finish,work_zero]
  | succ n ih =>
    let pay (x : Option (Reply a seed)) : ℝ := if x.isSome then 0 else work n k i
    have pos (x) : 0 ≤ pay x := by
      unfold pay
      split
      · exact le_rfl
      · exact work_nonneg V P price (trial_nonneg a seed A slack m d) n k i
    rw [attempts,work_step]
    rw [pool_average a seed A slack m k i hit (fun j =>
      (price k j + if P j = some k then 0 else work n k i))]
    refine le_trans (Source.private_fresh u v pay blockCodec Lazy.block_fits d pos
      (trialPlan a seed A slack m k) base (fuel N m) L _ ?_ ?_) ?_
    · rfl
    · intro x left
      cases x with
      | none =>
        simp only [pay,Option.isSome_none,Bool.false_eq_true,ite_false]
        exact ih left
      | some y =>
        simp only [pay,Option.isSome_some,ite_true,Source.mean_finish,le_refl]
    · refine le_of_eq (expect_congr rfl fun b _ => expect_congr rfl fun p _ => ?_)
      exact trial_fresh a seed A slack m d k (p.val,b) (work n k i)

theorem attempts_mean (hit : P i = some k) (r : Reply a seed) (L : ℕ) :
    (attempts a seed A slack m N d k r n L).mean u v ≤ bill n k i :=
  (attempts_fresh a seed A slack m n N d k i hit r L).trans (work_le a seed A slack m n d k i hit)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
