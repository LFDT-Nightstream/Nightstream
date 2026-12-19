import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitBound
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitMean

/-! # Bit exhaustion from distinct private inputs at selectable visits -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open Lazy (Source pairDraws)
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
open HistoryFoldCollision
local notation "price" => trialBits a seed A slack m d
attribute [local irreducible] Finset.expect pairDraws trialBits visitWork result requests compact

noncomputable def freshMean :=
  𝔼 j, (((u:ℕ):ℝ) * drawsUsed j + ∑ h ∈ supported V P j, price h j)

theorem requests_fresh (L : ℕ) :
    (𝔼 p : World, (requests a seed A slack m n N d L p).mean u v) ≤
      freshMean a seed A slack m d := by
  have bound : (𝔼 j, freshPrice a seed A slack m n d j) ≤ freshMean a seed A slack m d := by
    unfold freshPrice freshMean
    rw [expect_add_distrib,expect_add_distrib]
    exact add_le_add le_rfl
      (work_mean V P price (cover a seed A slack m) (trial_nonneg a seed A slack m d) n)
  rw [← univ_product_univ,expect_product] at bound
  exact (expect_le_expect fun p _ => start_fresh a seed A slack m n N d L p).trans bound

theorem fresh_exhaustion (L B : ℕ) :
    (𝔼 p : World, 𝔼 b, indicator (compact a seed A slack m n N d L p B b = none)) ≤
      freshMean a seed A slack m d / ((B:ℝ)+1) := by
  simp_rw [exhaustion]
  refine le_trans (expect_le_expect fun p _ =>
    Source.tail u v (requests a seed A slack m n N d L p) B) ?_
  simp only [div_eq_mul_inv,← Finset.expect_mul]
  exact mul_le_mul_of_nonneg_right (requests_fresh a seed A slack m n N d L) (by positivity)

noncomputable def widthLoss (J N slack m n d L B : ℕ) :=
  total N slack m n d L + widthMean J N m slack d / ((B:ℝ)+1)

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5) (J : ℕ)
  (width : ∀ j, (supported (visited a seed A slack m) (pick a seed A slack m) j).card ≤ J)
include budget room width

theorem fresh_cap : freshMean a seed A slack m d ≤ widthMean J N m slack d := by
  apply mean_cap a seed A slack m N d budget room J (fun j => ∑ h ∈ supported V P j, price h j)
  rw [Finset.mul_expect,← expect_add_distrib]
  exact expect_le_expect fun j _ => support_bound V P price (fun x => front x) back j J
    (width j) (Nat.cast_nonneg _) (replayPrice_nonneg a seed A slack m d j)
    (fun h => trial_le a seed A slack m d h j)

theorem width_success (L B : ℕ) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - widthLoss J N slack m n d L B ≤
      𝔼 p : World, 𝔼 b, indicator (compact a seed A slack m n N d L p B b).join.isSome := by
  have step := expect_le_expect (s := univ) fun p _ =>
    report_change a seed A slack m n N d L B p (fun z => z.isSome) (by simp)
  rw [expect_add_distrib] at step
  rw [widthLoss,← sub_sub,sub_le_iff_le_add]
  refine (compact_success a seed A slack m n N d L budget room).trans (step.trans (add_le_add le_rfl ?_))
  exact (fresh_exhaustion a seed A slack m n N d L B).trans
    (div_le_div_of_nonneg_right (fresh_cap a seed A slack m N d budget room J width) (by positivity))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
