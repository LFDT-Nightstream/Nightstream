import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SiteCalls
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.FreshMean

/-! # Joint query and bit cutoffs from initial visits and final retries -/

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

noncomputable def siteBits (J N m slack d : ℕ) (R : ℝ) :=
  pricedMean J N slack d (inflation slack * R + m * CheckpointBlockChosen.capacityLoss N)
    (siteReads N slack R)

noncomputable def siteLoss (J N slack m n d L B : ℕ) (R : ℝ) :=
  let C := siteQueries J N slack R
  loss N slack m n + C / ((L:ℝ)+1) + fee N m d * C + siteBits J N m slack d R / ((B:ℝ)+1)

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5) (R : ℝ)
  (draws : (𝔼 p : World, (CheckpointBlockChosen.selected a seed A p m).2) ≤ R)
  (J : ℕ) (width : ∀ j, (supported (visited a seed A slack m) (pick a seed A slack m) j).card ≤ J)
include budget room draws width

theorem site_bits : freshMean a seed A slack m d ≤ siteBits J N m slack d R := by
  have count : (𝔼 j, (drawsUsed j:ℝ)) ≤
      inflation slack * R + m * CheckpointBlockChosen.capacityLoss N := by
    rw [← univ_product_univ,expect_product]
    unfold pairDraws
    refine le_trans (expect_le_expect fun p _ => selected_draws a seed A slack m p) ?_
    simp only [expect_add_distrib,← Finset.mul_expect]
    exact add_le_add (mul_le_mul_of_nonneg_left draws (zero_le_one.trans (unit_le_inflation _)))
      (mul_le_mul_of_nonneg_left (escape_rate a seed A N budget room) (Nat.cast_nonneg m))
  apply mean_from_prices a seed A slack m N d budget J _ _ count
    (site_read_mean a seed A slack m N budget R draws) (fun j => ∑ h ∈ supported V P j, price h j)
  rw [Finset.mul_expect,← expect_add_distrib]
  exact expect_le_expect fun j _ => support_bound V P price (fun x => front x) back j J
    (width j) (Nat.cast_nonneg _) (replayPrice_nonneg a seed A slack m d j)
    (fun h => trial_le a seed A slack m d h j)

theorem site_success (L B : ℕ) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - siteLoss J N slack m n d L B R ≤
      𝔼 p : World, 𝔼 b, indicator (compact a seed A slack m n N d L p B b).join.isSome := by
  have step := expect_le_expect (s := univ) fun p _ =>
    report_change a seed A slack m n N d L B p (fun z => z.isSome) (by simp)
  rw [expect_add_distrib,compact_mean a seed A slack m n N d L (fun _ x => indicator x.isSome)] at step
  simp only [siteLoss]
  rw [← sub_sub,sub_le_iff_le_add]
  have cap := site_queries a seed A slack m n N budget R draws J width
  refine (success_with_cost a seed A slack m n N d L budget room _ cap).trans
    (step.trans (add_le_add le_rfl ?_))
  exact (fresh_exhaustion a seed A slack m n N d L B).trans
    (div_le_div_of_nonneg_right (site_bits a seed A slack m N d budget room R draws J width) (by positivity))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
