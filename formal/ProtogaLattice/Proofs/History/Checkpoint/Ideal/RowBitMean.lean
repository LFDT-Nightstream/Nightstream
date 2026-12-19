import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitStart

/-! # Mean bit bound independent of the private attempt limit -/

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
attribute [local irreducible] Finset.expect pairDraws requests

noncomputable def pricedMean (J N slack d : ℕ) (D R : ℝ) : ℝ :=
  ((320+slack:ℕ):ℝ) * D +
    (J * (((1024*d:ℕ):ℝ)*N) +
    (((1024*d:ℕ):ℝ) * R + ((320+slack:ℕ):ℝ) * D))

noncomputable def widthMean (J N m slack d : ℕ) : ℝ :=
  pricedMean J N slack d (replayDraws N m slack) (replayCalls N 0 slack)

noncomputable def bitMean (N m slack d : ℕ) : ℝ := widthMean N N m slack d

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5)

include budget in
theorem mean_from_prices (J : ℕ) (D R : ℝ)
    (count : (𝔼 j, (drawsUsed j:ℝ)) ≤ D) (read : (𝔼 j, (replay a seed A slack m j:ℝ)) ≤ R)
    (fee : Sample slack m → ℝ)
    (cap : (𝔼 j, fee j) ≤ J * (𝔼 j, (front j:ℝ)) + 𝔼 j, back j) :
    (𝔼 j, (((u:ℕ):ℝ) * drawsUsed j + fee j)) ≤ pricedMean J N slack d D R := by
  have startBound : (𝔼 j, (front j:ℝ)) ≤ ((v:ℕ):ℝ)*N := by
    refine expect_le univ_nonempty fun j _ => ?_
    unfold scanPrice
    rw [Nat.cast_mul]
    exact mul_le_mul_of_nonneg_left (Nat.cast_le.mpr (scan_bound a seed A slack m j N budget))
      (Nat.cast_nonneg _)
  have endBound : (𝔼 j, back j) ≤ ((v:ℕ):ℝ)*R + ((u:ℕ):ℝ)*D := by
    simp only [replayPrice,expect_add_distrib,← Finset.mul_expect]
    exact add_le_add (mul_le_mul_of_nonneg_left read
      (Nat.cast_nonneg _)) (mul_le_mul_of_nonneg_left count (Nat.cast_nonneg _))
  rw [expect_add_distrib,← Finset.mul_expect,pricedMean]
  exact add_le_add (mul_le_mul_of_nonneg_left count (Nat.cast_nonneg _))
    (cap.trans (add_le_add (mul_le_mul_of_nonneg_left startBound (Nat.cast_nonneg J)) endBound))

include budget room

theorem mean_cap (J : ℕ) (fee : Sample slack m → ℝ)
    (cap : (𝔼 j, fee j) ≤ J * (𝔼 j, (front j:ℝ)) + 𝔼 j, back j) :
    (𝔼 j, (((u:ℕ):ℝ) * drawsUsed j + fee j)) ≤ widthMean J N m slack d := by
  have count : (𝔼 j, (drawsUsed j:ℝ)) ≤ replayDraws N m slack := by
    rw [← univ_product_univ,expect_product]
    unfold pairDraws
    exact mean_draws a seed A slack m N budget room
  exact mean_from_prices a seed A slack m N d budget J _ _ count
    (replay_mean a seed A slack m N budget room) fee cap

theorem public_mean_bound :
    (𝔼 j, publicPrice a seed A slack m n d j) ≤ bitMean N m slack d := by
  exact mean_cap a seed A slack m N d budget room N (atReturn P (bill n))
    (bill_mean V P front back (cover a seed A slack m) N (fun j => visit_limit a seed A N budget j.1)
      (replayPrice_nonneg a seed A slack m d) n)

theorem requests_mean (L : ℕ) :
    (𝔼 p : World, (requests a seed A slack m n N d L p).mean u v) ≤ bitMean N m slack d := by
  have bound := public_mean_bound a seed A slack m n N d budget room
  rw [← univ_product_univ,expect_product] at bound
  exact (expect_le_expect fun p _ => start_mean a seed A slack m n N d L p).trans bound

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
