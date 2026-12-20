import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmObserver

/-! # Expected public query count and encoded log length across all seeded trials -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "width" => randomWidth B s h
local notation "observer" => watchConfirmed F slack m n N d L B s h
open Restoration (gammaMean gammaTicks)
open Rows.Sampler (randomSplit)
attribute [local irreducible] Finset.expect gammaTicks pairCalls watchConfirmed

noncomputable def calls :=
  𝔼 z, 𝔼 t, 𝔼 p : World, 𝔼 w, (((observer z t w).val.trace p).length:ℝ)

noncomputable def logLength :=
  𝔼 z, 𝔼 t, 𝔼 p : World, 𝔼 w, ((logBits ((observer z t w).val.trace p)).length:ℝ)

noncomputable def expectedCalls (N m slack s : ℕ) :=
  gammaMean N s + (N + replayCalls N m slack) + (N + (6 + (N:ℝ)))

theorem log_length : logLength F slack m n N d L B s h = 2048 * calls F slack m n N d L B s h := by
  unfold logLength calls
  simp only [log_size,Nat.cast_mul,Nat.cast_ofNat,← Finset.mul_expect]

variable (budget : Guarded F N) (room : N < Params.v1Modulus^5) (fits : (320+slack)*m ≤ B)
include budget room fits

theorem calls_bound : calls F slack m n N d L B s h ≤ expectedCalls N m slack s := by
  unfold calls
  refine expect_le univ_nonempty fun z _ => expect_le univ_nonempty fun t _ => ?_
  let a := (F z t).1
  let seed := List.ofFn z
  let A := (F z t).2
  have gamma := Restoration.gamma_mean a seed A s h N (budget z t) room
  have pair := mean_calls a seed A slack m N (budget z t) room
  rw [← univ_product_univ,expect_product] at pair
  unfold expectedCalls
  refine le_trans ?_ (add_le_add (add_le_add gamma (add_le_add le_rfl pair)) le_rfl)
  let C := (N:ℝ) + (6 + (N:ℝ))
  let cost := fun p : World => fun x : Restoration.GammaWords s h × Word B =>
    (gammaTicks a seed A s h p x.1:ℝ) + (N + (pairCalls a seed A slack m (p,firstCoins slack m x.2):ℝ)) + C
  refine le_trans (b := 𝔼 p : World, 𝔼 w : Word width, cost p (randomSplit B s h w)) ?_ ?_
  · refine expect_le_expect fun p _ => expect_le_expect fun w _ => ?_
    rw [watch_trace F slack m n N d L B s h budget]
    have price := Rows.Sampler.plan_queries a seed A slack m n N d L B s h w p (budget z t)
    dsimp only [cost,C]
    exact_mod_cast price.trans (Nat.add_le_add_right (Nat.add_le_add_left (min_le_right _ _) _) _)
  · have inner (p : World) : (𝔼 w : Word width, cost p (randomSplit B s h w)) =
        (𝔼 g, (gammaTicks a seed A s h p g:ℝ)) + (N + 𝔼 u, (pairCalls a seed A slack m (p,u):ℝ)) + C := by
      rw [Fintype.expect_equiv (randomSplit B s h) _ (cost p) (fun _ => rfl),← univ_product_univ,expect_product]
      simp only [cost,expect_add_distrib,Fintype.expect_const]
      rw [first_uniform slack m B fits (fun u => (pairCalls a seed A slack m (p,u):ℝ))]
    simp only [inner,expect_add_distrib,Fintype.expect_const,C,le_refl]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
