import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionClock
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmMass

/-! # Bound the probability of a changed return using only the variable gamma charge -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointFullOutput (blockCodec)
open CheckpointNestedBlock (Coin)
open CheckpointPermutation (Block)
open Lazy
open Lazy.Clock (Reader Agrees debit bitReserve)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open Restoration (gammaMean)
open Delivery (Opens witnesses)

def samplerReserve (N n L B : ℕ) := confirmationReserve N + indexedLimit N n L B

noncomputable def timeoutLoss (N s U : ℕ) : ℝ := 5389 * gammaMean N s / U

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h ticks : ℕ)
local notation "cap" => confirmedLimit N n L B s h
local notation "old" => confirmedRun a seed A slack m n N d L B s h
local notation "newRun" => indexedConfirmed a seed A slack m n N d L B s h
local notation "price" => selectionAllowance a seed A n N L B s h
local notation "fixed" => samplerReserve N n L B

noncomputable def indexedRate (event : Event a seed) :=
  𝔼 p : World, 𝔼 w, indicator
    (event (result A (environment a seed p)) (((newRun p w ticks).join).map Prod.snd))

attribute [local irreducible] confirmedRun indexedConfirmed result Finset.expect
variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem indexed_rate (enough : selectionLimit N n L B s h ≤ ticks) (event : Event a seed) :
    indexedRate a seed A slack m n N d L B s h ticks event =
      confirmedRate a seed A slack m n N d L B s h cap event := by
  simp only [indexedRate,confirmedRate,fun p w => selection_exact a seed A slack m n N d L B s h p w
    budget ticks enough]

variable (U : ℕ) (pos : 0 < U) (enough : samplerReserve N n L B + U ≤ ticks)
include pos enough

theorem selection_point (p : World) (w : Word (randomWidth B s h)) :
    indicator (newRun p w ticks ≠ old p w cap) ≤ ((price p w : ℝ) - fixed) / U := by
  have lower : fixed ≤ price p w := Nat.add_le_add le_rfl (Nat.le_add_left _ _)
  have positive : (0:ℝ) < U := by exact_mod_cast pos
  rw [indicator]
  split
  · next different =>
      obtain ⟨u,le,eq⟩ := selection_cutoff a seed A slack m n N d L B s h p w budget
      have late : ticks < u := lt_of_not_ge fun ok => different ((eq ticks).trans (ite_eq_left ok))
      rw [le_div_iff₀ positive,one_mul,le_sub_iff_add_le]
      exact_mod_cast (show U + fixed ≤ price p w by omega)
  · exact div_nonneg (sub_nonneg.mpr (by exact_mod_cast lower)) positive.le

theorem selection_timeout (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, 𝔼 w, indicator (newRun p w ticks ≠ old p w cap)) ≤ timeoutLoss N s U := by
  refine le_trans (expect_le_expect fun p _ => expect_le_expect fun w _ =>
    selection_point a seed A slack m n N d L B s h ticks budget U pos enough p w) ?_
  simp only [div_eq_mul_inv,← Finset.expect_mul,expect_sub_distrib,Fintype.expect_const,timeoutLoss]
  refine mul_le_mul_of_nonneg_right ?_ (by positivity)
  have mean := selection_mean a seed A n N L B s h budget room
  rw [selectionMean] at mean
  rw [samplerReserve,Nat.cast_add]
  linarith only [mean]

theorem selection_loss (room : N < Params.v1Modulus^5) (event : Event a seed) :
    confirmedRate a seed A slack m n N d L B s h cap event - timeoutLoss N s U ≤
      indexedRate a seed A slack m n N d L B s h ticks event := by
  rw [sub_le_iff_le_add]
  refine le_trans ?_ (add_le_add le_rfl (selection_timeout a seed A slack m n N d L B s h ticks
    budget U pos enough room))
  rw [confirmedRate,indexedRate,← expect_add_distrib]
  refine expect_le_expect fun p _ => ?_
  rw [← expect_add_distrib]
  refine expect_le_expect fun w _ => ?_
  by_cases eq : newRun p w ticks = old p w cap
  · simp only [eq,indicator,ne_eq,not_true_eq_false,ite_false,add_zero,le_refl]
  · simp only [indicator,ite_eq_left eq]
    split_ifs <;> norm_num

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
