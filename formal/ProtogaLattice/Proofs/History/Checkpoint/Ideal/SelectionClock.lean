import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionSampler
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmClock

/-! # One deadline for indexed gamma, shared row sampling and final confirmation -/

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

open CheckpointGamma (E)
open Restoration (confirmLimit confirmClock reservedGamma gammaLimit gammaTicks pay)
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h : ℕ)
variable (p : World) (w : Word (randomWidth B s h))

def confirmationReserve (N : ℕ) := confirmLimit N + 5388*N

def selectionLimit (N n L B s h : ℕ) :=
  confirmationReserve N + (5389 * gammaLimit N s h + indexedLimit N n L B)

noncomputable def indexedConfirmed : ℕ → Option (Option (E × ReturnProof a seed)) :=
  pay (confirmationReserve N) fun left =>
    let parts := randomSplit B s h w
    reservedGamma a seed A p s h parts.1 (fun z balance =>
      match (indexedSampler a seed A slack m n N d L p B parts.2 balance).map (z.1,·) with
      | none => none
      | some (some g,some (some e)) => some <$> confirmClock a seed A g e p (confirmLimit N)
      | some _ => some none) left

local notation "parts" => randomSplit B s h w
local notation "run" => indexedConfirmed a seed A slack m n N d L B s h p w
local notation "old" => confirmedRun a seed A slack m n N d L B s h p w
local notation "cap" => confirmedLimit N n L B s h

noncomputable def selectionAllowance :=
  confirmationReserve N + (5389 * gammaTicks a seed A s h p (parts).1 + indexedLimit N n L B)

noncomputable def selectionMean (N n L B s : ℕ) : ℝ :=
  confirmationReserve N + (5389 * Restoration.gammaMean N s + indexedLimit N n L B)

attribute [local irreducible] indexedSampler compact confirmClock confirmLimit randomSplit Restoration.program
variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem confirmation_reserve :
    confirmLimit N + Restoration.indexWork a seed A p ≤ confirmationReserve N :=
  Nat.add_le_add_left (Restoration.index_budget a seed A p N budget) _

theorem selection_cutoff :
    ∃ used ≤ selectionAllowance a seed A n N L B s h p w, ∀ ticks, run ticks =
      if used ≤ ticks then old cap else none := by
  obtain ⟨u,limit,eq⟩ := indexed_cutoff a seed A slack m n N d L p budget B (parts).2
  refine ⟨_,Nat.add_le_add (le_refl (confirmationReserve N))
    (Nat.add_le_add (le_refl (5389 * gammaTicks a seed A s h p (parts).1)) limit),fun ticks => ?_⟩
  have base : confirmLimit N ≤ cap := Nat.le_add_right _ _
  rw [confirmedRun,pay,ite_eq_left base,
    random_exact a seed A slack m n N d L B s h budget p w _
      (by rw [confirmedLimit,Nat.add_sub_cancel_left])]
  rw [indexedConfirmed,pay]
  split
  · simp only [Restoration.reserved_clock,pay,eq]
    split_ifs <;> first | rfl | omega
  · rw [ite_eq_right (by omega)]

theorem selection_worst :
    selectionAllowance a seed A n N L B s h p w ≤ selectionLimit N n L B s h :=
  Nat.add_le_add le_rfl (Nat.add_le_add
    (Nat.mul_le_mul_left _ (Restoration.gamma_worst a seed A s h p (parts).1 N budget)) le_rfl)

theorem selection_mean (room : N < Params.v1Modulus^5) :
    (𝔼 q : World, 𝔼 v, (selectionAllowance a seed A n N L B s h q v : ℝ)) ≤ selectionMean N n L B s := by
  have split (q : World) :
      (𝔼 v, (selectionAllowance a seed A n N L B s h q v : ℝ)) =
        (confirmationReserve N : ℝ) +
          ((𝔼 t, (↑(5389 * gammaTicks a seed A s h q t) : ℝ)) + indexedLimit N n L B) := by
    unfold selectionAllowance
    rw [Fintype.expect_equiv (randomSplit B s h) _
      (fun z => (↑(confirmationReserve N + (5389 * gammaTicks a seed A s h q z.1 +
        indexedLimit N n L B)) : ℝ)) (fun _ => rfl),← univ_product_univ,expect_product]
    simp only [Fintype.expect_const,Nat.cast_add,expect_add_distrib]
  simp only [split,expect_add_distrib,Fintype.expect_const,selectionMean]
  exact add_le_add le_rfl (add_le_add (Restoration.reserve_mean a seed A s h N budget room) le_rfl)

theorem selection_exact (ticks : ℕ) (enough : selectionLimit N n L B s h ≤ ticks) :
    run ticks = old cap := by
  obtain ⟨used,limit,eq⟩ := selection_cutoff a seed A slack m n N d L B s h p w budget
  have bound := selection_worst a seed A n N L B s h p w budget
  exact (eq ticks).trans (ite_eq_left (limit.trans (bound.trans enough)))

omit budget in
theorem selection_limits :
    2^68 < selectionLimit (2^20) (2^32) (2^55) (2^64-144*2^32) 16 (2^32) ∧
    selectionLimit (2^20) (2^32) (2^55) (2^64-144*2^32) 16 (2^32) < 2^69 ∧
    2^168 < selectionLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136) ∧
    selectionLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136) < 2^169 := by
  decide +kernel

omit budget in
theorem selection_means :
    selectionMean (2^20) (2^32) (2^55) (2^64-144*2^32) 16 < 2^69 ∧
    selectionMean (2^20) (2^142) (2^147) (2^158+2^151) 16 < 2^162 := by
  norm_num [selectionMean,confirmationReserve,confirmLimit,Delivery.accWidth,
    AdaptiveChildStage.maxOpeningBits,Restoration.gammaMean,inflation,indexedLimit,bitReserve]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
