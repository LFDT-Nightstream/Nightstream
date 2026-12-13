import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCoupling

/-! # Charge finite sampling only on reached scans and the selected final replay -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointPermutation (Block)
open CheckpointPairFuel (limit)
open CheckpointFullOutput (blockCodec)
open HistoryFoldCollision FinalResponse
open Restoration (selection reading)
open Lazy (Saved joinSaved)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "front" => scan a seed A slack m
local notation "back" => replay a seed A slack m
local notation "readAt" => read a seed A slack m
variable (k : VisitKey) (i : Sample slack m)
local notation "obs" => snapshot a seed A slack m k
local notation "coins" => Coins slack m N d
local notation "privateDraw" => draw a seed A slack m N d k
local notation "searchAt" => seek V P n k
local notation "T" => ReturnTape a seed A slack m n k
attribute [local irreducible] result Finset.expect program within
variable (L : ℕ)
local notation "driver" => program a seed A slack m n N d L

private theorem complement {X Y : Type} [Fintype X] [Nonempty X] (p : X → Option Y) :
    (𝔼 x, indicator (p x = none)) = 1 - 𝔼 x, indicator (p x).isSome := by
  rw [← Fintype.expect_const (ι := X) (1:ℝ),← expect_sub_distrib]
  refine expect_congr rfl fun x _ => ?_
  cases p x <;> simp [indicator]

theorem average_nonneg : 0 ≤ meanCalls a seed A slack m n i := by
  unfold meanCalls atReturn
  cases P i <;> simp only [Option.map_none,Option.getD_none,Option.map_some,Option.getD_some,
    reduceCtorEq,ite_false,ite_true,zero_add,add_zero]
  · exact Nat.cast_nonneg _
  · exact expect_nonneg fun _ _ => Nat.cast_nonneg _

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget

theorem transfer :
    success a seed A slack m n i L ≤
      (𝔼 t, indicator (((driver) i.2 t).run i.1).isSome) +
        fee N m d * meanCalls a seed A slack m n i := by
  have pos : 0 ≤ (𝔼 t, indicator (((driver) i.2 t).run i.1).isSome) +
      fee N m d * meanCalls a seed A slack m n i :=
    add_nonneg (expect_nonneg fun _ _ => by unfold indicator; split <;> norm_num)
      (mul_nonneg (fee_nonneg m N d) (average_nonneg a seed A slack m n i))
  unfold success atReturn
  cases hit : P i with
  | none => exact pos
  | some h =>
    have live := active_pool V h i (cover a seed A slack m i h hit)
    simp only [Option.map_some,Option.getD_some]
    by_cases fits : front i + back i ≤ L
    · have bound := finite_miss a seed A slack m n N d h i L hit fits budget
      rw [complement (fun t => ((driver) i.2 t).run i.1),
        complement (fun t => within a seed A slack m n h i L t)] at bound
      have price : (𝔼 t, (spent a seed A slack m n h t:ℝ)) ≤ meanCalls a seed A slack m n i := by
        simp only [meanCalls,atReturn,hit,Option.map_some,Option.getD_some,reduceCtorEq,ite_false,zero_add]
        refine expect_le_expect fun t _ => Nat.cast_le.mpr ?_
        rw [← charge_eq]
        omega
      refine le_trans ?_ (add_le_add le_rfl (mul_le_mul_of_nonneg_left price (fee_nonneg m N d)))
      linarith only [bound]
    · refine le_trans ?_ pos
      apply expect_le univ_nonempty
      intro t _
      have over : ¬ calls a seed A slack m n h i t ≤ L := by rw [← charge_eq]; omega
      simp [within,over,indicator]

noncomputable def total (N slack m n d L : ℕ) := charge N slack m n L + fee N m d * cost N slack

include room

theorem success_with_cost (C : ℝ) (work : (𝔼 j, meanCalls a seed A slack m n j) ≤ C) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      (loss N slack m n + C / ((L:ℝ)+1) + fee N m d * C) ≤
      𝔼 j : Sample slack m, 𝔼 t, indicator (((driver) j.2 t).run j.1).isSome := by
  have avg := expect_le_expect (s := univ) fun j _ => transfer a seed A slack m n N d j L budget
  rw [expect_add_distrib,← Finset.mul_expect] at avg
  rw [← sub_sub,sub_le_iff_le_add]
  exact (Rows.success_with_cost a seed A slack m n L N budget room C work).trans
    (avg.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left
      work (fee_nonneg m N d))))

theorem success_bound :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - total N slack m n d L ≤
      𝔼 j : Sample slack m, 𝔼 t, indicator (((driver) j.2 t).run j.1).isSome :=
  success_with_cost a seed A slack m n N d L budget room _ (expected a seed A slack m n N budget room)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
