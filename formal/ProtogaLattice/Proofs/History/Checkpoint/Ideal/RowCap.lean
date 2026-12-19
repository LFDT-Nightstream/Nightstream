import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowLoss
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCost

/-! # Evidence delivered within a forward query allowance -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open HistoryFoldCollision
open Restoration (selection selection_run select_iff reading reading_run)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)
local notation "V" => visited a seed A slack m
local notation "R" => retained a seed A slack m
local notation "P" => pick a seed A slack m
local notation "T" => ReturnTape a seed A slack m n
local notation "S" => seek V P n
variable (k : VisitKey) (i : Sample slack m)
variable (L : ℕ)
local notation "bill" => calls a seed A slack m n
local notation "answer" => run a seed A slack m n
attribute [local irreducible] result pick run calls Finset.expect

noncomputable def within (t : T k) : Option (ReturnProof a seed) :=
  if bill k i t ≤ L then answer k i t else none

theorem delivered (t : T k) (hit : P i = some k) (e : ReturnProof a seed)
    (out : within a seed A slack m n k i L t = some e) :
    bill k i t ≤ L ∧ ∃ r, result A (environment a seed i.1) = some r ∧
      Proves (statement a seed r.1) e := by
  unfold within at out
  split at out
  next fits => exact ⟨fits,sound a seed A slack m n k i t hit e out⟩
  next => contradiction

noncomputable def success :=
  atReturn P (fun h j => 𝔼 t, indicator (within a seed A slack m n h j L t).isSome) i

private theorem allowance (t : T k) :
    (1:ℝ) ≤ indicator (within a seed A slack m n k i L t).isSome +
      indicator (answer k i t = none) + (bill k i t:ℝ)/((L:ℝ)+1) := by
  unfold within
  split
  · cases answer k i t <;> simp [indicator] <;> positivity
  next over =>
    have fee : (1:ℝ) ≤ (bill k i t:ℝ)/((L:ℝ)+1) := by
      rw [le_div_iff₀ (by positivity),one_mul]
      exact_mod_cast Nat.lt_of_not_ge over
    exact le_add_of_nonneg_of_le (by unfold indicator; split_ifs <;> norm_num) fee

theorem accounting :
    indicator (result A (environment a seed i.1)).isSome ≤
      success a seed A slack m n i L + failure a seed A slack m n i +
        meanCalls a seed A slack m n i / ((L:ℝ)+1) := by
  unfold success failure meanCalls atReturn
  cases hit : P i with
  | none =>
    simp only [Option.map_none,Option.getD_none,ite_true,add_zero,zero_add]
    exact le_add_of_nonneg_right (by positivity)
  | some h =>
    have live := active_pool V h i (cover a seed A slack m i h hit)
    obtain ⟨r,yes,_⟩ := (selected_row a seed A slack m h i).mp hit
    simp only [Option.map_some,Option.getD_some,reduceCtorEq,ite_false,zero_add,yes,Option.isSome_some]
    rw [div_eq_mul_inv,Finset.expect_mul,← expect_add_distrib,← expect_add_distrib]
    refine le_expect univ_nonempty fun t _ => ?_
    rw [← div_eq_mul_inv]
    simpa only [indicator,ite_true] using allowance a seed A slack m n h i L t

noncomputable def charge (N slack m n L : ℕ) := loss N slack m n + cost N slack / ((L:ℝ)+1)

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem success_with_cost (C : ℝ) (work : (𝔼 j, meanCalls a seed A slack m n j) ≤ C) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - (loss N slack m n + C / ((L:ℝ)+1)) ≤
      𝔼 j, success a seed A slack m n j L := by
  have bound := expect_le_expect (s := univ) fun j _ => accounting a seed A slack m n j L
  simp_rw [div_eq_mul_inv] at bound
  rw [expect_add_distrib,expect_add_distrib,← Finset.expect_mul,← div_eq_mul_inv] at bound
  rw [sub_le_iff_le_add,← add_assoc]
  refine le_trans ?_ (add_le_add (add_le_add le_rfl (failure_bound a seed A slack m n N budget room))
    (div_le_div_of_nonneg_right work (by positivity)))
  refine le_trans (le_of_eq ?_) bound
  rw [← univ_product_univ,expect_product]
  simp only [Fintype.expect_const]

theorem success_bound :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - charge N slack m n L ≤
      𝔼 j, success a seed A slack m n j L :=
  success_with_cost a seed A slack m n L N budget room _ (expected a seed A slack m n N budget room)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
