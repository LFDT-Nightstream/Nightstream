import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnMeter

/-! # Expected price across the original execution and both stopped searches -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel
attribute [local irreducible] Good candidate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ) (r : Prices)
local notation "V" => visited a seed A slack m
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m
local notation "T" => Retry.Tape (Coins slack m N k) n
local notation "trial" => measuredDraw a seed A slack m N k r
local notation "rule" => select a seed A slack m
local notation "price" => allowance a seed A slack m r

theorem return_spent (key : VisitKey) (i : Sample slack m) (hit : S i = some key) :
    (𝔼 t : T, ((returnRun a seed A slack m n N k r key i t).2:ℝ)) ≤ searchPrice V S price n key i := by
  let live : Nonempty ↥(pool V key) := pool_live V (route_cover a seed A slack m i key hit)
  have bound := until_spent (trial key) (rule key i) _ (draw_value a seed A slack m N k r key)
    (returns V S key) (fun j => price j.val) n (draw_price a seed A slack m i key hit N k r)
    (draw_continue a seed A slack m i key hit N k)
  refine le_trans ?_ bound
  apply expect_le_expect
  intro t _
  unfold returnRun
  split
  · simp
  · exact le_rfl

theorem sample_spent (i : Sample slack m) :
    (𝔼 t : T, ((recover a seed A slack m n N k r i t).2:ℝ)) ≤
      (price i:ℝ) + atReturn S (searchPrice V S price n) i := by
  have first : (originalPrice a seed A slack m r i:ℝ) ≤ price i := by
    apply Nat.cast_le.mpr
    exact Nat.add_le_add_left (Nat.add_le_add_right (Nat.mul_le_mul_right _ (Nat.le_add_right ..)) _) _
  unfold recover atReturn
  dsimp only
  cases hit : S i with
  | none => simpa only [Fintype.expect_const,Option.map_none,Option.getD_none,add_zero] using first
  | some key =>
    simp only [Nat.cast_add,expect_add_distrib,Fintype.expect_const,Option.map_some,Option.getD_some]
    exact add_le_add first (return_spent a seed A slack m n N k r key i hit)

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem spent_le :
    spent a seed A slack m n N k r ≤ ((N:ℝ)+1) * 𝔼 i, (price i:ℝ) := by
  apply le_trans (expect_le_expect fun i _ => sample_spent a seed A slack m n N k r i)
  rw [expect_add_distrib,add_mul,one_mul,add_comm]
  exact add_le_add (search_price V S (route_cover a seed A slack m) N
    (fun i => visit_limit a seed A N budget i.1) price n) le_rfl

noncomputable def workBound (N m slack : ℕ) (r : Prices) : ℝ :=
  ((N:ℝ)+1) * (r.start + (((r.query+r.packet:ℕ):ℝ) * replayCalls N m slack +
    r.retry * replayDraws N m slack))

theorem spent_bound (room : N < Q^5) :
    spent a seed A slack m n N k r ≤ workBound N m slack r := by
  have count : (𝔼 i, (pairDraws a seed A slack m i:ℝ)) ≤ replayDraws N m slack := by
    rw [← univ_product_univ,expect_product]
    exact mean_draws a seed A slack m N budget room
  refine (spent_le a seed A slack m n N k r budget).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
  simp only [allowance,Nat.cast_add,Nat.cast_mul,expect_add_distrib,Fintype.expect_const,← Finset.mul_expect]
  exact add_le_add le_rfl (add_le_add
    (mul_le_mul_of_nonneg_left (mean_calls a seed A slack m N budget room) (by positivity))
    (mul_le_mul_of_nonneg_left count (Nat.cast_nonneg _)))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
