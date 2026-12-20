import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnTrial

/-! # Total reached pair-program calls across both stopped searches -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open FinalResponse
attribute [local irreducible] candidate Good certificate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)
local notation "V" => visited a seed A slack m
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m

noncomputable def extraPrice (price : Sample slack m → ℕ) :=
  𝔼 i, atReturn S (fun k j => returnPrice a seed A slack m n k j price) i

noncomputable def jointPrice (price : Sample slack m → ℕ) :=
  (𝔼 i, (price i:ℝ)) + extraPrice a seed A slack m n price

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem joint_price (price : Sample slack m → ℕ) :
    jointPrice a seed A slack m n price ≤ ((N:ℝ)+1) * 𝔼 i, (price i:ℝ) := by
  rw [add_mul,one_mul,add_comm]
  apply add_le_add le_rfl
  refine le_trans ?_ (search_price V S (route_cover a seed A slack m) N
    (fun i => visit_limit a seed A N budget i.1) price n)
  apply expect_le_expect
  intro i _
  unfold atReturn
  cases S i with
  | none => exact le_rfl
  | some k => exact return_price a seed A slack m n k i price

theorem reached_programs :
    jointPrice a seed A slack m n (fun _ => 1) ≤ (N:ℝ)+1 := by
  simpa only [Nat.cast_one,Fintype.expect_const,mul_one] using
    joint_price a seed A slack m n N budget (fun _ => 1)

theorem reached_calls (room : N < Q^5) :
    jointPrice a seed A slack m n (pairCalls a seed A slack m) ≤
      ((N:ℝ)+1) * replayCalls N m slack :=
  (joint_price a seed A slack m n N budget _).trans
    (mul_le_mul_of_nonneg_left (mean_calls a seed A slack m N budget room) (by positivity))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
