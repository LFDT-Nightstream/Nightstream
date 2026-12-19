import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCap
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaFixed

/-! # Query thresholds and the frozen-row obstruction under complete resampling -/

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
attribute [local irreducible] retained result joinForks

theorem fixed_empty (r : CheckpointBlockChosen.Row a seed) (fixed : CheckpointFixedRow.Returns a seed A r)
    (hit : P i = some k) (t : T k) :
    run a seed A slack m n k i t = none := by
  rw [run_eq a seed A slack m n k i t hit]
  cases (S k t).1 with
  | none => rfl
  | some j =>
    simp only [Option.bind_some]
    cases one : R i with
    | none => rfl
    | some u =>
      cases two : R j.val with
      | none => rfl
      | some v => exact Lazy.Recursive.Private.fixed_join r fixed slack m i j.val u v one two

theorem charge_floor (L : ℕ) (cap : L ≤ 2^146) :
    (1:ℝ)/2^100 < charge (2^20) slack m n L := by
  have miss : 0 ≤ replayLoss (2^20) m slack := by
    unfold replayLoss CheckpointBlockChosen.capacityLoss
    have h := siteFee_nonneg (2^20) m slack
    positivity
  have first : predictionFee (2^20) ≤ loss (2^20) slack m n := by
    unfold loss
    exact le_add_of_nonneg_of_le (by positivity) (le_add_of_nonneg_left (by positivity))
  have work : (5:ℝ)*2^40 ≤ cost (2^20) slack := by
    norm_num [cost,replayCalls,replayDraws]
    linarith only [unit_le_inflation slack]
  have bill : (5:ℝ)*2^40 / (2^146+1) ≤ cost (2^20) slack / ((L:ℝ)+1) := by
    have high : (L:ℝ) ≤ 2^146 := by exact_mod_cast cap
    exact (div_le_div_of_nonneg_left (by positivity) (by positivity) (add_le_add high le_rfl)).trans
      (div_le_div_of_nonneg_right work (by positivity))
  exact lt_of_lt_of_le (by norm_num [predictionFee,frontFee,remainingFee,blockFee,ringFee,
    CheckpointInitialAverage.capLoss,Params.v1Modulus_eq]) (add_le_add first bill)

theorem profile :
    cost (2^20) 16 < 2^43 ∧
    2^18 * cost (2^20) 16 < ((2:ℝ)^20+1) * replayCalls (2^20) (2^142) 16 ∧
    charge (2^20) 16 (2^142) (2^142) (2^147) < 1/2^100 ∧
    (1:ℝ)/2^58 < cost (2^20) 16 / (2^100+1) := by
  norm_num [cost,charge,loss,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,
    remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,
    replayCalls,replayDraws,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
