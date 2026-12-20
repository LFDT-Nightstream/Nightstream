import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBound
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowProfile

/-! # Finite packet thresholds and the constant-row control -/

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
theorem frozen (r : CheckpointBlockChosen.Row a seed) (fixed : CheckpointFixedRow.Returns a seed A r)
    (L : ℕ) (u : Retry.Tape coins n) :
    (program a seed A slack m n N d L i.2 u).run i.1 = none := by
  cases out : (program a seed A slack m n N d L i.2 u).run i.1 with
  | none => rfl
  | some e =>
    obtain ⟨h,hit,t,eq⟩ := lift_report a seed A slack m n N d i L u e out
    simp [within,fixed_empty a seed A slack m n h i r fixed hit t] at eq

set_option exponentiation.threshold 1024 in
theorem profile :
    fee (2^20) (2^142) 3 * cost (2^20) 16 < 1/2^120 ∧
    total (2^20) 16 (2^142) (2^142) 3 (2^147) < 1/2^100 ∧
    (1:ℝ)/2^66 < fee (2^20) (2^142) 2 * cost (2^20) 16 ∧
    fee (2^20) (2^142) 4 * cost (2^20) 16 < 1/2^174 := by
  norm_num [total,fee,Lazy.gap,fuel,limit,charge,cost,loss,replayLoss,siteFee,inflation,replayAtom,
    predictionFee,frontFee,remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,
    CheckpointInitialAverage.capLoss,replayCalls,replayDraws,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
