import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionTimeout
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RandomProfile

/-! # The guarded long profile with a shorter gamma deadline -/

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
open CheckpointPairFuel (limit)
open Restoration (finiteLoss drawFee entryLoss gammaMean)

def longSlack (bits : ℕ) := 2^bits - samplerReserve (2^20) (2^142) (2^147) (2^158+2^151)

theorem long_reserve :
    0 < longSlack 165 ∧
    samplerReserve (2^20) (2^142) (2^147) (2^158+2^151) + longSlack 165 ≤ 2^165 := by
  decide +kernel

theorem long_timeout : timeoutLoss (2^20) 16 (longSlack 165) < 1/2^112 := by
  norm_num [longSlack,samplerReserve,confirmationReserve,Restoration.confirmLimit,Delivery.accWidth,
    AdaptiveChildStage.maxOpeningBits,indexedLimit,bitReserve,timeoutLoss,gammaMean,inflation]

set_option exponentiation.threshold 1024 in
theorem selection_guarded_loss :
    let base := limitedLoss (2^20) 16 (2^142) (2^142) 3 (2^147) (2^158+2^151) +
      finiteLoss (2^20) 16 (2^136)
    1/2^100 < base + timeoutLoss (2^20) 16 (2^160) ∧
    1/2^100 < base + timeoutLoss (2^20) 16 (longSlack 164) ∧
    base + timeoutLoss (2^20) 16 (longSlack 165) < 1/2^100 := by
  norm_num [longSlack,samplerReserve,confirmationReserve,Restoration.confirmLimit,Delivery.accWidth,
    AdaptiveChildStage.maxOpeningBits,indexedLimit,bitReserve,timeoutLoss,gammaMean,limitedLoss,bitLoss,bitMean,widthMean,pricedMean,total,finiteLoss,entryLoss,drawFee,
    fee,Lazy.gap,fuel,limit,charge,cost,loss,replayLoss,siteFee,inflation,replayAtom,predictionFee,
    frontFee,remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,
    CheckpointInitialAverage.capLoss,replayCalls,replayDraws,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
