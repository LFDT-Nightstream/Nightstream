import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmQueries

/-! # Bit, query and loss checks at the two seeded confirmation profiles -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open CheckpointPairFuel (limit)
open Restoration (finiteLoss drawFee entryLoss gammaMean)
open Lazy.Delivery.Confirmed (expectedCalls)

set_option exponentiation.threshold 1024 in
theorem packet_margin :
    3/2000 < limitedLoss (2^20) 16 (2^32) (2^32) 1 (2^55) (2^64-144*2^32) +
      finiteLoss (2^20) 16 (2^32) ∧
    limitedLoss (2^20) 16 (2^32) (2^32) 2 (2^55) (2^64-144*2^32) +
      finiteLoss (2^20) 16 (2^32) < 3/2000 := by
  norm_num [limitedLoss,bitLoss,bitMean,widthMean,pricedMean,total,finiteLoss,entryLoss,drawFee,
    fee,Lazy.gap,fuel,limit,charge,cost,loss,replayLoss,siteFee,inflation,replayAtom,predictionFee,
    frontFee,remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,
    CheckpointInitialAverage.capLoss,replayCalls,replayDraws,Params.v1Modulus_eq]

theorem observed_limits :
    randomWidth (2^64-144*2^32) 16 (2^32) = 2^64 ∧
    confirmedLimit (2^20) (2^32) (2^55) (2^64-144*2^32) 16 (2^32) < 2^68 ∧
    forwardLimit (2^20) (2^55) 16 (2^32) < 2^56 ∧
    256 + randomWidth (2^64-144*2^32) 16 (2^32) + 2048*forwardLimit (2^20) (2^55) 16 (2^32) < 2^67 ∧
    forwardLimit (2^20) (2^147) 16 (2^136) < 2^157 ∧
    256 + randomWidth (2^158+2^151) 16 (2^136) + 2048*forwardLimit (2^20) (2^147) 16 (2^136) < 2^168 := by
  decide +kernel

theorem observed_means :
    expectedCalls (2^20) (2^32) 16 16 < 2^42 ∧
      expectedCalls (2^20) (2^142) 16 16 < 2^42 := by
  norm_num [expectedCalls,gammaMean,replayCalls,replayDraws,inflation,
    CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
