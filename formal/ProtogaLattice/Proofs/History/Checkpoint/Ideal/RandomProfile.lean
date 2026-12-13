import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RandomMass

/-! # Combined bit and tick limits for guarded and fixed honest producers -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open CheckpointPairFuel (limit)
open Restoration (finiteLoss drawFee entryLoss gammaMean)

theorem random_limits :
    randomWidth (2^158+2^151) 16 (2^136) < 2^159 ∧
    randomLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136) < 2^161 ∧
    randomWidth 16575889408 16 (2^22) = 2^34 ∧
    randomLimit 135252 (2^30) (2^28) 16575889408 16 (2^22) = 944203010474 ∧
    randomWidth (2^132-144*2^121) 16 (2^121) = 2^132 ∧
    randomLimit 135252 (2^142) (2^124) (2^132-144*2^121) 16 (2^121) < 2^143 := by
  decide +kernel

set_option exponentiation.threshold 1024 in
theorem random_guarded_loss :
    limitedLoss (2^20) 16 (2^142) (2^142) 3 (2^147) (2^158+2^151) +
      finiteLoss (2^20) 16 (2^136) < 1/2^100 := by
  norm_num [limitedLoss,bitLoss,bitMean,widthMean,pricedMean,total,finiteLoss,entryLoss,drawFee,
    fee,Lazy.gap,fuel,limit,charge,cost,loss,replayLoss,siteFee,inflation,replayAtom,predictionFee,
    frontFee,remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,
    CheckpointInitialAverage.capLoss,replayCalls,replayDraws,Params.v1Modulus_eq]

set_option exponentiation.threshold 1024 in
theorem random_reference_loss :
    1/10 < siteLoss 1 135252 16 (2^25) (2^25) 1 (2^26) (2^34-144*2^24) 1 +
      finiteLoss 135252 16 (2^24) ∧
    siteLoss 1 135252 16 (2^30) (2^30) 1 (2^28) 16575889408 1 +
      finiteLoss 135252 16 (2^22) < 9/100 ∧
    siteLoss 1 135252 16 (2^142) (2^142) 3 (2^124) (2^132-144*2^121) 1 +
      finiteLoss 135252 16 (2^121) < 1/2^100 ∧
    gammaMean 135252 16 < 2^35 := by
  norm_num [siteLoss,siteQueries,siteBits,pricedMean,siteReads,finiteLoss,drawFee,entryLoss,
    gammaMean,fee,Lazy.gap,fuel,limit,loss,replayLoss,siteFee,inflation,replayAtom,
    predictionFee,frontFee,remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,
    CheckpointInitialAverage.capLoss,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
