import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicEvidence

/-! # Combined public and private probability budgets on both tape profiles -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 4096
variable {b : ℕ} (F : Family b)

noncomputable def feeCeiling (m cap : ℕ) :=
  returnBound (2^20) m m 16 + 1/(2:ℝ)^154 +
    workBound (2^20) m 16 (bitPrice 16 4) / ((cap:ℝ)+1) + 1/(2:ℝ)^174

theorem margins :
    feeCeiling (2^32) (2^83) < 3/2000 ∧ feeCeiling (2^142) (2^178) < 1/2^100 := by
  norm_num [feeCeiling,returnBound,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,Params.v1Modulus_eq,
    workBound,bitPrice,replayCalls,replayDraws]

attribute [local irreducible] seedMiss publicLoss queryMean acceptedMass simMass average
  returnBound samplingFee replayCalls workBound

theorem total_price (budget : ProducerBound F 978961) (m cap : ℕ)
    (size : m ≤ 2^142) (mean : queryMean F 16 m (2^20) cap < 2^42) :
    seedMiss F 16 m m (2^20) 4 cap + publicLoss F 16 m (2^20) cap 4 ≤ feeCeiling m cap := by
  refine (both_fees F 16 m m (2^20) 4 cap 4 (guarded F budget) (by decide +kernel)).trans ?_
  exact add_le_add (add_le_add (add_le_add le_rfl
    ((sampling_mono _ _ _ size).trans sampling_margin.le)) le_rfl) (public_margin F m cap size mean)

theorem short_evidence (budget : ProducerBound F 978961) :
    average F acceptedMass ≤ simMass F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 hasPair +
      simMass F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 hasKernel +
      simMass F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 hasDigest + 3/2000 :=
  (simulated_evidence F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 (guarded F budget)).trans
    (add_le_add le_rfl ((total_price F budget _ _ (by decide +kernel) (short_price F budget).1).trans margins.1.le))

theorem long_evidence (budget : ProducerBound F 978961) :
    average F acceptedMass ≤ simMass F 16 (2^142) (2^142) (2^20) 4 (2^178) 4 hasPair +
      simMass F 16 (2^142) (2^142) (2^20) 4 (2^178) 4 hasKernel +
      simMass F 16 (2^142) (2^142) (2^20) 4 (2^178) 4 hasDigest + 1/2^100 :=
  (simulated_evidence F 16 (2^142) (2^142) (2^20) 4 (2^178) 4 (guarded F budget)).trans
    (add_le_add le_rfl ((total_price F budget _ _ le_rfl (long_price F budget).1).trans margins.2.le))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
