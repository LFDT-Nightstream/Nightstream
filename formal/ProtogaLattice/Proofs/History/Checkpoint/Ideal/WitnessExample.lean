import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessSeed

/-! # Seed-averaged guarantees for a producer with fixed acceptance probability -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
variable {b : ℕ} (F : Family b)
attribute [local irreducible] tapeMiss seedWitness seedKernel seedDigest seedMiss average
set_option maxRecDepth 4096

theorem short_miss (budget : Guarded F (2^20)) :
    seedMiss F 16 (2^32) (2^32) (2^20) 4 (2^83) ≤ 3/(2000:ℝ) := by
  unfold seedMiss average
  exact expect_le univ_nonempty fun z _ => expect_le univ_nonempty fun t _ =>
    (short_tape_example (F z t).1 (List.ofFn z) (F z t).2 (budget z t)).le

theorem long_miss (budget : Guarded F (2^20)) :
    seedMiss F 16 (2^142) (2^142) (2^20) 4 (2^178) ≤ 1/(2:ℝ)^100 := by
  unfold seedMiss average
  exact expect_le univ_nonempty fun z _ => expect_le univ_nonempty fun t _ =>
    (tape_example (F z t).1 (List.ofFn z) (F z t).2 (budget z t)).le

private theorem balance {x w y z : ℝ} (half : 1/2 ≤ x) (bound : x - (3/2000 + y + z) ≤ w) :
    997/2000 - y - z ≤ w := by linarith

theorem short_witness (budget : Guarded F (2^20)) (accept : 1/2 ≤ average F acceptedMass)
    {ε δ : ℝ} (kernel : seedKernel F 16 (2^32) (2^32) (2^20) 4 (2^83) ≤ ε)
    (digest : seedDigest F 16 (2^32) (2^32) (2^20) 4 (2^83) ≤ δ) :
    997/2000 - ε - δ ≤ seedWitness F 16 (2^32) (2^32) (2^20) 4 (2^83) :=
  balance accept (seed_limit F 16 (2^32) (2^32) (2^20) 4 (2^83) (short_miss F budget) kernel digest)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
