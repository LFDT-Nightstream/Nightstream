import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessBudget

/-! # One producer family sampled over the public setup seed and private prover bits -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPermutation CheckpointBlockExposure
open SeededRecursiveUpdate (Seed)

abbrev Family (b : ℕ) := ∀ z : Seed, Word b → Σ a : Application, Producer a (List.ofFn z)

variable {b : ℕ} (F : Family b) (slack m n N k cap : ℕ)

def Guarded (N : ℕ) : Prop :=
  ∀ z t, MixedBound (CheckpointPermutation.guard (F z t).1 (List.ofFn z)
    (CheckpointBlockExposure.verified (F z t).1 (List.ofFn z) (F z t).2)) N

noncomputable def average (score : ∀ a seed, Producer a seed → ℝ) :=
  𝔼 z, 𝔼 t, score (F z t).1 (List.ofFn z) (F z t).2

noncomputable def seedWitness := average F fun a s A => witnessMass a s A slack m n N k cap
noncomputable def seedKernel := average F fun a s A => kernelMass a s A slack m n N k cap
noncomputable def seedDigest := average F fun a s A => digestMass a s A slack m n N k cap
noncomputable def seedMiss := average F fun a s A => tapeMiss a s A slack m n N k cap

theorem seed_partition :
    average F acceptedMass = seedWitness F slack m n N k cap +
      (seedMiss F slack m n N k cap + seedKernel F slack m n N k cap + seedDigest F slack m n N k cap) := by
  unfold seedWitness seedKernel seedDigest seedMiss average
  simp only [← expect_add_distrib]
  exact expect_congr rfl fun z _ => expect_congr rfl fun t _ =>
    partition (F z t).1 (List.ofFn z) (F z t).2 slack m n N k cap

theorem seed_limit {loss : ℝ}
    (miss : seedMiss F slack m n N k cap ≤ loss) {ε δ : ℝ}
    (kernel : seedKernel F slack m n N k cap ≤ ε) (digest : seedDigest F slack m n N k cap ≤ δ) :
    average F acceptedMass - (loss + ε + δ) ≤ seedWitness F slack m n N k cap := by
  rw [sub_le_iff_le_add,seed_partition F slack m n N k cap]
  exact add_le_add le_rfl (add_le_add (add_le_add miss kernel) digest)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
