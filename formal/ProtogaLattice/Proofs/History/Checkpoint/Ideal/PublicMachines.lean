import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicWitness

/-! # Charging reporters on uniform input bits without a supplied query transcript -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPairFuel (limit)
open SeededRecursiveUpdate (Seed)
variable {b : ℕ} (F : Family b) (slack m n N k cap h : ℕ)
local notation "obs" => watch F slack m N cap
local notation "L" => limit N m
local notation "extraBits" => publicWords (limit N m) h
local notation "stage" => checkedEntry F slack m n N k cap
local notation "replay" => replayBits F slack m n N k cap
local notation "T" => FiniteTrial b cap (limit N m) h
local notation "mass" => simMass F slack m n N k cap h
local notation "dg" => digestChance F slack m n N k cap h

def BitBound {b cap J h : ℕ} (p : Charge) (chance : (FiniteTrial b cap J h → List Bool) → ℝ) (loss : ℝ) :=
  ∀ out, Nonempty (ObservedMachine p rawTrial out) → chance out ≤ loss

attribute [local irreducible] reportProgram returned simMass digestChance kernelChance readerProfile average
variable {p : Charge} {ε δ : ℝ}

theorem bit_reports (budget : Guarded F N)
    (machine : ObservedMachine (τ := T) p rawTrial (reportProgram F slack m n N k cap h ∘ rawTrial))
    (sis : BitBound (readerProfile p kernelReader) (kernelChance (b := b) (cap := cap) (J := L) (h := h)) ε)
    (hash : BitBound (readerProfile p digestReader) dg δ) :
    mass hasKernel ≤ ε ∧ mass hasDigest ≤ δ := by
  rw [report_program] at machine
  rw [finite_kernel F slack m n N k cap h budget,finite_digest F slack m n N k cap h budget]
  exact ⟨sis _ (kernel_machine machine),hash _ (digest_machine machine)⟩

private theorem deduct {a w x y : ℝ} (ok : 1/2 ≤ a) (bound : a ≤ w + x + y + 3/2000)
    (one : x ≤ ε) (two : y ≤ δ) : 997/2000 - ε - δ ≤ w := by linarith

set_option maxRecDepth 4096
theorem bit_witness (budget : ProducerBound F 978961) (accept : 1/2 ≤ average F acceptedMass)
    (machine : ObservedMachine (τ := FiniteTrial b (2^83) (limit (2^20) (2^32)) 4) p rawTrial (reportProgram F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 ∘ rawTrial))
    (sis : BitBound (readerProfile p kernelReader)
      (kernelChance (b := b) (cap := 2^83) (J := limit (2^20) (2^32)) (h := 4)) ε)
    (hash : BitBound (readerProfile p digestReader) (digestChance F 16 (2^32) (2^32) (2^20) 4 (2^83) 4) δ) :
    997/2000 - ε - δ ≤ simMass F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 hasPair := by
  obtain ⟨one,two⟩ := bit_reports F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 (guarded F budget) machine sis hash
  exact deduct accept (short_evidence F budget) one two

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
