import ProtogaLattice.Proofs.History.Checkpoint.Ideal.JointOutput
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PairGame

/-! # From a joint machine on uniform bits to an extractor with a checked output game -/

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
open PhysicalBitProgram

theorem pair_output (e : CheckedEntry) :
    pairWin e (pairBits (entryOf e)) ↔ Opens e.2.2.1 (witnesses e.2.2.2) := by
  simp only [pairWin,pair_decodes,Opens,ValidPair,entryOf]

variable {b : ℕ} (F : Family b) (slack m n N k cap h : ℕ)
local notation "L" => limit N m
local notation "T" => FiniteTrial b cap (limit N m) h
local notation "play" => finiteRun F slack m n N k cap h
local notation "outcome" => returned F slack m n N k cap h
local notation "mass" => simMass F slack m n N k cap h
local notation "game" => pairChance F slack m n N k cap h

theorem finite_pair : mass hasPair = game (pairBits ∘ outcome) := by
  unfold pairChance
  rw [← uniform_trial]
  unfold simMass finiteMean
  refine expect_congr rfl fun z _ => expect_congr rfl fun t _ =>
    expect_congr rfl fun u _ => expect_congr rfl fun r _ => ?_
  change score hasPair (play (z,t,u,r)) = _
  simp only [winsTrial,Function.comp_apply,returned]
  cases eq : play (z,t,u,r) with
  | none => simp [score,indicator]
  | some e =>
    simp only [Option.some.injEq,exists_eq_left',Option.map_some,Option.getD_some]
    exact congrArg indicator (propext (pair_output e).symm)

noncomputable def reportCost (p : Charge) := jointProfile p Expr.input.fst
noncomputable def pairCost (p : Charge) := jointProfile p Expr.input.snd
variable {p : Charge} {ε δ loss : ℝ}
attribute [local irreducible] returned pairBits jointOutput pairChance readerProfile
  kernelChance digestChance average simMass

theorem extract_pair (budget : Guarded F N)
    (evidence : average F acceptedMass ≤ mass hasPair + mass hasKernel + mass hasDigest + loss)
    (machine : ObservedMachine (τ := T) p rawTrial (jointOutput ∘ outcome))
    (sis : BitBound (readerProfile (reportCost p) kernelReader)
      (kernelChance (b := b) (cap := cap) (J := L) (h := h)) ε)
    (hash : BitBound (readerProfile (reportCost p) digestReader) (digestChance F slack m n N k cap h) δ) :
    ∃ out : T → List Bool, Nonempty (ObservedMachine (pairCost p) rawTrial out) ∧
      idealAcceptance F - loss - ε - δ ≤ game out := by
  obtain ⟨reports⟩ := project_report machine
  rw [← report_program F slack m n N k cap h] at reports
  obtain ⟨one,two⟩ := bit_reports F slack m n N k cap h budget reports sis hash
  refine ⟨_,project_pair machine,?_⟩
  rw [← finite_pair,ideal_acceptance]
  linarith only [evidence,one,two]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
