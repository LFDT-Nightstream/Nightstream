import ProtogaLattice.Proofs.History.Extraction.Physical.Hash
import ProtogaLattice.Proofs.History.Extraction.Physical.Msis

/-! # Clear-history recovery from budgeted opening, Poseidon2 and seeded Module-SIS bounds -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryRecovery

open Protocols.IVC PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage InitialHistoryRecord
open HistoryChainExperiment HistoryChainLoss CompactRecursiveChain
open KeyedAccumulatorBreak (keyedStateBranchCollision)

attribute [local instance] Circuit.fact_nonSquare_v1

theorem mass_three {α : Type} [Fintype α] (P A B C : α → Prop)
    (cover : ∀ t, P t → A t ∨ B t ∨ C t) : mass P ≤ mass A + mass B + mass C := by
  classical
  unfold mass
  rw [← add_div,← add_div,← Finset.sum_add_distrib,← Finset.sum_add_distrib]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Finset.sum_le_sum
  intro t _
  by_cases h : P t
  · rcases cover t h with a | b | c <;> simp_all <;> split_ifs <;> norm_num
  · split_ifs <;> norm_num at *

variable {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)

noncomputable def accumulatorMass :=
  mass (fun t => accepted n (claim (origin ch t)) ∧ PhysicalHistoryHash.ReachedAccumulator (ch.finalState.record t))

theorem evidence_loss (A : Run a) (setup : ∀ u, (claim u).1.seed = u.1)
    {p : MachineProfile} (m : TapeMachine p ch.finalState.enc raw (bits ∘ ch.finalState.record))
    (limit : ℕ) (fits : a 256 ≤ limit) (δstate δacc δsis : ℚ)
    (poseidon : BoundedSuccess keyedStateBranchCollision
      (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryHash.profile p) limit) δstate)
    (acc : accumulatorMass ch ≤ δacc)
    (sis : BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
      (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryMsis.vectorProfile p) limit) δsis) :
    mass (fun t => accepted n (claim (origin ch t)) ∧ PhysicalHistoryOutput.Evidence (ch.finalState.record t)) ≤
      δstate + δacc + δsis := by
  let keyed (t : ch.finalState.Tape) := keyedStateBranchCollision (List.ofFn (origin ch t).1)
    (PhysicalHistoryHash.output (ch.finalState.record t))
  obtain ⟨hashReader⟩ := PhysicalHistoryHash.producer m
  have state := PhysicalHistoryMsis.reporter_bound ch A _ hashReader limit fits _ δstate poseidon keyed (fun _ h => h)
  have msis := PhysicalHistoryMsis.seeded_loss ch A setup m limit fits δsis sis
  apply le_trans _ (add_le_add (add_le_add state acc) msis)
  apply mass_three
  intro t h
  obtain ⟨atRoot,r,done,reached,valid,other⟩ := h
  have root : statement (ch.finalState.record t) = claim (origin ch t) := final_statement ch t
  have atEnd := (congrArg (accepted n) root).mpr atRoot
  cases r with
  | history ws => exact False.elim other
  | broken v => exact Or.inr (Or.inr ⟨atRoot,v,done,reached,valid⟩)
  | collision x y =>
    rcases PhysicalHistoryHash.covered atEnd.2 done reached valid with hit | hit
    · have key := (congrArg (fun x : Input => x.1.seed) root).trans (setup _)
      change (ch.finalState.record t).1.seed = (origin ch t).1 at key
      left
      dsimp only [keyed]
      rw [← key]
      exact hit
    · exact Or.inr (Or.inl ⟨atRoot,hit⟩)

theorem recovery (A : Run a) (base : Wire) (setup : ∀ u, (claim u).1.seed = u.1)
    (decoded : ∀ u, decodedStatement (PhysicalHistoryOutput.wire base) (claim u) (attackOutput A u))
    {p : MachineProfile} (records : TapeMachine p ch.finalState.enc raw (bits ∘ ch.finalState.record))
    (limit : ℕ) (fits : a 256 ≤ limit) (δstate δacc δsis : ℚ)
    (poseidon : BoundedSuccess keyedStateBranchCollision
      (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryHash.profile p) limit) δstate)
    (acc : accumulatorMass ch ≤ δacc)
    (sis : BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
      (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryMsis.vectorProfile p) limit) δsis) :
    let E := PhysicalHistoryExtractor.run ch PhysicalHistoryOutput.output
    (PhysicalHistoryExtractor.profile ch (PhysicalHistoryOutput.profile p)).Admits (fun _ => privateWidth ch) E ∧
      advantage 32 (missingHistory (PhysicalHistoryOutput.wire base) n) A E ≤
        firstFailureSum ch (fun u => accepted n (claim u)) + (δstate + δacc + δsis) := by
  obtain ⟨adm,loss⟩ := PhysicalHistoryExtractor.reader ch A base setup decoded records
  exact ⟨adm, loss.trans (add_le_add_right (evidence_loss ch A setup records limit fits _ _ _ poseidon acc sis) _)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryRecovery
