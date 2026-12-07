import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupKernel
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Stages
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Stage.Profile

/-!
# Explicit evidence-branch budgets for the v1 extraction games

HyperNova Definitions 7 and 29, DR-018 A1–A4. The extractor may output a Module-SIS
solution. Fixed-setup A1 chooses its extractor after the key is fixed. The adaptive
experiment chooses a single machine before the setup draw and charges the lookup table.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FoldEvidence

open Protocols.IVC

/-- A1 and A4 for the deployed fold. The extractor is chosen once for the prover, before setup.
It receives the prover's original random tape and must recover both openings or a valid break. -/
def adaptive_fold (wire : Wire) (attackCost extractCost : MachineProfile)
    (ε : ℚ) : Prop :=
  ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      advantage 32 (failed wire) A E ≤ ε

/-- Construct one budgeted history extractor and two budgeted adversaries that output collision
or Module-SIS evidence for the setup-dependent attack, with at most depth times ε residual loss. -/
def adaptive_evidence_reduction (depth : ℕ) (wire : Wire)
    (attack extract collide solve : MachineProfile) (ε : ℚ) : Prop :=
  EvidenceReduction depth wire attack extract collide solve ε

/-- Typed, fixed-setup A1 with the same executable admission and extractor bounds as closure.
The adaptive game additionally needs a uniform realization across public setups and applications. -/
def efficient_stage_extraction (seed : List UInt8) (a : Application)
    (wire : StageWire (a.lane seed).types) (foldCost extractCost : MachineProfile) (ε : ℝ) : Prop :=
  Assumption1 (a.scheme seed) (a.relation seed) (foldAdmitted foldCost wire)
    (extractorEfficient extractCost wire) ε

def canonical (seed : List UInt8) (a : Application) (wire : StageWire (a.lane seed).types) :
    StageWire (a.lane seed).types := {wire with opening := openingEncoding}

theorem fixed (seed : List UInt8) (a : Application) (wire : StageWire (a.lane seed).types) (foldCost : MachineProfile) :
    efficient_stage_extraction seed a (canonical seed a wire) foldCost (ConstantOutput.profile 2147483656) 0 := by
  classical
  obtain ⟨b,valid⟩ := FixedSetupKernel.exists_break a seed
  intro A _
  let E : NifsExtractor A := {Coins := Fin 0 → Bool, run := fun _ _ => .inr b}
  let bytes := openingEncoding.encode (.inr b)
  have cost : (ConstantOutput.profile 2147483656).Admits (fun _ => 0) (fun _ _ => bytes) := by
    simpa only [bytes,InteractiveGame.OutputWidth.collision] using ConstantOutput.admitted bytes
  refine ⟨E,⟨0,Equiv.refl _,fun _ _ => bytes,cost,fun _ _ => rfl⟩,?_⟩
  have empty : E.failures (a.scheme seed) (a.relation seed) = ∅ := by
    apply Finset.filter_false_of_mem
    rintro _ _ ⟨c,_,_,miss⟩
    exact miss valid
  simp [empty]

theorem adaptive (wire : Wire) (attack : MachineProfile) :
    adaptive_fold wire attack (FoldSelection.profile attack) 0 := by
  classical
  apply (FoldSelection.characterization wire attack 0).mpr
  intro bits A _
  have empty (z : Fin 32 → UInt8) : (Finset.univ.filter fun r =>
      FoldSelection.unopenable wire (List.ofFn z) (A (seedBits (List.ofFn z)) r)) = ∅ := by
    apply Finset.filter_false_of_mem
    rintro _ _ ⟨a,c,_,_,impossible⟩
    obtain ⟨b,h⟩ := FixedSetupKernel.exists_break a (List.ofFn z)
    exact impossible ⟨.inr b,h⟩
  simp only [evidenceChance,empty,Finset.card_empty,Nat.cast_zero,zero_div,Finset.sum_const_zero,le_refl]

theorem evidence (depth : ℕ) (wire : Wire) (attack : MachineProfile) (cap : depth ≤ 64) :
    adaptive_evidence_reduction depth wire attack (TerminalReduction.extractProfile depth wire attack)
      (TerminalReduction.jointProfile depth wire attack) (TerminalReduction.jointProfile depth wire attack) 0 := by
  apply TerminalReduction.reduction depth wire attack cap
  intro z a c _ within accepted
  apply ReachableTerminal.accepted a (List.ofFn z) _ c (within.trans cap) accepted
  intro f _ _
  obtain ⟨b,h⟩ := FixedSetupKernel.exists_break a (List.ofFn z)
  exact ⟨.inr b,h⟩

theorem history (depth : ℕ) (wire : Wire) (attack : MachineProfile) (δhash δmsis : ℚ) (cap : depth ≤ 64)
    (hash : BoundedSuccess (collisionWins wire) (TerminalReduction.jointProfile depth wire attack) δhash)
    (msis : BoundedSuccess (solutionWins wire) (TerminalReduction.jointProfile depth wire attack) δmsis) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A → ∃ (eb : ℕ → ℕ) (E : Run eb),
      (TerminalReduction.extractProfile depth wire attack).Admits eb E ∧
        advantage 32 (missingHistory wire depth) A E ≤ δhash + δmsis := by
  simpa only [mul_zero,zero_add] using history_of_reduction depth wire attack _ _ _ 0 δhash δmsis
    (evidence depth wire attack cap) hash msis

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FoldEvidence
