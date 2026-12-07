import ProtogaLattice.Proofs.History.Extraction.Adaptive.Stage.Reduction
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Singleton.Cutoff

/-!
# One singleton fold budget for the entire finite support of an adaptive experiment
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalReduction

open Protocols.IVC OutputSupport

attribute [local irreducible] SingletonFoldCutoff.cap OutputSupport.decoded

noncomputable def setupCap (wire : Wire) (attack : MachineProfile) (sw : Wires) (z : Seed) : ℕ :=
  (decoded attack (wire.statement (List.ofFn z))).sup fun v => SingletonFoldCutoff.cap v.1 (List.ofFn z) (sw z v.1)

noncomputable def foldCap (wire : Wire) (attack : MachineProfile) (sw : Wires) : ℕ :=
  Finset.univ.sup (setupCap wire attack sw)

set_option maxRecDepth 6000 in
theorem setupCap_le (wire : Wire) (attack : MachineProfile) (sw : Wires) (z : Seed) :
    setupCap wire attack sw z ≤ foldCap wire attack sw :=
  Finset.le_sup (s:=(Finset.univ : Finset Seed)) (f:=setupCap wire attack sw) (Finset.mem_univ z)

theorem claimCap_le (wire : Wire) (attack : MachineProfile) (sw : Wires) (z : Seed)
    (v : (a : Application) × ClaimAt a (List.ofFn z)) (h : v ∈ decoded attack (wire.statement (List.ofFn z))) :
    SingletonFoldCutoff.cap v.1 (List.ofFn z) (sw z v.1) ≤ setupCap wire attack sw z :=
  Finset.le_sup (s:=decoded attack (wire.statement (List.ofFn z)))
    (f:=fun (w : (a : Application) × ClaimAt a (List.ofFn z)) => SingletonFoldCutoff.cap w.1 (List.ofFn z) (sw z w.1)) h

theorem cap_covers (depth : ℕ) (wire : Wire) (attack : MachineProfile) (sw : Wires) :
    SingletonSpace depth wire attack sw (ConstantOutput.profile (foldCap wire attack sw)) := by
  intro z a scope f small _
  obtain ⟨c,mem,_⟩ := scope
  exact SingletonFoldCutoff.admission_space a (List.ofFn z) (sw z a) _
    (Nat.add_le_add_right ((claimCap_le wire attack sw z ⟨a,c⟩ mem).trans (setupCap_le wire attack sw z)) 14) f small

theorem supported_reduction (depth : ℕ) (wire : Wire) (attack : MachineProfile) (sw : Wires) (ext : MachineProfile)
    (ε : ℝ) (capDepth : depth ≤ 64) (loss : ε < 1)
    (knowledge : StageKnowledge depth wire attack sw (ConstantOutput.profile (foldCap wire attack sw)) ext ε) :
    EvidenceReduction depth wire attack (extractProfile depth wire attack) (jointProfile depth wire attack)
      (jointProfile depth wire attack) 0 :=
  of_stages depth wire attack sw _ ext ε capDepth loss knowledge (cap_covers depth wire attack sw)
    (fun n => by simp [ConstantOutput.profile,Polynomial.eval_add])

theorem supported_history (depth : ℕ) (wire : Wire) (attack : MachineProfile) (sw : Wires) (ext : MachineProfile)
    (ε : ℝ) (δhash δmsis : ℚ) (capDepth : depth ≤ 64) (loss : ε < 1)
    (knowledge : StageKnowledge depth wire attack sw (ConstantOutput.profile (foldCap wire attack sw)) ext ε)
    (hash : BoundedSuccess (collisionWins wire) (jointProfile depth wire attack) δhash)
    (msis : BoundedSuccess (solutionWins wire) (jointProfile depth wire attack) δmsis) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A → ∃ (eb : ℕ → ℕ) (E : Run eb),
      (extractProfile depth wire attack).Admits eb E ∧ advantage 32 (missingHistory wire depth) A E ≤ δhash + δmsis := by
  simpa only [mul_zero,zero_add] using history_of_reduction depth wire attack _ _ _ 0 δhash δmsis
    (supported_reduction depth wire attack sw ext ε capDepth loss knowledge) hash msis

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalReduction
