import ProtogaLattice.Proofs.History.Extraction.Adaptive.Terminal.Reduction
import ProtogaLattice.Proofs.History.Recovery.ReachableTerminal

/-!
# Adaptive history recovery from fixed-setup A1 on supported applications
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalReduction

open Protocols.IVC OutputSupport

/-- A setup and application are relevant when the wire has an accepted claim within both
the adversary's output bound and the specified run depth. -/
def InScope (depth : ℕ) (wire : Wire) (attack : MachineProfile) (z : Seed) (a : Application) : Prop :=
  ∃ c : ClaimAt a (List.ofFn z), ⟨a,c⟩ ∈ decoded attack (wire.statement (List.ofFn z)) ∧
    c.steps ≤ depth ∧ clearAccepts a (List.ofFn z) c

abbrev Wires := (z : Seed) → (a : Application) → StageWire (a.lane (List.ofFn z)).types

/-- Every accepted fold below the cap in a supported setup can be presented by a constant
singleton adversary within the same fixed fold budget used for A1. -/
def SingletonSpace (depth : ℕ) (wire : Wire) (attack : MachineProfile) (sw : Wires) (fold : MachineProfile) : Prop :=
  ∀ z a, InScope depth wire attack z a →
    ∀ f : FoldClaim (a.lane (List.ofFn z)).types, f.folds < 64 → f.Accepted (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) →
      ((sw z a).fold.encode (some f)).length + 14 ≤ fold.control

def StageKnowledge (depth : ℕ) (wire : Wire) (attack : MachineProfile) (sw : Wires) (fold ext : MachineProfile) (ε : ℝ) : Prop :=
  ∀ z a, InScope depth wire attack z a →
    Assumption1 (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
      (foldAdmitted fold (sw z a)) (extractorEfficient ext (sw z a)) ε

theorem of_stages (depth : ℕ) (wire : Wire) (attack : MachineProfile) (sw : Wires) (fold ext : MachineProfile)
    (ε : ℝ) (capDepth : depth ≤ 64) (loss : ε < 1) (knowledge : StageKnowledge depth wire attack sw fold ext ε)
    (space : SingletonSpace depth wire attack sw fold) (time : ∀ n, n+2 ≤ fold.time.eval n) :
    EvidenceReduction depth wire attack (extractProfile depth wire attack) (jointProfile depth wire attack)
      (jointProfile depth wire attack) 0 := by
  apply reduction depth wire attack capDepth
  intro z a c mem within accept
  have scope : InScope depth wire attack z a := ⟨c,mem,within,accept⟩
  exact ReachableTerminal.accepted a (List.ofFn z) (ReachableTerminal.of_stage a (List.ofFn z) (sw z a)
    fold ext (knowledge z a scope) loss (space z a scope) time) c (within.trans capDepth) accept

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalReduction
