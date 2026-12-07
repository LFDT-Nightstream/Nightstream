import ProtogaLattice.Proofs.History.Extraction.Adaptive.ChildStage

/-! # The setup and pending fold supplied to the next recursive extractor -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveFoldProjection

open Protocols.IVC PhysicalRecursiveStage PhysicalBitProgram AdaptiveChildStage
open FoldProjectionMachine (frame)

def packet (r : Record) : List Bool :=
  frame (seedBits r.1.bytes)
    ((CanonicalStageWire.fold r.1.app (List.ofFn r.1.seed)).encode (StageProjection.split r.2).2)

def project := Expr.input.fst.frame Expr.input.snd.snd

theorem project_eval (r : Record) : project.eval (bits r) = packet r := by
  simp only [project, Expr.eval, bits, packet, CanonicalStageWire.stage, StageProjection.encode,
    Split.fst_frame, Split.snd_frame]

theorem packet_length_le (r : Record) : (packet r).length ≤ (bits r).length := by
  simp only [packet, bits, CanonicalStageWire.stage, StageProjection.encode, FramedMSIS.frame_length]
  omega

noncomputable def profile (p : MachineProfile) : MachineProfile :=
  PhysicalTapeUpdate.profile p project.cost.control project.cost.slope project.cost.fixed

/-- On the original tape, return the setup bytes and the canonical optional pending fold.
The projection charges an affine scan after the record producer, even when different tapes
select different applications. -/
theorem producer {τ : Type} [Fintype τ] (enc : Encoding τ) (r : τ → Record)
    {p : MachineProfile} (parent : TapeMachine p enc raw (bits ∘ r)) :
    Nonempty (TapeMachine (profile p) enc raw (packet ∘ r)) := by
  obtain ⟨machine⟩ := project.compileAtCost
  have next := PhysicalTapeUpdate.thenRun parent machine
  have same : project.eval ∘ (bits ∘ r) = packet ∘ r := funext fun t => project_eval (r t)
  exact same ▸ next

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveFoldProjection
