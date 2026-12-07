import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.BoundedInputs
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.OutputWidth
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Machine.Cost
import ProtogaLattice.Implementation.Machines.Tapes.TapeTable

/-!
# A charged finite-control implementation of the short public-coin extractor
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.FoldMachine

open Protocols.IVC AdaptiveFoldGame

noncomputable def profile (wire : Wire) (choose : MachineProfile) : MachineProfile :=
  TapeTable.profile (BoundedInputs.cap wire choose) 4294967304 ShortExtraction.width

theorem interactive (wire : Wire) (choose play : MachineProfile) :
    interactive_fold wire choose play (profile wire choose) ShortExtraction.loss := by
  intro bits A admitted
  obtain ⟨E,time,same⟩ := TapeTable.agrees (BoundedInputs.cap wire choose) 4294967304 ShortExtraction.width
    (ShortExtraction.extract wire A) (fun x r _ => OutputWidth.extract wire A x r)
  exact ⟨_,E,time,BoundedInputs.short_loss wire choose play A admitted E (fun x h r => same x r h)⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.FoldMachine
