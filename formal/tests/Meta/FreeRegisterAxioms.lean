import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFreeRegister
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.PointPublic
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.FreeCut
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFreeRelabel
import tests.Meta.AxiomAudit

/-! # Axiom audit for the game on any first table as the game of a register -/

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.readTable_mul
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.mergeTable_masked
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.offCells_solvedForms
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.onCells_masked
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.offCells_masked
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pairMainGame_masked
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.columns_masked
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.solvedSplitGame_masked
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Groups.Free.Public.weighted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Groups.Free.Public.summed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Groups.Free.Public.columns
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.freed_fits
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freeArgument_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freeGame_eq
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.freeCell_hosted
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.cellEntries_below
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.sizedPos_cast
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.draw_congr
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.recv_congr
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.sizedPos_relabelBoth
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.Reads.freed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freed_first_congr
