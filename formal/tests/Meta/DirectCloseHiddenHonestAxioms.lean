import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenWidth
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.TieHonest
import tests.Meta.AxiomAudit

/-! # Axiom audit for the honest table of the register that keeps the points committed -/

#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenRegisterFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenWidth_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.tower_pair
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.tower_coord
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.tower_coord_mul
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.tower_coord_one
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.quadTable_outside
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.quadTable_cellK
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.treeTable_outside
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.treeTable_held
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ties_cleared
