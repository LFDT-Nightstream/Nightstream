import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenWidth
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.TieHonest
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenClears
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenTable
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenHonest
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
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.formWeight_off
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.formWeight_idle
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.cellWeight_off
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.cellK_congr
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.cubeSum_congr_free
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.towerTable_outside
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.towerTable_cell
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.towerCell_range
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.towerCube_off
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.towerCube_rows
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.AccRegister.cube_column
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.AccRegister.weights_free
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenForm_of_accepts
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.accRows_hide
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hidden_clears
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.accStepRead_within
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.accRows_within
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenLane_depends
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenWeights_free
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.tower_written
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hidden_extended
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenTable_below
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hidden_written
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.evaluation_of_claim
#audit_axioms
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.game_complete_coins
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenTable_fixed
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenRegister_honest_at_on
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenRegister_complete_on
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenRegister_complete
