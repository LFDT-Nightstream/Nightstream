import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.SetupComplete
import tests.Meta.AxiomAudit

/-! # Axiom audit for the register and the setup of the direct close with drawn positions -/

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Register.hosts
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Register.rows_ccs
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Register.rows_known
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Register.rows_weights
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Register.clear_of_cleared
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Register.lane_cleared
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Register.members
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Register.degree
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.map_registerPending
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.mem_registerPending
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closeLast_bits
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.registerChecked
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.zeroRow_holds
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.slotBlock_lt
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.registerLane_env
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.one_of_cell
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.registerLane_cells
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.register_binds
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.registerBundle_exists
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.registerSetup_absent
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.registerSetup_lossless
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.directCloseAccepts_of_relaxed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_avoids_clear
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.sound_clear
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.real_sound_clear
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.side_absent
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.argument_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_complete_prob
