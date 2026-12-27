import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSimulator
import tests.Meta.AxiomAudit

/-! # Axiom audit for the simulator behind the compiled direct-close verifier -/

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.compiled_no_run_le_sim
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.sim_share_le_noRunValue
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.compiled_no_run_le_value_sharper
