import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinChecked
import tests.Meta.AxiomAudit

/-! # Axiom audit for the compiled direct close followed by the ideal check -/

#audit_axioms ProtogaLattice.Compression.Game.avoids_true
#audit_axioms ProtogaLattice.Compression.Game.Interaction.share_nonneg
#audit_axioms ProtogaLattice.Compression.Game.Interaction.share_le_one
#audit_axioms ProtogaLattice.Compression.Game.Interaction.share_le_add_add
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.queryBound_closeCheck
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.offTag_closeCheck
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.certified_of_checked
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.noRunValue_nonneg
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.noRunValue_le_one
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.collisionValue_nonneg
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.collisionValue_le_one
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.share_le_noRunValue
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.share_le_collisionValue
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.compiled_no_run_le_value
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.coinError_nonneg
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.share_no_run_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.noRunValue_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.compiled_no_run
