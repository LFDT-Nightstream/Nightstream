import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalKeyed
import tests.Meta.AxiomAudit

/-! # Axiom audit for the keyed codes of the table game and the codes that extend others -/

#audit_axioms ProtogaLattice.Compression.Game.Restorer.Codes.keyed
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Codes.Faithful.keyed
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Codes.keyed_move
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Codes.Extends
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Codes.Extends.refl
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Prints.of_extends
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Codes.not_extends_keyed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.keyedCodes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.keyedCodes_faithful
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.keyed_table_zero
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.prints_keyedCodes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.DirectCloseCompressedSound.of_extends
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.not_extends_keyedCodes
