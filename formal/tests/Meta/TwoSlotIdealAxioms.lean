import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdealAbstract
import tests.Meta.AxiomAudit

/-! # Axiom audit for the ideal scheme of variant R at the abstract level -/

#audit_axioms ProtogaLattice.Protocols.IVC.chainDigest_concat
#audit_axioms ProtogaLattice.Protocols.IVC.hash_chainTop
#audit_axioms ProtogaLattice.Protocols.IVC.chainTop_map_eq_some
#audit_axioms ProtogaLattice.Protocols.IVC.chainTop_collides
#audit_axioms ProtogaLattice.Protocols.IVC.getLast?_of_map_eq_concat
#audit_axioms ProtogaLattice.Protocols.IVC.map_fst_filterMap_find
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.back_inv
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.walk_valid
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.start_inv
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.extraction_valid
