import ProtogaLattice.Proofs.IVC.Scheme.DirectClose
import tests.Meta.AxiomAudit

/-! # Axiom audit for the direct close of variant R -/

#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.directStart_inv
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.directExtraction_valid
#audit_axioms ProtogaLattice.Protocols.IVC.run_directKindCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_directKindCheckM_exports
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_directKindCheckM_acc
#audit_axioms ProtogaLattice.Protocols.IVC.queryBound_directKindCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.run_directCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_directCheckM_kind
#audit_axioms ProtogaLattice.Protocols.IVC.queryBound_directCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.direct_good_of_not_bad
#audit_axioms ProtogaLattice.Protocols.IVC.directExtractionOf_valid
#audit_axioms ProtogaLattice.Protocols.IVC.directError_eq
#audit_axioms ProtogaLattice.Protocols.IVC.directClose_knowledgeSound_trace
