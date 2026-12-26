import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRWalkExplicit
import tests.Meta.AxiomAudit

/-! # Axiom audit for the extractor's walk on the honest claim of variant R -/

#audit_axioms ProtogaLattice.Protocols.IVC.chainTop_concat
#audit_axioms ProtogaLattice.Protocols.IVC.zip_map_fst_snd
#audit_axioms ProtogaLattice.Protocols.IVC.zip_ofFn
#audit_axioms ProtogaLattice.Protocols.IVC.filterMap_find_of_nodup
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.walk_one
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.walk_succ
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.back_light
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.back_refresh
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.start_queue_some
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.start_acc_some
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.start_queue_none
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.start_acc_none
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_read_entry
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.tailSet_previous
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.walk_back
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.start_follows
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.runWith_mem_trailWith
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.walk_firstWith
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.walk_advanceWith
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.walk_runWith
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.extractionWith_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.exports_fold
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.certify_mem_exports
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.exports_advanceWith
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.exports_runWith
