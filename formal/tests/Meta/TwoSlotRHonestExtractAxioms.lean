import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRHonestExtract
import tests.Meta.AxiomAudit

/-! # Axiom audit for the extractor of variant R's ideal scheme on the honest claim -/

#audit_axioms ProtogaLattice.RoK.OracleComp.queryBound_runEach
#audit_axioms ProtogaLattice.RoK.OracleComp.mem_trace_runEach
#audit_axioms ProtogaLattice.RoK.OracleComp.Computes.warm
#audit_axioms ProtogaLattice.RoK.OracleComp.Computes.warm_forward
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.readFresh_freshCommit
#audit_axioms ProtogaLattice.Protocols.IVC.idealExtract_fresh
#audit_axioms ProtogaLattice.Protocols.IVC.card_le_idealError
#audit_axioms ProtogaLattice.Protocols.IVC.checked_good_of_not_picksFirstBad
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.Book.certify_freshRoot
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.nodup_tailSet
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.length_trailWith
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.trailWith_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.computes_trailWith
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.computes_proveIdealWith_trail
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.exists_honest_adversary
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.idealExtractionOf_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_honest_trace
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_honest_explicit
