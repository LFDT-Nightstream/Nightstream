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
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.chainBad_iff_picksBad
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.card_picksBad_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.entryGood_of_not_picksBad
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.accNear_of_decideM
#audit_axioms ProtogaLattice.Protocols.IVC.forall₂_ofFn
#audit_axioms ProtogaLattice.Protocols.IVC.idealExtract_sat
#audit_axioms ProtogaLattice.Protocols.IVC.run_verifyExports
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_verifyExports
#audit_axioms ProtogaLattice.Protocols.IVC.queryBound_verifyExports
#audit_axioms ProtogaLattice.Protocols.IVC.run_kindCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_kindCheckM_tail
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_kindCheckM_last
#audit_axioms ProtogaLattice.Protocols.IVC.queryBound_kindCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.run_idealCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_idealCheckM_export
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_idealCheckM_kind
#audit_axioms ProtogaLattice.Protocols.IVC.queryBound_idealCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.idealPick_export
#audit_axioms ProtogaLattice.Protocols.IVC.idealPick_tail
#audit_axioms ProtogaLattice.Protocols.IVC.idealExtractionOf_valid
#audit_axioms ProtogaLattice.Protocols.IVC.ideal_knowledgeSound_trace
#audit_axioms ProtogaLattice.Protocols.IVC.ideal_knowledgeSound_plain
