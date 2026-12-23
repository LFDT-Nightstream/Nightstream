import ProtogaLattice.Proofs.Transcript.Code.Distance
import tests.Meta.AxiomAudit

/-! # Axiom audit for linear codes, the interleaved code commitment and its extractor -/

#audit_axioms ProtogaLattice.RoK.Code.hasDist_minDist
#audit_axioms ProtogaLattice.RoK.Code.le_minDist_of_hasDist
#audit_axioms ProtogaLattice.RoK.Code.HasDist.mono
#audit_axioms ProtogaLattice.RoK.Code.distTo_le
#audit_axioms ProtogaLattice.RoK.Code.exists_hammingDist_eq_distTo
#audit_axioms ProtogaLattice.RoK.Code.eq_of_hammingDist_add_lt
#audit_axioms ProtogaLattice.RoK.Code.eq_of_le_uniqueRadius
#audit_axioms ProtogaLattice.RoK.Code.erasures_subset_disagree
#audit_axioms ProtogaLattice.RoK.Code.consistent_iff_disagree_eq
#audit_axioms ProtogaLattice.RoK.Code.hammingDist_le_card_disagree
#audit_axioms ProtogaLattice.RoK.Code.eq_of_card_disagree_add_lt
#audit_axioms ProtogaLattice.RoK.Code.hammingDist_le_card_erasures
#audit_axioms ProtogaLattice.RoK.Code.eq_of_consistent
#audit_axioms ProtogaLattice.RoK.Code.isErasureCorrector_correct
#audit_axioms ProtogaLattice.RoK.Code.IsErasureCorrector.hasDist
#audit_axioms ProtogaLattice.RoK.Code.hammingDist_le_card_disagree_of_consistent
#audit_axioms ProtogaLattice.RoK.Code.IsErasureCorrector.eq_none_of_error
#audit_axioms ProtogaLattice.RoK.Code.erasures_restrict
#audit_axioms ProtogaLattice.RoK.Code.IsErasureCorrector.restrict_eq_some
#audit_axioms ProtogaLattice.RoK.Code.IsErasureCorrector.of_restrict_eq_some
#audit_axioms ProtogaLattice.RoK.Code.hasDist_iff_weight
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.enc_injective
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.enc_mem_words
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.finrank_words
