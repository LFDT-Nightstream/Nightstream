import tests.Research.SingleWarp.Words
import tests.Research.SingleWarp.History
import tests.Meta.AxiomAudit

/-! # Axiom audit for the experimental WARP decoder -/

#audit_axioms ProtogaLattice.Research.SingleWarp.Adaptive.unique
#audit_axioms ProtogaLattice.Research.SingleWarp.Adaptive.locate
#audit_axioms ProtogaLattice.Research.SingleWarp.Adaptive.slice
#audit_axioms ProtogaLattice.Research.SingleWarp.Adaptive.adaptive
#audit_axioms ProtogaLattice.Research.SingleWarp.Adaptive.residuals
#audit_axioms ProtogaLattice.Research.SingleWarp.Adaptive.accepted_openings
#audit_axioms ProtogaLattice.Research.SingleWarp.difference_sound
#audit_axioms ProtogaLattice.Research.SingleWarp.candidate_sound
#audit_axioms ProtogaLattice.Research.SingleWarp.decode
#audit_axioms ProtogaLattice.Research.SingleWarp.peel
#audit_axioms ProtogaLattice.Research.SingleWarp.repeated
#audit_axioms ProtogaLattice.Research.SingleWarp.full_decode
#audit_axioms ProtogaLattice.Research.SingleWarp.forward_difference
#audit_axioms ProtogaLattice.Research.SingleWarp.forward_code
#audit_axioms ProtogaLattice.Research.SingleWarp.forward_relation
#audit_axioms ProtogaLattice.Research.SingleRefresh.Certificate.calls
#audit_axioms ProtogaLattice.Research.SingleRefresh.Certificate.splice
#audit_axioms ProtogaLattice.Research.SingleRefresh.Certificate.chain
#audit_axioms ProtogaLattice.Research.SingleRefresh.Certificate.throughFinal
#audit_axioms ProtogaLattice.Research.SingleWarp.Words.delta_eq
#audit_axioms ProtogaLattice.Research.SingleWarp.Words.read_eq
#audit_axioms ProtogaLattice.Research.SingleWarp.Words.check_eq
#audit_axioms ProtogaLattice.Research.SingleWarp.Words.padded_total
#audit_axioms ProtogaLattice.Research.SingleWarp.Words.accepted_words
