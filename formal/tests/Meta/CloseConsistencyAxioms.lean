import ProtogaLattice.Proofs.Accumulation.Hash.CloseConsistency
import tests.Meta.AxiomAudit

/-! # Axiom audit for the claims on an accumulator as one linear form in its coefficients and one opening of its message -/

#audit_axioms ProtogaLattice.Protocols.HashAccumulation.evaluatesOn_rs
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.evaluatesOn_extend
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.mleVal_encode_sysMessage
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.sum_jointForms_sysMessage
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.jointAccepts_of_claim
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.exists_jointForm_ne
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.card_jointAccepting_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.jointAccepting_density_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.jointExceptions_density_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.jointClaim_of_accepts
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.joint_v1_error_lt
