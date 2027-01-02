import ProtogaLattice.Proofs.Accumulation.Hash.CloseConsistencyV1
import tests.Meta.AxiomAudit

/-! # Axiom audit for the check on the two tables at v1 -/

#audit_axioms ProtogaLattice.Protocols.HashAccumulation.evaluatesOn_v1
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.jointAccepts_v1_complete
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.jointAccepting_v1_density_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.joint_v1_density_lt
