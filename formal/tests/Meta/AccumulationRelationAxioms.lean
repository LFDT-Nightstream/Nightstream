import ProtogaLattice.Proofs.Accumulation.Hash.CCS
import ProtogaLattice.Proofs.Accumulation.Hash.Family
import tests.Meta.AxiomAudit

/-! # Axiom audit for the relations of hash-based accumulation -/

#audit_axioms ProtogaLattice.Protocols.HashAccumulation.EquationSystem.rowVal_algebraMap
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.EquationSystem.sat_algebraMap_iff
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.EquationSystem.bundle_cube
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.EquationSystem.sat_iff_bundle
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.EquationSystem.bundle_algebraMap_of_sat
#audit_axioms ProtogaLattice.Exec.FqCCS.eval_colVar
#audit_axioms ProtogaLattice.Exec.FqCCS.eval_linPoly
#audit_axioms ProtogaLattice.Exec.FqCCS.eval_rowPoly
#audit_axioms ProtogaLattice.Exec.FqCCS.assign_pubOf
#audit_axioms ProtogaLattice.Exec.FqCCS.toSystem_sat_iff
#audit_axioms ProtogaLattice.Exec.FqCCS.satC_iff_toSystem
#audit_axioms ProtogaLattice.Exec.pubZC_eq_assign
#audit_axioms ProtogaLattice.Exec.satC_pubZC_iff
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.padCube_of_lt
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.padCube_symm
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.padCube_forall
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.familySat_padCube_iff
