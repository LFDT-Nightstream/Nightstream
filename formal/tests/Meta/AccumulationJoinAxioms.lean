import ProtogaLattice.Proofs.Accumulation.Hash.Code
import ProtogaLattice.Proofs.Accumulation.Hash.Instance
import tests.Meta.AxiomAudit

/-! # Axiom audit for the join of the code commitment and the accumulation relation -/

#audit_axioms ProtogaLattice.RoK.Code.cubeWord_apply
#audit_axioms ProtogaLattice.RoK.Code.cubeWord_symm_apply
#audit_axioms ProtogaLattice.RoK.Code.hammingDist_cubeWord
#audit_axioms ProtogaLattice.RoK.Code.hasDist_cubeWord_image
#audit_axioms ProtogaLattice.RoK.Code.minDist_cubeWord_image
#audit_axioms ProtogaLattice.RoK.Code.relDist_cubeWord_image
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.onCube_encode
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.range_onCube_encode
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.mem_range_onCube_encode
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.onCube_encode_eq_iff
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.hasDist_onCube
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.minDist_onCube
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.treeAccRelation_iff
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.rsAccRelation_iff
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.rsAccRelation_mem_words
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.treeDecider_iff
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.verifiesOn_openAt_of_treeAccRelation
