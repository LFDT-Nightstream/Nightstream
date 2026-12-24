import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFoldCalls
import tests.Meta.AxiomAudit

/-! # Audit of variant R's counted fold verifier and whole final verifier -/

#audit_axioms ProtogaLattice.RoK.OracleComp.run_embed
#audit_axioms ProtogaLattice.RoK.OracleComp.QueryBound.embed
#audit_axioms ProtogaLattice.RoK.Duplex.queryBound_opsM
#audit_axioms ProtogaLattice.Exec.Circuit.run_opsM
#audit_axioms ProtogaLattice.Exec.Circuit.length_elemsOfBytes
#audit_axioms ProtogaLattice.Exec.Circuit.length_elems_bytesOfElems
#audit_axioms ProtogaLattice.Exec.Circuit.laneStmtElems_eq
#audit_axioms ProtogaLattice.Exec.Circuit.laneStmtElems_shape
#audit_axioms ProtogaLattice.Exec.Circuit.length_roundElems
#audit_axioms ProtogaLattice.Exec.Circuit.length_vecElems
#audit_axioms ProtogaLattice.Exec.Circuit.length_elems_encodeRound
#audit_axioms ProtogaLattice.Exec.Circuit.length_elems_encodeVec
#audit_axioms ProtogaLattice.Exec.Circuit.encodeFn_eq_bytes
#audit_axioms ProtogaLattice.Exec.Circuit.run_laneFsVerifyM
#audit_axioms ProtogaLattice.Exec.Circuit.queryBound_laneFsVerifyM
#audit_axioms ProtogaLattice.Exec.Circuit.run_laneRefreshFsVerifyM
#audit_axioms ProtogaLattice.Exec.Circuit.queryBound_laneRefreshFsVerifyM
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.run_foldM
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.queryBound_foldM
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.run_stateHashWithM
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.queryBound_stateHashWithM
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.run_spongeM
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.queryBound_spongeM
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.rAccepts_iff_verifierM
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.queryBound_verifierM
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.extendOnCube_eq
