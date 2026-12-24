import ProtogaLattice.Proofs.FPrime.TwoSlot.AccVerifierComplete
import tests.Meta.AxiomAudit

/-! # Axiom audit for the completeness of the compiled accumulation verifier's circuit -/

#audit_axioms ProtogaLattice.Exec.Circuit.listFC_pre_of
#audit_axioms ProtogaLattice.Exec.Circuit.forFC_pre_of
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.DependsBelow.eval_eq
#audit_axioms ProtogaLattice.Exec.Circuit.AccClaimForms.DependsBelow.read_eq
#audit_axioms ProtogaLattice.Exec.Circuit.AccVerifierIn.DependsBelow.reads
#audit_axioms ProtogaLattice.Exec.Circuit.AccVerifierIn.DependsBelow.shift_eq
#audit_axioms ProtogaLattice.Exec.Circuit.AccVerifierIn.DependsBelow.proof_eq
#audit_axioms ProtogaLattice.Exec.Circuit.AccVerifierIn.DependsBelow.accepts
#audit_axioms ProtogaLattice.Exec.Circuit.challenges_of_transcript
#audit_axioms ProtogaLattice.Exec.Circuit.shift_of_transcript
#audit_axioms ProtogaLattice.Exec.Circuit.accOldPaths_pre
#audit_axioms ProtogaLattice.Exec.Circuit.accQueryFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.accPreFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.accPreFC_zero
#audit_axioms ProtogaLattice.Exec.Circuit.accVerifierFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.accVerifierFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.accVerifierFC_complete_sized
#audit_axioms ProtogaLattice.Exec.Circuit.zip_fst_snd
#audit_axioms ProtogaLattice.Exec.Circuit.challengesOn_messages
#audit_axioms ProtogaLattice.Exec.Circuit.AccVerifierIn.Names.proof_eq
#audit_axioms ProtogaLattice.Exec.Circuit.accVerifier_complete
#audit_axioms ProtogaLattice.Exec.Circuit.zval_constZ
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.dependsBelow_const
#audit_axioms ProtogaLattice.Exec.Circuit.AccClaimForms.read_const
#audit_axioms ProtogaLattice.Exec.Circuit.AccClaimForms.dependsBelow_const
#audit_axioms ProtogaLattice.Exec.Circuit.map_ofFn_constZ
#audit_axioms ProtogaLattice.Exec.Circuit.AccVerifierIn.const_depends
#audit_axioms ProtogaLattice.Exec.Circuit.AccVerifierIn.const_names
#audit_axioms ProtogaLattice.Exec.Circuit.accVerifier_complete_const
