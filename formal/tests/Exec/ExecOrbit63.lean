import ProtogaLattice.Foundations.Ring.Rq.Orbit63
import tests.Meta.AxiomAudit

/-!
# Axiom audits for the scaled dyadic commitment transform

Audit the evaluation, interpolation and masked commitment theorems used by the prepared-key path.
-/

#audit_axioms ProtogaLattice.Exec.Orbit63.denominator_inv
#audit_axioms ProtogaLattice.Exec.Orbit63.denominator_ne
#audit_axioms ProtogaLattice.Exec.Orbit63.descending_eq
#audit_axioms ProtogaLattice.Exec.Orbit63.nodalCoeff_eq
#audit_axioms ProtogaLattice.Exec.Orbit63.vanishing_full
#audit_axioms ProtogaLattice.Exec.Orbit63.vanishing_step
#audit_axioms ProtogaLattice.Exec.Orbit63.vanishing_step_succ
#audit_axioms ProtogaLattice.Exec.Orbit63.vanishing_step_zero
#audit_axioms ProtogaLattice.Exec.Orbit63.vanishing_zero
#audit_axioms ProtogaLattice.Exec.Orbit63.orbitNode_inj
#audit_axioms ProtogaLattice.Exec.Orbit63.orbitInterpolate_eq
#audit_axioms ProtogaLattice.Exec.Orbit63.orbitGenerated_weight
#audit_axioms ProtogaLattice.Exec.Orbit63.dyadic_zpow
#audit_axioms ProtogaLattice.Exec.Orbit63.power_weight
#audit_axioms ProtogaLattice.Exec.Orbit63.weight_bound
#audit_axioms ProtogaLattice.Exec.Orbit63.partial_dot_bound
#audit_axioms ProtogaLattice.Exec.Orbit63.scale_ne
#audit_axioms ProtogaLattice.Exec.Orbit63.scaledGroup_eq
#audit_axioms ProtogaLattice.Exec.Orbit63.eval_orbit
#audit_axioms ProtogaLattice.Exec.Orbit63.sample_eq
#audit_axioms ProtogaLattice.Exec.Orbit63.slot_eq
#audit_axioms ProtogaLattice.Exec.Orbit63.row_eq
#audit_axioms ProtogaLattice.Exec.Orbit63.masked_commit
#audit_axioms ProtogaLattice.Exec.Orbit63.masked_prefix
