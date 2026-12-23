import ProtogaLattice.Proofs.Folding.TwoSlot.ScheduleEnforced
import tests.Meta.AxiomAudit

/-! # Axiom audit for the two-slot IVC scheme, its frame verifier and its norm bounds -/

#audit_axioms ProtogaLattice.Protocols.TwoSlot.Schedule.kind_light_iff
#audit_axioms ProtogaLattice.Protocols.TwoSlot.Schedule.kind_refresh_iff
#audit_axioms ProtogaLattice.Protocols.TwoSlot.Schedule.advance_light
#audit_axioms ProtogaLattice.Protocols.TwoSlot.Schedule.advance_refresh
#audit_axioms ProtogaLattice.Protocols.TwoSlot.Schedule.within_of_advance
#audit_axioms ProtogaLattice.Protocols.TwoSlot.verify_eq_some_iff
#audit_axioms ProtogaLattice.Protocols.TwoSlot.verify_schedule
#audit_axioms ProtogaLattice.Protocols.TwoSlot.refresh_at_cap
#audit_axioms ProtogaLattice.Protocols.TwoSlot.light_below_cap
#audit_axioms ProtogaLattice.Protocols.TwoSlot.verify_within
#audit_axioms ProtogaLattice.Protocols.TwoSlot.transition_schedule
#audit_axioms ProtogaLattice.Protocols.TwoSlot.Reached.positive
#audit_axioms ProtogaLattice.Protocols.TwoSlot.reached_schedule
#audit_axioms ProtogaLattice.Protocols.TwoSlot.reached_within
#audit_axioms ProtogaLattice.Protocols.TwoSlot.run_schedule
#audit_axioms ProtogaLattice.Protocols.TwoSlot.run_default
#audit_axioms ProtogaLattice.Protocols.TwoSlot.finalCheck_relaxes
#audit_axioms ProtogaLattice.Protocols.TwoSlot.running_of_selected
#audit_axioms ProtogaLattice.Protocols.TwoSlot.circuitSound
#audit_axioms ProtogaLattice.Protocols.TwoSlot.knowledgeSound
#audit_axioms ProtogaLattice.Protocols.TwoSlot.knowledgeSoundAt
#audit_axioms ProtogaLattice.Protocols.TwoSlot.Opens.slots_next
#audit_axioms ProtogaLattice.Protocols.TwoSlot.fold_honest
#audit_axioms ProtogaLattice.Protocols.TwoSlot.first_honest
#audit_axioms ProtogaLattice.Protocols.TwoSlot.advance_honest
#audit_axioms ProtogaLattice.Protocols.TwoSlot.steps_honest
#audit_axioms ProtogaLattice.Protocols.TwoSlot.complete
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.View.mode_kind
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.Chained.scheduled
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.Opened.scheduled
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.scheme_schedule_enforced
