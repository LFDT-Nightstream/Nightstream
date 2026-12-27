import tests.V1R.TwoSlotRDirectCloseSimulator
import tests.Meta.AxiomAudit

/-! # Axiom audit for the simulator's bound at variant R's sizes and its numbers -/

#audit_axioms ProtogaLattice.Tests.GameCompileNumbers.collisions_at_two_pow_64
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.alone_numbers
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSimulator.rDirectCloseSimulator_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSimulator.v1RDirectCloseSimulator
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSimulator.v1RDirectCloseSimulatorTen
