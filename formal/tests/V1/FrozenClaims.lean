import Solution.V1
import tests.Meta.AxiomAudit

/-! # Transitive statement fingerprints for the v1 comparator targets -/

namespace ProtogaLattice.Tests.FrozenClaims

/-- The registered v1 bit verifier accepts exactly the parsed files that pass its checks with the v1 seed and key30.vk bytes. -/
def PinnedAcceptance : Prop := FrozenV1.PinnedAcceptance
theorem pinned_acceptance : PinnedAcceptance := FrozenV1.pinned_acceptance

/-- The terminal MSIS break carries a nonzero short kernel vector for the loaded matrix. -/
def TerminalWitness : Prop := FrozenV1.TerminalWitness
theorem terminal_witness : TerminalWitness := FrozenV1.terminal_witness

/-- The seeded rank-17 MSIS game requires a decoded short nonzero witness for its seed-derived matrix. -/
def SeededWitness : Prop := FrozenV1.SeededWitnessAgreement
theorem seeded_witness : SeededWitness := FrozenV1.seeded_witness

/-- Each admitted attacker has one admitted extractor subject to both the missing-report and reached-collision bounds. -/
def HistoryRecovery : Prop := FrozenV1.HistoryRecovery
theorem history_recovery : HistoryRecovery := FrozenV1.history_recovery

#audit_axioms ProtogaLattice.Tests.FrozenClaims.pinned_acceptance
#audit_axioms ProtogaLattice.Tests.FrozenClaims.terminal_witness
#audit_axioms ProtogaLattice.Tests.FrozenClaims.seeded_witness
#audit_axioms ProtogaLattice.Tests.FrozenClaims.history_recovery

end ProtogaLattice.Tests.FrozenClaims
