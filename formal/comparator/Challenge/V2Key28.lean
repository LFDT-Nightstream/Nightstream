import Trusted.V2Key28
import Proofs.V2Key28

/-! # Frozen rank-16 comparator statements -/

namespace ProtogaLattice.FrozenV2Key28

theorem pinned_step_acceptance : PinnedStepAcceptance := step_iff
theorem seeded_witness : SeededWitnessAgreement := witness_iff
theorem pinned_multi_run_file_acceptance : PinnedMultiRunFileAcceptance := verifyRegisteredBits_iff

end ProtogaLattice.FrozenV2Key28
