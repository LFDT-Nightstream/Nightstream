import ProtogaLattice.Proofs.Folding.Lane.TwoSlotChain
import ProtogaLattice.Proofs.Folding.Lane.TwoSlotChainHonest
import tests.V1.TwoSlotChain
import tests.Meta.AxiomAudit

/-! # Axiom audit for the two-slot run on the lane cube -/

#audit_axioms ProtogaLattice.Protocols.TwoSlot.Schedule.kind_light_iff
#audit_axioms ProtogaLattice.Protocols.TwoSlot.Schedule.depth_light
#audit_axioms ProtogaLattice.Protocols.TwoSlot.Schedule.depth_refresh
#audit_axioms ProtogaLattice.Protocols.mem_refreshTree_const
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.laneRefreshStepOut_nodeProver
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.twoSlotExt_light
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.twoSlotExt_refresh
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.Accepts.refresh_depth
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.CollOK.mono
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.AccOK.root
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.laneRefreshNode_iff
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.extract_refresh
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.extract
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.lightNorm_le_refreshNorm
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.extract_uniform
#audit_axioms ProtogaLattice.Protocols.two_mul_sum_three_pow
#audit_axioms ProtogaLattice.Protocols.twoSlotNorm_closed
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.honestTree_accepts
#audit_axioms ProtogaLattice.Protocols.TwoSlotChain.honestTree_accepts_zero
#audit_axioms ProtogaLattice.Tests.TwoSlotChain.twoSlotRunExtraction
#audit_axioms ProtogaLattice.Tests.TwoSlotChain.v1TwoSlotRun
#audit_axioms ProtogaLattice.Tests.TwoSlotChain.v1TwoSlotNorms
#audit_axioms ProtogaLattice.Tests.TwoSlotChain.twoSlotHonestAccepts
#audit_axioms ProtogaLattice.Tests.TwoSlotChain.refreshZeroPath_mem
#audit_axioms ProtogaLattice.Tests.TwoSlotChain.exists_ternarySplit
#audit_axioms ProtogaLattice.Tests.TwoSlotChain.twoSlotRunNonVacuous
